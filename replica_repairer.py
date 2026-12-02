#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
replica_repairer.py — 能识别共享电源线故障域的副本修复器

背景
----
机架分属不同可用区(AZ), 按"机架/AZ 分散"摆放的副本看起来是安全的;
但有几台机器共用同一条电源线路(power line)——这是一个跨机架、跨 AZ 的
隐藏共享故障域, 一次线路故障会同时打掉"看似分散"的多个副本。

功能
----
1. 故障域识别: 从机器属性聚合电源线路, 评估每个副本组"任意单条线路故障后
   的最低存活数", 找出按机架/AZ 规则看不出来、按线路看却过于集中的副本组。
2. 故障修复: 故障后用有限备用容量把各组恢复到目标副本数, 并保证
   任意单线路故障存活数 >= min_survivors
   (等价于: 每条线路上的副本数 <= target - min_survivors)。
3. 迁移临时占位: 迁移一律 copy-then-drop(先复制后删除), 统计执行过程中
   每台机器及全局的占用峰值, 即迁移需要的临时槽位。
4. 两种策略:
   - restore-first   : 先补冗余(新增副本), 再把过于集中的旧副本迁走;
   - rebalance-first : 先把过于集中的旧副本迁走, 再补冗余。
5. 新增放置用最大流对所有组联合求解; 场景2 内置一个"单步贪心耗尽关键
   备用位"的反例作对照。
6. 无可行方案时用最大流最小割输出冲突范围: 哪些组缺口多少、瓶颈机器、
   涉及线路、谁在竞争(场景3)。

运行: python3 replica_repairer.py
"""

from __future__ import annotations

import copy
from dataclasses import dataclass


# ---------------------------------------------------------------- 模型

@dataclass
class Machine:
    mid: str
    rack: str
    az: str
    line: str                 # 电源线路 —— 跨机架/AZ 的共享故障域
    capacity: int             # 副本槽位总数
    preset_used: int = 0      # 未建模的既有占用(其他业务)
    alive: bool = True


@dataclass
class Group:
    gid: str
    target: int               # 目标副本数
    min_survivors: int        # 任意单条电源线故障后至少要存活的副本数


@dataclass
class Op:
    kind: str                 # 'add' | 'move'
    gid: str
    dst: str
    src: str | None = None    # move 的源机器


class Cluster:
    def __init__(self, machines, groups):
        self.machines = {m.mid: m for m in machines}
        self.groups = {g.gid: g for g in groups}
        self.placement = {g.gid: [] for g in groups}   # gid -> [mid, ...]

    # ---- 拓扑查询 ----
    @property
    def lines(self):
        return sorted({m.line for m in self.machines.values()})

    def machines_on(self, line):
        return sorted(m.mid for m in self.machines.values() if m.line == line)

    # ---- 占用查询 ----
    def usage(self, mid):
        m = self.machines[mid]
        return m.preset_used + sum(reps.count(mid) for reps in self.placement.values())

    def free(self, mid):
        m = self.machines[mid]
        return max(0, m.capacity - self.usage(mid)) if m.alive else 0

    def total_usage(self):
        """存活机器上的总占用(下线机器的负载不再占用任何容量)。"""
        return sum(self.usage(mid) for mid, m in self.machines.items() if m.alive)

    # ---- 副本组约束 ----
    def line_count(self, gid, line):
        return sum(1 for mid in self.placement[gid] if self.machines[mid].line == line)

    def max_per_line(self, gid):
        """每条线路上允许的最大副本数: 保证最差的单线路故障后仍存活 min_survivors。"""
        g = self.groups[gid]
        return g.target - g.min_survivors

    def survivors(self, gid):
        """当前摆放下, 任意单条线路故障后的最低存活副本数。"""
        reps = self.placement[gid]
        if not reps:
            return 0
        worst = max(self.line_count(gid, ln) for ln in self.lines)
        return len(reps) - worst

    def can_place(self, gid, mid):
        m = self.machines[mid]
        return (m.alive
                and mid not in self.placement[gid]
                and self.free(mid) >= 1
                and self.line_count(gid, m.line) < self.max_per_line(gid))

    def place(self, gid, mid):
        assert self.can_place(gid, mid), f"非法放置: {gid}→{mid}"
        self.placement[gid].append(mid)

    def unplace(self, gid, mid):
        self.placement[gid].remove(mid)

    def group_ok(self, gid):
        g = self.groups[gid]
        reps = self.placement[gid]
        return (len(reps) == g.target
                and len(set(reps)) == len(reps)
                and all(self.line_count(gid, ln) <= self.max_per_line(gid) for ln in self.lines)
                and self.survivors(gid) >= g.min_survivors)

    def violations(self):
        v = []
        for gid, g in self.groups.items():
            reps = self.placement[gid]
            if len(reps) != g.target:
                v.append(f"{gid}: 副本数 {len(reps)}/{g.target}")
            if len(set(reps)) != len(reps):
                v.append(f"{gid}: 同机多副本")
            for ln in self.lines:
                c = self.line_count(gid, ln)
                if c > self.max_per_line(gid):
                    v.append(f"{gid}: 线路 {ln} 上 {c} 副本 > 上限 {self.max_per_line(gid)}")
            if self.survivors(gid) < g.min_survivors:
                v.append(f"{gid}: 单线故障存活 {self.survivors(gid)} < 要求 {g.min_survivors}")
        for mid, m in self.machines.items():
            if self.usage(mid) > m.capacity:
                v.append(f"{mid}: 占用 {self.usage(mid)} > 容量 {m.capacity}")
        return v


def why_not(c, gid, mid):
    """解释某台机器为什么不能接收该组副本(用于贪心卡死/冲突报告)。"""
    m = c.machines[mid]
    if not m.alive:
        return "已下线"
    if mid in c.placement[gid]:
        return "已持有该组副本"
    if c.free(mid) < 1:
        return f"空闲位 0 (占用 {c.usage(mid)}/{m.capacity})"
    if c.line_count(gid, m.line) >= c.max_per_line(gid):
        return f"线路 {m.line} 上该组副本已达上限 {c.max_per_line(gid)}"
    return "可用"


# ---------------------------------------------------------------- 最大流(联合放置求解 + 最小割冲突分析)

class MaxFlow:
    def __init__(self):
        self.res = {}    # u -> {v: 残余容量}
        self.orig = {}   # (u,v) -> 原始容量

    def add(self, u, v, cap):
        if cap <= 0:
            return
        self.res.setdefault(u, {}).setdefault(v, 0)
        self.res.setdefault(v, {}).setdefault(u, 0)
        self.res[u][v] += cap
        self.orig[(u, v)] = self.orig.get((u, v), 0) + cap

    def maxflow(self, s, t):
        flow = 0
        while True:
            parent = {s: None}
            stack = [s]
            while stack:
                u = stack.pop()
                for v, cap in self.res[u].items():
                    if cap > 0 and v not in parent:
                        parent[v] = u
                        stack.append(v)
            if t not in parent:
                break
            b, v = None, t
            while parent[v] is not None:
                u = parent[v]
                b = self.res[u][v] if b is None else min(b, self.res[u][v])
                v = u
            v = t
            while parent[v] is not None:
                u = parent[v]
                self.res[u][v] -= b
                self.res[v][u] += b
                v = u
            flow += b
        return flow

    def flow_on(self, u, v):
        return self.orig.get((u, v), 0) - self.res.get(u, {}).get(v, 0)

    def reachable(self, s):
        """残余图中从 s 可达的节点集合(最小割的源侧)。"""
        seen, stack = {s}, [s]
        while stack:
            u = stack.pop()
            for v, cap in self.res.get(u, {}).items():
                if cap > 0 and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen


def build_flow(c, needs):
    """放置网络: S→组(需求) →组×线路(线路配额) →机器(每组每机1个) →T(空闲槽位)。"""
    S, T = "S", "T"
    mf = MaxFlow()
    total = 0
    for gid, need in sorted(needs.items()):
        if need <= 0:
            continue
        total += need
        mf.add(S, ("g", gid), need)
        for ln in c.lines:
            quota = c.max_per_line(gid) - c.line_count(gid, ln)
            if quota <= 0:
                continue
            mf.add(("g", gid), ("gl", gid, ln), quota)
            for mid in c.machines_on(ln):
                m = c.machines[mid]
                if m.alive and mid not in c.placement[gid] and c.free(mid) > 0:
                    mf.add(("gl", gid, ln), ("m", mid), 1)
    for mid, m in sorted(c.machines.items()):
        if m.alive and c.free(mid) > 0:
            mf.add(("m", mid), T, c.free(mid))
    return mf, S, T, total


def solve_adds(c, needs):
    """所有组的新增副本一次性做最大流。返回 (assignment 或 None, MaxFlow)。"""
    mf, S, T, total = build_flow(c, needs)
    if mf.maxflow(S, T) < total:
        return None, mf
    assignment = {}
    for (u, v) in mf.orig:
        if isinstance(u, tuple) and u[0] == "gl" and isinstance(v, tuple) and v[0] == "m":
            if mf.flow_on(u, v) > 0:
                assignment.setdefault(u[1], []).append(v[1])
    return assignment, mf


def conflict_scope(c, needs, mf):
    """最大流不可行 → 用最小割(残余图可达集)给出冲突范围。"""
    S, T = "S", "T"
    R = mf.reachable(S)
    unmet = {gid: need - mf.flow_on(S, ("g", gid))
             for gid, need in sorted(needs.items()) if need > 0}
    unmet = {g: n for g, n in unmet.items() if n > 0}
    # 瓶颈机器: 在割的源侧且到汇点的边已饱和 —— 被抢光的空闲槽位
    bott = [mid for mid in sorted(c.machines)
            if ("m", mid) in R
            and mf.orig.get((("m", mid), T), 0) > 0
            and mf.flow_on(("m", mid), T) >= mf.orig[(("m", mid), T)]]
    competitors = {}
    for mid in bott:
        holders = [gid for gid, reps in c.placement.items() if mid in reps]
        takers = [u[1] for (u, v) in mf.orig
                  if isinstance(u, tuple) and u[0] == "gl" and v == ("m", mid)
                  and mf.flow_on(u, v) > 0]
        competitors[mid] = sorted(set(holders + takers))
    return {
        "unmet": unmet,
        "machines": bott,
        "lines": sorted({c.machines[mid].line for mid in bott}),
        "competitors": competitors,
    }


# ---------------------------------------------------------------- 放置器: 单步贪心(对照组)

def greedy_adds(c, needs, order, trace=None):
    """单步贪心: 每组每副本独立挑当前最优机器, 不看其他组后续的需求。

    打分: 本组副本最少的线路 → 全局负载最低的线路 → 空闲位最多 → 机器号。
    最后一条规则会让它去"平衡"全局线路负载 —— 在场景2 里这正是它踩的坑。
    """
    def line_load(ln):
        return sum(c.usage(mid) for mid in c.machines_on(ln))

    placed = {}
    for gid in order:
        for i in range(needs.get(gid, 0)):
            cands = [mid for mid in sorted(c.machines) if c.can_place(gid, mid)]
            if not cands:
                if trace is not None:
                    trace.append(f"✗ {gid} 第{i+1}个副本: 无可行机器, 贪心卡死")
                    for mid in sorted(c.machines):
                        trace.append(f"    {mid}(线路{c.machines[mid].line}): {why_not(c, gid, mid)}")
                return placed, (gid, i)
            best = min(cands, key=lambda mid: (
                c.line_count(gid, c.machines[mid].line),
                line_load(c.machines[mid].line),
                -c.free(mid), mid))
            c.place(gid, best)
            placed.setdefault(gid, []).append(best)
            if trace is not None:
                trace.append(f"  {gid} 第{i+1}个副本 → {best}(线路{c.machines[best].line})"
                             f"  候选: {', '.join(cands)}")
    return placed, None


# ---------------------------------------------------------------- 迁移(降低集中度)

def plan_concentration_moves(c):
    """把超过线路配额(过于集中)的旧副本迁走。直接在 c 上规划并应用。

    返回 (moves, 冲突描述或None)。每步: 从最满的源机器迁到
    "本组副本最少的线路"上的可行机器。
    """
    moves = []
    for gid in sorted(c.groups):
        while True:
            over = [ln for ln in c.lines
                    if c.line_count(gid, ln) > c.max_per_line(gid)]
            if not over:
                break
            ln = over[0]
            srcs = sorted((mid for mid in c.placement[gid]
                           if c.machines[mid].line == ln and c.machines[mid].alive),
                          key=lambda mid: (-c.usage(mid), mid))
            moved = False
            for src in srcs:
                c.unplace(gid, src)
                cands = [mid for mid in sorted(c.machines) if c.can_place(gid, mid)]
                cands.sort(key=lambda mid: (c.line_count(gid, c.machines[mid].line),
                                            -c.free(mid), mid))
                if cands:
                    dst = cands[0]
                    c.place(gid, dst)
                    moves.append(Op("move", gid, dst, src))
                    moved = True
                    break
                c.place(gid, src)          # 无处可去, 放回去
            if not moved:
                return moves, f"{gid}: 线路 {ln} 上 {c.line_count(gid, ln)} 副本过度集中, 但无可用目标机器"
    return moves, None


# ---------------------------------------------------------------- 策略与执行

def plan(c, needs, strategy):
    """在 c 的副本上规划, 返回 (ops, None) 或 (None, 冲突报告)。"""
    work = copy.deepcopy(c)
    ops = []
    if strategy == "rebalance-first":
        moves, err = plan_concentration_moves(work)
        if err:
            return None, err
        ops += moves
    assignment, mf = solve_adds(work, needs)
    if assignment is None:
        return None, conflict_scope(work, needs, mf)
    for gid in sorted(assignment):
        for mid in sorted(assignment[gid]):
            ops.append(Op("add", gid, mid))
            work.place(gid, mid)
    if strategy == "restore-first":
        moves, err = plan_concentration_moves(work)
        if err:
            return None, err
        ops += moves
    return ops, None


def execute(c, ops):
    """按序执行(暂时受阻的 op 跳过下轮再试), move = copy-then-drop。

    返回 (log, peak, peak_total, blocked):
      log        每步 (描述, 各组存活数快照, 本步新达标的组)
      peak       每台机器的占用峰值 —— 迁移的临时占位
      peak_total 全局占用峰值
      blocked    因容量死锁而未执行的 op
    """
    log = []
    peak = {mid: c.usage(mid) for mid in c.machines}
    peak_total = c.total_usage()
    done = set()

    def bump():
        nonlocal peak_total
        for mid in c.machines:
            peak[mid] = max(peak[mid], c.usage(mid))
        peak_total = max(peak_total, c.total_usage())

    pending = list(ops)
    while pending:
        progressed = False
        for op in list(pending):
            if c.free(op.dst) < 1:
                continue                       # 目标机暂时满, 等别的 op 腾出槽位
            if op.kind == "move":
                c.placement[op.gid].append(op.dst)     # copy: 临时多占 1 槽
                bump()
                c.placement[op.gid].remove(op.src)     # drop
                desc = f"MOVE {op.gid} {op.src}→{op.dst}"
            else:
                c.placement[op.gid].append(op.dst)
                desc = f"ADD  {op.gid}→{op.dst}"
            bump()
            newly = [gid for gid in sorted(c.groups)
                     if gid not in done and c.group_ok(gid)]
            done.update(newly)
            log.append((desc, {gid: c.survivors(gid) for gid in sorted(c.groups)}, newly))
            pending.remove(op)
            progressed = True
        if not progressed:
            break
    return log, peak, peak_total, pending


# ---------------------------------------------------------------- 展示

def show_failure_domains(c):
    print("【故障域识别】电源线路聚合:")
    for ln in c.lines:
        ms = c.machines_on(ln)
        racks = {c.machines[m].rack for m in ms}
        azs = {c.machines[m].az for m in ms}
        members = ", ".join(f"{m}({c.machines[m].rack}/{c.machines[m].az})" for m in ms)
        print(f"  线路 {ln}: {members}  ← 跨 {len(racks)} 机架 / {len(azs)} AZ, 共享故障域")
    print("【单线路故障存活评估】(故障前):")
    for gid in sorted(c.groups):
        g = c.groups[gid]
        worst_ln = max(c.lines, key=lambda ln: c.line_count(gid, ln))
        surv = c.survivors(gid)
        mark = "✓" if surv >= g.min_survivors else "✗ 不达标"
        note = (f"  ← {worst_ln} 上 {c.line_count(gid, worst_ln)} 副本过于集中"
                f"(机架/AZ 视角看不出: 分属不同机架)" if surv < g.min_survivors else "")
        print(f"  {gid} target={g.target} min存活={g.min_survivors}: "
              f"最差线路 {worst_ln} 故障 → 存活 {surv} {mark}{note}")


def show_conflict(c, needs, rep):
    print("【无可行方案 —— 冲突范围】")
    total_need = sum(n for n in needs.values() if n > 0)
    for gid, miss in rep["unmet"].items():
        print(f"  组 {gid}: 缺口 {miss} 个副本")
        for ln in c.lines:
            quota = max(0, c.max_per_line(gid) - c.line_count(gid, ln))
            frees = [mid for mid in c.machines_on(ln)
                     if c.machines[mid].alive and c.free(mid) > 0
                     and mid not in c.placement[gid]]
            print(f"    线路 {ln}: 配额余 {quota}, 可用空闲机器 {frees or '无'}")
    print(f"  瓶颈机器(槽位已饱和): "
          + ", ".join(f"{mid}(线路{c.machines[mid].line}, 竞争者: {'/'.join(rep['competitors'][mid])})"
                      for mid in rep["machines"]))
    print(f"  涉及线路: {', '.join(rep['lines'])}")
    supply = sum(c.free(mid) for mid in c.machines)
    holders = sorted({g for ms in rep["competitors"].values() for g in ms})
    print(f"  诊断: 总需求 {total_need} 槽位 > 总供给 {supply} 槽位; "
          f"瓶颈槽位被 {holders} 占用, 组 {sorted(rep['unmet'])} 的需求无处安放")
    print(f"  建议: 在 {', '.join(rep['lines'])} 上扩容 ≥{total_need - supply} 槽位, "
          f"或降低相关组的 min_survivors, 或暂缓部分组的恢复")


def run_strategy(strategy, c0, needs):
    c = copy.deepcopy(c0)
    print(f"\n{'─'*72}\n▶ 策略: {strategy}")
    ops, rep = plan(c, needs, strategy)
    if ops is None:
        if isinstance(rep, dict):
            show_conflict(c, needs, rep)
        else:
            print(f"  规划失败: {rep}")
        return
    print("计划:")
    for i, op in enumerate(ops, 1):
        if op.kind == "add":
            print(f"  {i}. ADD  {op.gid}→{op.dst} (线路{c.machines[op.dst].line})")
        else:
            print(f"  {i}. MOVE {op.gid} {op.src}→{op.dst} "
                  f"(线路{c.machines[op.src].line}→{c.machines[op.dst].line}, 降低集中度)")
    base = {mid: c.usage(mid) for mid in c.machines}
    base_total = c.total_usage()
    log, peak, peak_total, blocked = execute(c, ops)
    print("执行(完成顺序):")
    for i, (desc, surv, newly) in enumerate(log, 1):
        surv_s = " ".join(f"{gid}存活{n}" for gid, n in surv.items())
        mark = f"  ⇒ {','.join(newly)} 达标" if newly else ""
        print(f"  步骤{i}: {desc:<24} [{surv_s}]{mark}")
    if blocked:
        print(f"  !! 容量死锁, 未执行: {[(o.kind, o.gid, o.dst) for o in blocked]}")
    final_total = c.total_usage()
    tmp = peak_total - max(base_total, final_total)
    print(f"临时占位: 全局 基线{base_total} → 峰值{peak_total} → 终态{final_total}"
          f"  (迁移需临时槽位 +{tmp})")
    for mid in sorted(c.machines):
        m = c.machines[mid]
        if not m.alive:
            continue
        t = peak[mid] - max(base[mid], c.usage(mid))
        if peak[mid] != base[mid] or c.usage(mid) != base[mid]:
            mark = f"  ← 临时+{t}" if t > 0 else ""
            print(f"    {mid}: 基线{base[mid]} → 峰值{peak[mid]}/{m.capacity} → 终态{c.usage(mid)}{mark}")
    order = [(gid, i) for i, (_, _, newly) in enumerate(log, 1) for gid in newly]
    print("达标顺序: " + " → ".join(f"{gid}(步骤{i})" for gid, i in order))
    v = c.violations()
    print("校验: " + ("全部通过 ✓" if not v else "✗ " + "; ".join(v)))
    assert not v and not blocked


# ---------------------------------------------------------------- 场景

def build_main_cluster():
    """主拓扑: 4 机架 × 2 AZ, 3 条电源线跨机架/AZ 布线。

    G1 的 4 个副本分属 4 个不同机架、2 个 AZ —— 按机架/AZ 规则完全合规;
    但其中 3 个落在同一条电源线 pA 上(发现线路故障域之前的遗留摆放)。
    """
    machines = [
        Machine("M1", "r1", "az1", "pA", 2),
        Machine("M2", "r1", "az1", "pB", 2),
        Machine("M3", "r2", "az1", "pA", 2, preset_used=1),
        Machine("M4", "r2", "az1", "pC", 2),
        Machine("M5", "r3", "az2", "pB", 2),
        Machine("M6", "r3", "az2", "pC", 2, preset_used=1),
        Machine("M7", "r4", "az2", "pA", 1),
        Machine("M8", "r4", "az2", "pC", 1),
    ]
    groups = [Group("G1", target=4, min_survivors=2),
              Group("G2", target=3, min_survivors=1)]
    c = Cluster(machines, groups)
    c.placement["G1"] = ["M1", "M3", "M7", "M5"]   # pA×3, pB×1 —— 遗留的集中
    c.placement["G2"] = ["M2", "M4", "M6"]         # pB, pC, pC
    return c


def apply_failure(c, mids):
    for mid in mids:
        c.machines[mid].alive = False
    lost = {}
    for gid in c.placement:
        gone = [m for m in c.placement[gid] if m in mids]
        if gone:
            lost[gid] = gone
            c.placement[gid] = [m for m in c.placement[gid] if m not in mids]
    return lost


def scenario1():
    print("=" * 72)
    print("场景1: 机架 r3 断电维护 —— 有限备用容量下两种修复策略对比")
    print("=" * 72)
    c0 = build_main_cluster()
    show_failure_domains(c0)
    lost = apply_failure(c0, ["M5", "M6"])
    print("\n【故障】机架 r3 (M5, M6) 下线")
    for gid, ms in lost.items():
        print(f"  {gid} 丢失副本: {', '.join(ms)} → 剩 {c0.placement[gid]}")
    needs = {gid: g.target - len(c0.placement[gid]) for gid, g in c0.groups.items()}
    print("待恢复: " + ", ".join(f"{gid} 缺 {n}" for gid, n in needs.items() if n > 0))
    print("存活机器空闲槽位: " + ", ".join(
        f"{mid}({c0.machines[mid].line}):{c0.free(mid)}"
        for mid in sorted(c0.machines) if c0.machines[mid].alive))
    for strat in ("restore-first", "rebalance-first"):
        run_strategy(strat, c0, needs)
    print("\n对比: restore-first 先补副本, 迁移时新旧副本在 M1 上短暂重叠, "
          "全局峰值多占 1 个临时槽位;\n      rebalance-first 先迁开集中副本腾出位置, "
          "全程不需要超出终态的临时槽位。备用容量更紧时这个差别决定成败。")


def scenario2():
    print("\n" + "=" * 72)
    print("场景2: 单步贪心耗尽关键备用位(内置反例) vs 最大流联合求解")
    print("=" * 72)

    def build():
        machines = [
            Machine("A1", "r1", "az1", "pX", 2, preset_used=1),   # pX 上仅剩 1 槽
            Machine("A2", "r2", "az1", "pX", 2, preset_used=1),   # pX 上仅剩 1 槽
            Machine("B1", "r3", "az2", "pY", 1),                  # pY 上唯一的槽
        ]
        # G 补 1 副本(无线路要求); H 补 2 副本且任意单线路故障存活≥1 → 必须跨 pX/pY
        return Cluster(machines, [Group("G", 1, 0), Group("H", 2, 1)])

    needs = {"G": 1, "H": 2}
    print("需求: G 补 1; H 补 2 且两副本必须分属不同线路 (min存活=1)")
    print("备用位: A1(pX):1, A2(pX):1, B1(pY):1 —— pY 全线只有 B1 一个槽\n")

    print("▶ 单步贪心(处理顺序 G→H, 每步只看当前最优):")
    c1 = build()
    trace = []
    placed, stuck = greedy_adds(c1, needs, ["G", "H"], trace)
    for line in trace:
        print(line)
    assert stuck == ("H", 1)
    print("⇒ 贪心为 G 挑了'全局最空闲线路'上的 B1, 恰好耗尽 pY 唯一备用位, H 卡死。")

    print("\n▶ 最大流联合求解(一次性考虑所有组的需求):")
    c2 = build()
    assignment, _ = solve_adds(c2, needs)
    assert assignment is not None
    ops = [Op("add", gid, mid) for gid in sorted(assignment) for mid in sorted(assignment[gid])]
    log, _, _, blocked = execute(c2, ops)
    for i, (desc, surv, _) in enumerate(log, 1):
        print(f"  步骤{i}: {desc}")
    print("完成顺序: " + " → ".join(desc.split()[1] for desc, _, _ in log))
    print("校验: " + ("全部通过 ✓" if not c2.violations() else "✗ " + "; ".join(c2.violations())))
    assert not c2.violations() and not blocked
    print("⇒ 求解器把 G 放到 pX 的 A1, 把 pY 唯一的 B1 留给必须用它的 H。")


def scenario3():
    print("\n" + "=" * 72)
    print("场景3: 备用容量硬不足 —— 找不到可行方案时输出冲突范围")
    print("=" * 72)
    machines = [
        Machine("A1", "r1", "az1", "pX", 1),   # pX 唯一空闲槽
        Machine("B1", "r2", "az2", "pY", 1),   # pY 唯一空闲槽
    ]
    c = Cluster(machines, [Group("G", 1, 0), Group("H", 2, 1)])
    needs = {"G": 1, "H": 2}
    print("需求: G 补 1; H 补 2 且必须跨线路 (min存活=1)")
    print("备用位: A1(pX):1, B1(pY):1 —— 共 2 槽, 需求 3 槽\n")
    assignment, mf = solve_adds(c, needs)
    assert assignment is None
    show_conflict(c, needs, conflict_scope(c, needs, mf))


def main():
    scenario1()
    scenario2()
    scenario3()


if __name__ == "__main__":
    main()
