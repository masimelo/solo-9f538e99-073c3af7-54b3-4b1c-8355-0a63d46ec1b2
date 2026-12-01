"""核心预检逻辑。

语义：
- 同组按调用次序配对：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- 会合完成条件：组成员全部到齐，且 op/dtype/numel 一致；broadcast 的 src 也须一致。
- 阻塞语义：每个 rank 当前调用完成后才能推进到下一个调用。
- 某组卡住不影响其余组：每轮把所有“可完成”的会合全部完成，直到没有进展。
- 卡住分类：参数不符（全员到齐但参数不一致）、成员漏调（某成员清单里根本没有
  这次调用）、跨组互等（等待图上存在环，给出完整等待环）。
"""
from __future__ import annotations

from collections import defaultdict

from .models import Call, PrecheckRequest


def run_precheck(req: PrecheckRequest) -> dict:
    groups: dict[str, list[int]] = {g.group_id: list(g.ranks) for g in req.groups}
    traces: dict[int, list[Call]] = {rt.rank: list(rt.calls) for rt in req.ranks}
    all_ranks = sorted(set(traces) | {r for members in groups.values() for r in members})
    for r in all_ranks:
        traces.setdefault(r, [])  # 组成员未提交清单 => 视为空调用序列

    # ordinal[r][i]：rank r 第 i 个调用是它对所属组的第几次调用（从 0 计）
    ordinal: dict[int, list[int]] = {}
    total_to_group: dict[tuple[int, str], int] = {}
    for r, calls in traces.items():
        counter: dict[str, int] = defaultdict(int)
        ordinal[r] = []
        for c in calls:
            ordinal[r].append(counter[c.group_id])
            counter[c.group_id] += 1
        for g, n in counter.items():
            total_to_group[(r, g)] = n

    pc = {r: 0 for r in all_ranks}  # 每个 rank 当前待完成的调用下标

    def head(r: int) -> tuple[str, int] | None:
        if pc[r] >= len(traces[r]):
            return None
        return traces[r][pc[r]].group_id, ordinal[r][pc[r]]

    def signature(call: Call) -> tuple:
        # 参与一致性核对的字段；all_reduce 的 src 恒为 None
        return (call.op, call.dtype, call.numel, call.src if call.op == "broadcast" else None)

    # ---------- 1. 模拟执行：反复完成所有“成员到齐且参数一致”的会合 ----------
    completed: list[dict] = []
    round_no = 0
    while True:
        heads: dict[tuple[str, int], dict[int, Call]] = defaultdict(dict)
        for r in all_ranks:
            h = head(r)
            if h is not None:
                heads[h][r] = traces[r][pc[r]]
        ready = []
        for (g, k), arrived in heads.items():
            if set(arrived) != set(groups[g]):
                continue  # 成员未到齐
            if len({signature(c) for c in arrived.values()}) != 1:
                continue  # 参数不一致，卡住
            ready.append((g, k, arrived))
        if not ready:
            break
        # 不同会合的 rank 集合互不相交（每个 rank 只有一个当前调用），可同轮完成
        for g, k, arrived in sorted(ready, key=lambda t: (t[0], t[1])):
            sample = next(iter(arrived.values()))
            completed.append({
                "round": round_no,
                "group_id": g,
                "group_call_index": k,
                "op": sample.op,
                "dtype": sample.dtype,
                "numel": sample.numel,
                "src": sample.src if sample.op == "broadcast" else None,
                "ranks": sorted(arrived),
                "positions": {str(r): pc[r] for r in sorted(arrived)},
            })
            for r in arrived:
                pc[r] += 1
        round_no += 1

    # ---------- 2. 卡住分析：参数不符 / 成员漏调，并构建等待图 ----------
    stuck_heads: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in all_ranks:
        h = head(r)
        if h is not None:
            stuck_heads[h].append(r)

    param_mismatch: list[dict] = []
    missing_member_calls: list[dict] = []
    wait_edges: dict[int, set[int]] = defaultdict(set)  # rank -> 它在等的 rank
    stuck_info: dict[int, dict] = {}

    for (g, k), arrived in sorted(stuck_heads.items()):
        members = groups[g]
        positions = {str(r): pc[r] for r in sorted(arrived)}
        if set(arrived) == set(members):
            # 全员到齐仍无法完成 => 参数不符
            values: dict[str, dict[str, object]] = defaultdict(dict)
            for r in arrived:
                c = traces[r][pc[r]]
                values["op"][str(r)] = c.op
                values["dtype"][str(r)] = c.dtype
                values["numel"][str(r)] = c.numel
                values["src"][str(r)] = c.src if c.op == "broadcast" else None
            mismatched = {f: v for f, v in values.items() if len(set(v.values())) > 1}
            param_mismatch.append({
                "group_id": g,
                "group_call_index": k,
                "ranks": sorted(arrived),
                "positions": positions,
                "mismatched_fields": mismatched,
            })
            for r in arrived:
                stuck_info[r] = {
                    "reason": "param_mismatch",
                    "group_id": g,
                    "group_call_index": k,
                    "waits_for": [],
                    "missing_calls": [],
                }
        else:
            missing = [m for m in members if m not in arrived]
            # 清单里根本没有第 k 次对该组的调用 => 漏调（永远等不到）
            never = sorted(m for m in missing if total_to_group.get((m, g), 0) <= k)
            # 后面还有该组的调用，但被卡在更早的调用上 => 等待边
            blocked = sorted(m for m in missing if total_to_group.get((m, g), 0) > k)
            if never:
                missing_member_calls.append({
                    "group_id": g,
                    "group_call_index": k,
                    "arrived": [{"rank": r, "position": pc[r]} for r in sorted(arrived)],
                    "missing_ranks": [
                        {"rank": m, "submitted_calls_to_group": total_to_group.get((m, g), 0)}
                        for m in never
                    ],
                })
            for r in arrived:
                wait_edges[r].update(blocked)
                stuck_info[r] = {
                    "reason": "waiting_for_member" if blocked else "missing_member_call",
                    "group_id": g,
                    "group_call_index": k,
                    "waits_for": blocked,
                    "missing_calls": never,
                }

    # ---------- 3. 跨组互等：在等待图上找环，给出完整等待环 ----------
    raw_cycles = _find_cycles(wait_edges)
    cycles: list[dict] = []
    in_cycle: set[int] = set()
    for scc, path in raw_cycles:
        in_cycle.update(scc)
        steps = []
        for a, b in zip(path, path[1:]):
            c = traces[a][pc[a]]
            steps.append({
                "rank": a,
                "group_id": c.group_id,
                "position": pc[a],
                "group_call_index": ordinal[a][pc[a]],
                "op": c.op,
                "waits_for": b,
            })
        cycles.append({"ranks_in_cycle": scc, "cycle": steps})
    for r in in_cycle:
        if r in stuck_info and stuck_info[r]["reason"] == "waiting_for_member":
            stuck_info[r]["reason"] = "deadlock_cycle"

    stuck_ranks = [
        {"rank": r, "position": pc[r], **stuck_info[r]}
        for r in sorted(stuck_info)
    ]

    total_calls = sum(len(c) for c in traces.values())
    done_calls = sum(pc[r] for r in all_ranks)
    return {
        "ok": not stuck_ranks,
        "summary": {
            "groups": len(groups),
            "ranks": len(all_ranks),
            "submitted_calls": total_calls,
            "completed_calls": done_calls,
            "stuck_calls": total_calls - done_calls,
            "param_mismatch": len(param_mismatch),
            "missing_member_calls": len(missing_member_calls),
            "deadlock_cycles": len(cycles),
        },
        "completed_calls": completed,
        "issues": {
            "param_mismatch": param_mismatch,
            "missing_member_calls": missing_member_calls,
            "deadlock_cycles": cycles,
        },
        "stuck_ranks": stuck_ranks,
    }


def _find_cycles(adj: dict[int, set[int]]) -> list[tuple[list[int], list[int]]]:
    """在等待图上找强连通分量，返回 [(分量成员, 一条完整等待环路径[首尾相同])]。"""
    nodes = set(adj) | {v for vs in adj.values() for v in vs}
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []
    counter = 0

    def strongconnect(v: int) -> None:
        nonlocal counter
        index_of[v] = low[v] = counter
        counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, ()):
            if w not in index_of:
                strongconnect(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index_of[w])
        if low[v] == index_of[v]:
            scc = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:  # 等待边不会自指，分量大于 1 即存在环
                sccs.append(sorted(scc))

    for v in sorted(nodes):
        if v not in index_of:
            strongconnect(v)

    return [(scc, _extract_cycle(set(scc), adj)) for scc in sccs]


def _extract_cycle(scc: set[int], adj: dict[int, set[int]]) -> list[int]:
    """在强连通分量内从最小 rank 出发找一条回到起点的环路径。"""
    start = min(scc)
    path = [start]
    on_path = {start}

    def dfs(u: int) -> bool:
        for v in sorted(adj.get(u, ())):
            if v not in scc:
                continue
            if v == start:
                return True
            if v not in on_path:
                on_path.add(v)
                path.append(v)
                if dfs(v):
                    return True
                path.pop()
                on_path.discard(v)
        return False

    dfs(start)  # 强连通分量保证存在经过起点的环
    return path + [start]
