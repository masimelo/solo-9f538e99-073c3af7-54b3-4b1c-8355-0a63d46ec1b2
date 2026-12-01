"""核心预检逻辑。

语义：
- 同组按调用次序配对：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- 会合完成条件：组成员全部到齐，且 op/dtype/numel 一致；broadcast 的 src 也须一致。
- 阻塞语义：每个 rank 当前调用完成后才能推进到下一个调用。
- 某组卡住不影响其余组：只要能会合的组就继续推进。
- 卡住分类：参数不符（全员到齐但参数不一致）、成员漏调（某成员清单里根本没有
  这次调用）、跨组互等（等待图上存在环，给出完整等待环）。

推进算法（近线性）：
- 旧的“逐轮扫描所有 rank”是 O(轮数 * rank 数)：少数 rank 连做几千次子组归约时，
  其余 rank 每轮都被空扫一遍，报告要等很久。
- 这里预先按 (组, 组内第 k 次) 建立会合索引（总规模 = 调用总数），再按依赖关系
  推进：一个会合在“所有成员的这次调用都已到达且参数一致”时完成；其完成轮次
  = 各成员上一次调用完成轮次的最大值 + 1（首次调用为 0）。同一轮开始时已到齐的
  会合在该轮完成，各 rank 的下一次调用从下一轮起参与。
- 复杂度 O(组成员总数 + 各 rank 调用总数 + 卡住分析规模)，不再逐轮空扫。
"""
from __future__ import annotations

from collections import defaultdict
import heapq

from .models import Call, PrecheckRequest


def run_precheck(req: PrecheckRequest) -> dict:
    groups: dict[str, list[int]] = {g.group_id: list(g.ranks) for g in req.groups}
    group_sizes: dict[str, int] = {g: len(members) for g, members in groups.items()}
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

    def signature(call: Call) -> tuple:
        # 参与一致性核对的字段；all_reduce 的 src 恒为 None
        return (call.op, call.dtype, call.numel, call.src if call.op == "broadcast" else None)

    # 会合索引：key=(组, 组内第 k 次) -> 各成员在此会合中的调用位置 [(rank, position)]
    # 每个 (rank, key) 至多出现一次（k 就是该 rank 对组调用次序）。
    rendezvous_calls: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for r in all_ranks:
        for p, c in enumerate(traces[r]):
            rendezvous_calls[(c.group_id, ordinal[r][p])].append((r, p))

    # 会合能否完成：成员到齐 + 参数一致。到不齐或参数不一致的会合永远不完成。
    rendezvous_ok: dict[tuple[str, int], bool] = {}
    for key, calls in rendezvous_calls.items():
        g, _ = key
        if len(calls) != group_sizes[g]:
            rendezvous_ok[key] = False
            continue
        first = traces[calls[0][0]][calls[0][1]]
        sig = signature(first)
        rendezvous_ok[key] = all(
            signature(traces[r][p]) == sig for r, p in calls
        )

    # ---------- 1. 模拟执行：按依赖关系一次性推进，不再逐轮扫描所有 rank ----------
    pc: dict[int, int] = {r: 0 for r in all_ranks}  # 每个 rank 当前待完成的调用下标
    call_round: dict[int, list[int | None]] = {
        r: [None] * len(traces[r]) for r in all_ranks
    }
    arrived: dict[tuple[str, int], int] = defaultdict(int)
    # 待完成队列：(轮次, 组, 组内第 k 次)。同一轮开始时已到齐的会合在同一批完成，
    # 各 rank 推进后的下一次调用从下一轮起参与。
    heap: list[tuple[int, str, int]] = []
    scheduled: set[tuple[str, int]] = set()

    for r in all_ranks:
        if traces[r]:
            arrived[(traces[r][0].group_id, ordinal[r][0])] += 1
    for key in rendezvous_calls:
        if rendezvous_ok[key] and arrived[key] == group_sizes[key[0]]:
            scheduled.add(key)
            heapq.heappush(heap, (0, key[0], key[1]))  # 全是各成员的首个调用

    completed: list[dict] = []
    while heap:
        round_no = heap[0][0]
        ready: list[tuple[str, int]] = []
        while heap and heap[0][0] == round_no:
            _, g, k = heapq.heappop(heap)
            ready.append((g, k))
        ready.sort()
        advanced: list[tuple[int, tuple[str, int]]] = []
        for key in ready:
            g, k = key
            calls = rendezvous_calls[key]
            sample = traces[calls[0][0]][calls[0][1]]
            completed.append({
                "round": round_no,
                "group_id": g,
                "group_call_index": k,
                "op": sample.op,
                "dtype": sample.dtype,
                "numel": sample.numel,
                "src": sample.src if sample.op == "broadcast" else None,
                "ranks": sorted(r for r, _ in calls),
                "positions": {str(r): p for r, p in sorted(calls)},
            })
            for r, p in calls:
                call_round[r][p] = round_no
                pc[r] = p + 1
                if pc[r] < len(traces[r]):
                    nxt = (traces[r][pc[r]].group_id, ordinal[r][pc[r]])
                    arrived[nxt] += 1
                    advanced.append((r, nxt))
        # 本轮所有会合完成、各 rank 推进后，才让下一次调用从下一轮参与。
        for r, nxt in advanced:
            if (nxt in scheduled or not rendezvous_ok[nxt]
                    or arrived[nxt] != group_sizes[nxt[0]]):
                continue
            scheduled.add(nxt)
            nxt_round = 0
            for member, pos in rendezvous_calls[nxt]:
                if pos > 0:
                    nxt_round = max(nxt_round, call_round[member][pos - 1] + 1)
            heapq.heappush(heap, (nxt_round, nxt[0], nxt[1]))

    # ---------- 2. 卡住分析：参数不符 / 成员漏调，并构建等待图 ----------
    def head(r: int) -> tuple[str, int] | None:
        if pc[r] >= len(traces[r]):
            return None
        return traces[r][pc[r]].group_id, ordinal[r][pc[r]]

    stuck_heads: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in all_ranks:
        h = head(r)
        if h is not None:
            stuck_heads[h].append(r)

    param_mismatch: list[dict] = []
    missing_member_calls: list[dict] = []
    wait_edges: dict[int, set[int]] = defaultdict(set)  # rank -> 它在等的 rank
    stuck_info: dict[int, dict] = {}

    for (g, k), arrived_ranks in sorted(stuck_heads.items()):
        members = groups[g]
        positions = {str(r): pc[r] for r in sorted(arrived_ranks)}
        arrived_set = set(arrived_ranks)
        if arrived_set == set(members):
            # 全员到齐仍无法完成 => 参数不符
            values: dict[str, dict[str, object]] = defaultdict(dict)
            for r in arrived_ranks:
                c = traces[r][pc[r]]
                values["op"][str(r)] = c.op
                values["dtype"][str(r)] = c.dtype
                values["numel"][str(r)] = c.numel
                values["src"][str(r)] = c.src if c.op == "broadcast" else None
            mismatched = {f: v for f, v in values.items() if len(set(v.values())) > 1}
            param_mismatch.append({
                "group_id": g,
                "group_call_index": k,
                "ranks": sorted(arrived_ranks),
                "positions": positions,
                "mismatched_fields": mismatched,
            })
            for r in arrived_ranks:
                stuck_info[r] = {
                    "reason": "param_mismatch",
                    "group_id": g,
                    "group_call_index": k,
                    "waits_for": [],
                    "missing_calls": [],
                }
        else:
            missing = [m for m in members if m not in arrived_set]
            # 清单里根本没有第 k 次对该组的调用 => 漏调（永远等不到）
            never = sorted(m for m in missing if total_to_group.get((m, g), 0) <= k)
            # 后面还有该组的调用，但被卡在更早的调用上 => 等待边
            blocked = sorted(m for m in missing if total_to_group.get((m, g), 0) > k)
            if never:
                missing_member_calls.append({
                    "group_id": g,
                    "group_call_index": k,
                    "arrived": [{"rank": r, "position": pc[r]} for r in sorted(arrived_ranks)],
                    "missing_ranks": [
                        {"rank": m, "submitted_calls_to_group": total_to_group.get((m, g), 0)}
                        for m in never
                    ],
                })
            for r in arrived_ranks:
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
    """在等待图上找强连通分量，返回 [(分量成员, 一条完整等待环路径[首尾相同])]。

    迭代版 Tarjan：避免长等待环触发 Python 递归深度上限，复杂度保持线性。
    """
    nodes = set(adj) | {v for vs in adj.values() for v in vs}
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    sccs: list[list[int]] = []
    counter = 0

    def push(v: int) -> None:
        nonlocal counter
        index_of[v] = low[v] = counter
        counter += 1
        stack.append(v)
        on_stack.add(v)

    for root in sorted(nodes):
        if root in index_of:
            continue
        push(root)
        # 调用栈：(节点, 已处理到第几个邻居, 邻居列表)；邻居按 rank 排序
        call_stack: list[tuple[int, int, list[int]]] = [
            (root, 0, sorted(adj.get(root, ()))),
        ]
        while call_stack:
            v, next_i, neighbours = call_stack[-1]
            descended = False
            i = next_i
            while i < len(neighbours):
                w = neighbours[i]
                i += 1
                if w not in index_of:
                    call_stack[-1] = (v, i, neighbours)
                    push(w)
                    call_stack.append((w, 0, sorted(adj.get(w, ()))))
                    descended = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index_of[w])
            if descended:
                continue
            call_stack.pop()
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
            if call_stack:
                parent = call_stack[-1][0]
                low[parent] = min(low[parent], low[v])

    return [(scc, _extract_cycle(set(scc), adj)) for scc in sccs]


def _extract_cycle(scc: set[int], adj: dict[int, set[int]]) -> list[int]:
    """在强连通分量内从最小 rank 出发找一条回到起点的环路径（迭代 DFS）。"""
    start = min(scc)
    path = [start]
    on_path = {start}
    # 调用栈：[(节点, 待尝试的邻居列表, 下一个邻居下标)]
    call_stack: list[tuple[int, list[int], int]] = [
        (start, sorted(adj.get(start, ())), 0)
    ]
    while call_stack:
        u, neighbours, i = call_stack[-1]
        while i < len(neighbours):
            v = neighbours[i]
            i += 1
            if v not in scc:
                continue
            if v == start:
                return path + [start]
            if v not in on_path:
                on_path.add(v)
                path.append(v)
                call_stack[-1] = (u, neighbours, i)
                call_stack.append((v, sorted(adj.get(v, ())), 0))
                break
        else:
            call_stack.pop()
            if call_stack:
                path.pop()
                on_path.discard(u)
    return path + [start]
