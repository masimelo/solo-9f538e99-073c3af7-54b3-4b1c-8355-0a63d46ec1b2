"""预检服务的端到端测试（TestClient 直接打 API）。"""
from __future__ import annotations

import copy

from fastapi.testclient import TestClient

from app.main import app
from app.models import (
    CROSS_GROUP_DEADLOCK,
    MISSING_MEMBER,
    NORMAL_INTERLEAVE,
    PARAM_MISMATCH,
)

client = TestClient(app)


def post(payload: dict):
    return client.post("/precheck", json=payload)


# ------------------------------------------------------------- 正常场景

def test_normal_interleave_all_complete():
    """两组交错：G2 先会合，rank1 推进后 G1 再会合，全部完成。"""
    resp = post(NORMAL_INTERLEAVE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["stuck_ranks"] == []
    assert body["issues"] == {
        "param_mismatch": [],
        "missing_member_calls": [],
        "deadlock_cycles": [],
    }
    done = body["completed_calls"]
    assert len(done) == 2
    # G2 第 0 轮先完成（rank1 的 G1 调用被它前面的 G2 调用阻塞，体现阻塞语义）
    assert done[0]["group_id"] == "G2" and done[0]["round"] == 0
    assert done[0]["positions"] == {"1": 0, "2": 0}
    assert done[0]["src"] == 1
    # G1 第 1 轮完成
    assert done[1]["group_id"] == "G1" and done[1]["round"] == 1
    assert done[1]["positions"] == {"0": 0, "1": 1}
    assert body["summary"]["completed_calls"] == 4  # 2 次会合 x 各 2 个成员


def test_same_group_pairs_by_call_order():
    """同组按调用次序配对：第 0、1 次调用分别会合。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G1", "op": "broadcast", "dtype": "int64", "numel": 4, "src": 0},
            ]},
            {"rank": 1, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G1", "op": "broadcast", "dtype": "int64", "numel": 4, "src": 0},
            ]},
        ],
    }
    body = post(payload).json()
    assert body["ok"] is True
    assert [c["group_call_index"] for c in body["completed_calls"]] == [0, 1]


# ------------------------------------------------------------- 参数不符

def test_param_mismatch_numel():
    resp = post(PARAM_MISMATCH)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert body["completed_calls"] == []
    issues = body["issues"]["param_mismatch"]
    assert len(issues) == 1
    issue = issues[0]
    assert issue["group_id"] == "G1" and issue["group_call_index"] == 0
    assert issue["ranks"] == [0, 1]
    assert issue["positions"] == {"0": 0, "1": 0}
    assert set(issue["mismatched_fields"]) == {"numel"}
    assert issue["mismatched_fields"]["numel"] == {"0": 1024, "1": 2048}
    assert {s["rank"] for s in body["stuck_ranks"]} == {0, 1}
    assert all(s["reason"] == "param_mismatch" for s in body["stuck_ranks"])


def test_param_mismatch_broadcast_src():
    """broadcast 的 src 不一致也算参数不符。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
        "ranks": [
            {"rank": r, "calls": [
                {"group_id": "G1", "op": "broadcast", "dtype": "float32",
                 "numel": 16, "src": src},
            ]}
            for r, src in [(0, 0), (1, 0), (2, 2)]
        ],
    }
    body = post(payload).json()
    assert body["ok"] is False
    issue = body["issues"]["param_mismatch"][0]
    assert set(issue["mismatched_fields"]) == {"src"}
    assert issue["mismatched_fields"]["src"] == {"0": 0, "1": 0, "2": 2}


def test_mismatch_does_not_block_other_groups():
    """一组参数不符卡住，其余组照常核完。"""
    payload = copy.deepcopy(PARAM_MISMATCH)
    payload["groups"].append({"group_id": "G2", "ranks": [2, 3]})
    payload["ranks"] += [
        {"rank": 2, "calls": [
            {"group_id": "G2", "op": "all_reduce", "dtype": "float16", "numel": 64},
        ]},
        {"rank": 3, "calls": [
            {"group_id": "G2", "op": "all_reduce", "dtype": "float16", "numel": 64},
        ]},
    ]
    body = post(payload).json()
    assert body["ok"] is False
    assert [c["group_id"] for c in body["completed_calls"]] == ["G2"]
    assert len(body["issues"]["param_mismatch"]) == 1


# ------------------------------------------------------------- 成员漏调

def test_missing_member_call():
    body = post(MISSING_MEMBER).json()
    assert body["ok"] is False
    issues = body["issues"]["missing_member_calls"]
    assert len(issues) == 1
    issue = issues[0]
    assert issue["group_id"] == "G1" and issue["group_call_index"] == 0
    assert issue["arrived"] == [{"rank": 0, "position": 0}, {"rank": 1, "position": 0}]
    assert issue["missing_ranks"] == [{"rank": 2, "submitted_calls_to_group": 0}]
    assert body["issues"]["deadlock_cycles"] == []
    reasons = {s["rank"]: s["reason"] for s in body["stuck_ranks"]}
    assert reasons == {0: "missing_member_call", 1: "missing_member_call"}


def test_missing_second_call_to_same_group():
    """成员对组只调了 1 次，第 2 次会合缺人 => 漏调；第 1 次照常完成。"""
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 1, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
        ],
    }
    body = post(payload).json()
    assert body["ok"] is False
    assert len(body["completed_calls"]) == 1
    issue = body["issues"]["missing_member_calls"][0]
    assert issue["group_call_index"] == 1
    assert issue["arrived"] == [{"rank": 0, "position": 1}]
    assert issue["missing_ranks"] == [{"rank": 1, "submitted_calls_to_group": 1}]


# ------------------------------------------------------------- 跨组互等

def test_cross_group_deadlock_cycle():
    """0->1->2->0 三环互等；无关的 G4 照常完成。"""
    body = post(CROSS_GROUP_DEADLOCK).json()
    assert body["ok"] is False
    # G4 正常完成
    assert [c["group_id"] for c in body["completed_calls"]] == ["G4"]
    # 恰好一个等待环，覆盖 0/1/2
    cycles = body["issues"]["deadlock_cycles"]
    assert len(cycles) == 1
    assert cycles[0]["ranks_in_cycle"] == [0, 1, 2]
    steps = cycles[0]["cycle"]
    assert len(steps) == 3
    waits = {s["rank"]: s["waits_for"] for s in steps}
    assert waits == {0: 1, 1: 2, 2: 0}
    groups = {s["rank"]: s["group_id"] for s in steps}
    assert groups == {0: "G1", 1: "G2", 2: "G3"}
    # 每个 stuck rank 都标为 deadlock_cycle
    reasons = {s["rank"]: s["reason"] for s in body["stuck_ranks"]}
    assert reasons == {0: "deadlock_cycle", 1: "deadlock_cycle", 2: "deadlock_cycle"}


def test_two_group_two_rank_cycle():
    """经典互等：rank0 先 G1 后 G2，rank1 先 G2 后 G1。"""
    call = lambda g: {"group_id": g, "op": "all_reduce", "dtype": "float32", "numel": 8}
    payload = {
        "groups": [
            {"group_id": "G1", "ranks": [0, 1]},
            {"group_id": "G2", "ranks": [0, 1]},
        ],
        "ranks": [
            {"rank": 0, "calls": [call("G1"), call("G2")]},
            {"rank": 1, "calls": [call("G2"), call("G1")]},
        ],
    }
    body = post(payload).json()
    assert body["ok"] is False
    assert body["completed_calls"] == []
    cycles = body["issues"]["deadlock_cycles"]
    assert len(cycles) == 1
    assert cycles[0]["ranks_in_cycle"] == [0, 1]
    waits = {s["rank"]: s["waits_for"] for s in cycles[0]["cycle"]}
    assert waits == {0: 1, 1: 0}


def test_waiting_chain_without_cycle_is_not_reported_as_cycle():
    """等待链末端是参数不符：有卡住但不成环，不应报互等。"""
    payload = {
        "groups": [
            {"group_id": "G1", "ranks": [0, 1]},
            {"group_id": "G2", "ranks": [1, 2]},
        ],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 1, "calls": [
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 8},
                {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
            ]},
            {"rank": 2, "calls": [
                {"group_id": "G2", "op": "all_reduce", "dtype": "float32", "numel": 16},
            ]},
        ],
    }
    body = post(payload).json()
    assert body["ok"] is False
    assert body["issues"]["deadlock_cycles"] == []
    assert len(body["issues"]["param_mismatch"]) == 1
    reasons = {s["rank"]: s["reason"] for s in body["stuck_ranks"]}
    assert reasons[0] == "waiting_for_member"
    assert reasons[1] == reasons[2] == "param_mismatch"


# ------------------------------------------------------------- 入参校验

def test_broadcast_requires_src():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0]}],
        "ranks": [{"rank": 0, "calls": [
            {"group_id": "G1", "op": "broadcast", "dtype": "float32", "numel": 8},
        ]}],
    }
    assert post(payload).status_code == 422


def test_all_reduce_rejects_src():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0]}],
        "ranks": [{"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8, "src": 0},
        ]}],
    }
    assert post(payload).status_code == 422


def test_unknown_group_rejected():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0]}],
        "ranks": [{"rank": 0, "calls": [
            {"group_id": "GX", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]}],
    }
    resp = post(payload)
    assert resp.status_code == 400
    assert "未定义的组" in resp.json()["detail"]


def test_non_member_call_rejected():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [{"rank": 2, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 8},
        ]}],
    }
    resp = post(payload)
    assert resp.status_code == 400
    assert "不是组" in resp.json()["detail"]


def test_broadcast_src_must_be_member():
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}],
        "ranks": [
            {"rank": 0, "calls": [
                {"group_id": "G1", "op": "broadcast", "dtype": "float32", "numel": 8, "src": 9},
            ]},
            {"rank": 1, "calls": [
                {"group_id": "G1", "op": "broadcast", "dtype": "float32", "numel": 8, "src": 9},
            ]},
        ],
    }
    resp = post(payload)
    assert resp.status_code == 400
    assert "src" in resp.json()["detail"]


def test_duplicate_group_id_rejected():
    payload = {
        "groups": [
            {"group_id": "G1", "ranks": [0]},
            {"group_id": "G1", "ranks": [1]},
        ],
        "ranks": [],
    }
    assert post(payload).status_code == 400


def test_healthz():
    assert client.get("/healthz").json() == {"status": "ok"}


# ------------------------------------------------------------- 推进语义与规模

def _sub_then_global(ranks_total: int, sub_calls: int, mismatch_global: bool = False):
    """少数 rank 连做 sub_calls 次子组归约，其余 rank 只等一次全局归约。"""
    groups = [
        {"group_id": "SUB", "ranks": [0, 1]},
        {"group_id": "GLOBAL", "ranks": list(range(ranks_total))},
    ]
    ranks = []
    for r in range(ranks_total):
        calls = []
        if r in (0, 1):
            calls += [{"group_id": "SUB", "op": "all_reduce", "dtype": "float32", "numel": 8}] * sub_calls
        numel = 4096 if (mismatch_global and r == ranks_total - 1) else 8
        calls.append({"group_id": "GLOBAL", "op": "all_reduce", "dtype": "float32", "numel": numel})
        ranks.append({"rank": r, "calls": calls})
    return {"groups": groups, "ranks": ranks}


def test_long_subgroup_then_global_reduce():
    """长子组清单后接全局归约：全局会合要等两个 rank 走完子组，但只按调用深度推进。

    rank0/1 的 5000 次子组归约各占一轮（彼此串联）；其余 rank 的首个调用（全局归约）
    在这些轮次里原地等待，不会被反复空扫。全局归约在第 5000 轮完成。
    """
    body = post(_sub_then_global(ranks_total=8, sub_calls=5000)).json()
    assert body["ok"] is True
    done = body["completed_calls"]
    sub = [c for c in done if c["group_id"] == "SUB"]
    glob = [c for c in done if c["group_id"] == "GLOBAL"]
    assert len(sub) == 5000 and len(glob) == 1
    assert [c["round"] for c in sub] == list(range(5000))
    assert glob[0]["round"] == 5000  # 两个子组 rank 的下一次调用从下一轮起参与
    assert glob[0]["positions"] == {str(r): (5000 if r in (0, 1) else 0) for r in range(8)}


def test_global_reduce_mismatch_after_long_subgroup():
    """长子组清单接通全局归约，但全局归约参数不符：只报这一处，子组照常完成。"""
    body = post(_sub_then_global(ranks_total=8, sub_calls=3000, mismatch_global=True)).json()
    assert body["ok"] is False
    assert len(body["completed_calls"]) == 3000  # 只完成 3000 次子组；全局归约卡在参数不符
    issue = body["issues"]["param_mismatch"][0]
    assert issue["group_id"] == "GLOBAL" and issue["group_call_index"] == 0
    assert set(issue["mismatched_fields"]) == {"numel"}
    assert issue["positions"] == {str(r): (3000 if r in (0, 1) else 0) for r in range(8)}
    assert {s["rank"] for s in body["stuck_ranks"]} == set(range(8))
    assert all(s["reason"] == "param_mismatch" for s in body["stuck_ranks"])


def test_same_round_rendezvous_completes_together():
    """同一轮开始时已到齐的两个会合在同一轮完成，而不是一个会合占一轮。"""
    call = lambda g: {"group_id": g, "op": "all_reduce", "dtype": "float32", "numel": 8}
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}, {"group_id": "G2", "ranks": [2, 3]}],
        "ranks": [
            {"rank": 0, "calls": [call("G1")]},
            {"rank": 1, "calls": [call("G1")]},
            {"rank": 2, "calls": [call("G2")]},
            {"rank": 3, "calls": [call("G2")]},
        ],
    }
    done = post(payload).json()["completed_calls"]
    assert [c["round"] for c in done] == [0, 0]


def test_one_stuck_group_does_not_stop_other_groups():
    """G1 卡在参数不符；G2 后续多个会合照常逐轮完成。"""
    call = lambda g, n: {"group_id": g, "op": "all_reduce", "dtype": "float32", "numel": n}
    payload = {
        "groups": [{"group_id": "G1", "ranks": [0, 1]}, {"group_id": "G2", "ranks": [2, 3]}],
        "ranks": [
            {"rank": 0, "calls": [call("G1", 8)]},
            {"rank": 1, "calls": [call("G1", 16)]},
            {"rank": 2, "calls": [call("G2", 8)] * 3},
            {"rank": 3, "calls": [call("G2", 8)] * 3},
        ],
    }
    body = post(payload).json()
    assert body["ok"] is False
    assert [c["round"] for c in body["completed_calls"]] == [0, 1, 2]
    assert len(body["issues"]["param_mismatch"]) == 1


def test_deep_wait_cycle_not_limited_by_recursion_depth():
    """上千 rank 的等待环：迭代版环检测不受 Python 递归深度限制。"""
    n = 300
    call = lambda g: {"group_id": g, "op": "all_reduce", "dtype": "float32", "numel": 8}
    payload = {
        "groups": [{"group_id": f"G{i}", "ranks": [i, (i + 1) % n]} for i in range(n)],
        "ranks": [
            {"rank": i, "calls": [call(f"G{i}"), call(f"G{(i - 1) % n}")]}
            for i in range(n)
        ],
    }
    body = post(payload).json()
    assert len(body["issues"]["deadlock_cycles"]) == 1
    assert body["issues"]["deadlock_cycles"][0]["ranks_in_cycle"] == list(range(n))
    assert len(body["issues"]["deadlock_cycles"][0]["cycle"]) == n
