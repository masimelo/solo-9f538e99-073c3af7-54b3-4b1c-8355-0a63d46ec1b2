"""请求/响应模型。

预检范围：仅 SUM 语义的 all_reduce 与 broadcast 两种阻塞集合调用。
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------- 请求模型

class Call(BaseModel):
    """单个阻塞集合通信调用（在各 rank 的清单中按执行顺序排列）。"""

    group_id: str = Field(description="该调用所属的进程组")
    op: Literal["all_reduce", "broadcast"] = Field(
        description="集合原语；all_reduce 仅覆盖 SUM 语义"
    )
    dtype: str = Field(min_length=1, description="数据类型，如 float32 / float16 / int64")
    numel: int = Field(gt=0, description="元素个数")
    src: Optional[int] = Field(
        default=None,
        description="broadcast 的源 rank（须为组成员，且全组一致）；all_reduce 不得填写",
    )

    @model_validator(mode="after")
    def _check_src(self) -> "Call":
        if self.op == "broadcast" and self.src is None:
            raise ValueError("broadcast 必须填写 src")
        if self.op == "all_reduce" and self.src is not None:
            raise ValueError("all_reduce 不接受 src 字段")
        return self


class ProcessGroup(BaseModel):
    """一个进程组及其成员 rank。"""

    group_id: str = Field(description="进程组标识，请求内唯一")
    ranks: list[int] = Field(min_length=1, description="成员 rank 列表")

    @model_validator(mode="after")
    def _check_unique(self) -> "ProcessGroup":
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("组成员 rank 重复")
        return self


class RankTrace(BaseModel):
    """单个 rank 按执行顺序排列的阻塞调用清单。"""

    rank: int
    calls: list[Call] = Field(default_factory=list, description="按执行顺序排列")


# ---- /docs 中可直接选用的请求样例 ----

NORMAL_INTERLEAVE = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
    ],
}

PARAM_MISMATCH = {
    "groups": [{"group_id": "G1", "ranks": [0, 1]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 2048},
        ]},
    ],
}

MISSING_MEMBER = {
    "groups": [{"group_id": "G1", "ranks": [0, 1, 2]}],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": []},
    ],
}

CROSS_GROUP_DEADLOCK = {
    "groups": [
        {"group_id": "G1", "ranks": [0, 1]},
        {"group_id": "G2", "ranks": [1, 2]},
        {"group_id": "G3", "ranks": [0, 2]},
        {"group_id": "G4", "ranks": [3, 4]},
    ],
    "ranks": [
        {"rank": 0, "calls": [
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
        ]},
        {"rank": 1, "calls": [
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
            {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024},
        ]},
        {"rank": 2, "calls": [
            {"group_id": "G3", "op": "broadcast", "dtype": "float32", "numel": 256, "src": 0},
            {"group_id": "G2", "op": "broadcast", "dtype": "float32", "numel": 512, "src": 1},
        ]},
        {"rank": 3, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
        {"rank": 4, "calls": [
            {"group_id": "G4", "op": "all_reduce", "dtype": "float16", "numel": 128},
        ]},
    ],
}

_SUB = {"group_id": "SUB", "op": "all_reduce", "dtype": "float32", "numel": 8}


def _sub_then_global(sub_calls: int, global_numel: int, ranks_total: int = 4) -> dict:
    """rank0/1 连做 sub_calls 次子组归约后再做一次全局归约，其余 rank 直接等全局归约。"""
    groups = [
        {"group_id": "SUB", "ranks": [0, 1]},
        {"group_id": "GLOBAL", "ranks": list(range(ranks_total))},
    ]
    ranks = []
    for r in range(ranks_total):
        calls = [dict(_SUB) for _ in range(sub_calls)] if r in (0, 1) else []
        calls.append({
            "group_id": "GLOBAL", "op": "all_reduce", "dtype": "float32",
            "numel": global_numel if r == ranks_total - 1 else 8,
        })
        ranks.append({"rank": r, "calls": calls})
    return {"groups": groups, "ranks": ranks}


LONG_SUBGROUP_THEN_GLOBAL = _sub_then_global(sub_calls=20, global_numel=8)
LONG_SUBGROUP_GLOBAL_MISMATCH = _sub_then_global(sub_calls=12, global_numel=4096)


class PrecheckRequest(BaseModel):
    """预检请求：各进程组成员 + 各 rank 按执行顺序排列的阻塞调用清单。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"summary": "正常交错：两组交错，全部完成", "value": NORMAL_INTERLEAVE},
                {"summary": "参数不符：numel 不一致", "value": PARAM_MISMATCH},
                {"summary": "成员漏调：rank 2 未调用 G1", "value": MISSING_MEMBER},
                {"summary": "跨组互等：0→1→2→0 等待环，G4 照常完成", "value": CROSS_GROUP_DEADLOCK},
                {"summary": "长子组清单接通全局归约：20 次子组归约后全局会合", "value": LONG_SUBGROUP_THEN_GLOBAL},
                {"summary": "长子组清单后全局归约参数不符：numel 不一致", "value": LONG_SUBGROUP_GLOBAL_MISMATCH},
            ]
        }
    )

    groups: list[ProcessGroup] = Field(min_length=1, description="进程组及成员")
    ranks: list[RankTrace] = Field(
        default_factory=list,
        description="各 rank 的阻塞调用清单；未提交的组成员按空清单处理",
    )


# ---------------------------------------------------------------- 响应模型

class CompletedCall(BaseModel):
    """一次成功会合的调用。"""

    round: int = Field(description="第几轮完成的（同一轮内互不依赖）")
    group_id: str
    group_call_index: int = Field(description="组内第几次调用（按各成员对该组的调用次序配对，从 0 计）")
    op: str
    dtype: str
    numel: int
    src: Optional[int]
    ranks: list[int]
    positions: dict[str, int] = Field(description="各成员该次调用在各自清单中的位置（key 为 rank 的字符串形式）")


class ParamMismatchIssue(BaseModel):
    """参数不符：全员到齐但 op/dtype/numel/src 不一致。"""

    group_id: str
    group_call_index: int
    ranks: list[int]
    positions: dict[str, int]
    mismatched_fields: dict[str, dict[str, Any]] = Field(
        description="不一致的字段 -> {rank: 该 rank 提交的取值}"
    )


class ArrivedRank(BaseModel):
    rank: int
    position: int


class MissingRank(BaseModel):
    rank: int
    submitted_calls_to_group: int = Field(description="该 rank 对此组实际提交的调用次数")


class MissingMemberIssue(BaseModel):
    """成员漏调：有成员到齐等待，但某成员提交的清单里根本没有这次调用。"""

    group_id: str
    group_call_index: int
    arrived: list[ArrivedRank]
    missing_ranks: list[MissingRank]


class CycleStep(BaseModel):
    """等待环上的一步：rank 卡在某次调用上，等待下一个 rank。"""

    rank: int
    group_id: str
    position: int = Field(description="该调用在此 rank 清单中的位置")
    group_call_index: int
    op: str
    waits_for: int


class DeadlockCycle(BaseModel):
    """跨组互等：完整的等待环。"""

    ranks_in_cycle: list[int]
    cycle: list[CycleStep]


class StuckRank(BaseModel):
    """一个被卡住的 rank 及其当前调用。"""

    rank: int
    position: int
    group_id: str
    group_call_index: int
    reason: Literal["param_mismatch", "deadlock_cycle", "waiting_for_member", "missing_member_call"]
    waits_for: list[int] = Field(description="正在等待的 rank（对方被卡在更早的调用上）")
    missing_calls: list[int] = Field(description="清单中根本没有本次调用的成员 rank")


class Issues(BaseModel):
    param_mismatch: list[ParamMismatchIssue]
    missing_member_calls: list[MissingMemberIssue]
    deadlock_cycles: list[DeadlockCycle]


class PrecheckResponse(BaseModel):
    ok: bool = Field(description="全部调用都能完成时为 true")
    summary: dict[str, int]
    completed_calls: list[CompletedCall]
    issues: Issues
    stuck_ranks: list[StuckRank]
