# 多卡训练集合通信预检

开跑前查出哪些阻塞集合调用会卡住。提交**各进程组成员**和**各 rank 按执行顺序排列的
阻塞调用清单**，服务模拟配对执行并回报告：哪些调用能完成、哪些会卡住、为什么卡住。

覆盖范围：**仅 SUM 语义的 `all_reduce` 与 `broadcast`**。

## 判定规则

- **同组按调用次序配对**：各成员对某组的第 k 次调用配成同一个会合（rendezvous）。
- **完成条件**：组成员全部到齐，且 `op` / `dtype` / `numel` 一致；`broadcast` 的
  `src` 也须一致。
- **阻塞语义**：每个 rank 完成当前调用才能推进到下一个。同一轮开始时已到齐且参数一致的
  会合在该轮一起完成，各 rank 的下一次调用从下一轮起参与。
- **组间互不影响**：某组卡住时，其余只要还能会合的组就继续推进（直到没有进展）。
- **推进开销**：按 `(组, 组内第 k 次)` 建立会合索引并按依赖关系推进，复杂度随组成员总数和
  各 rank 调用总数近线性增长；少数 rank 连做几千次子组归约时，其余 rank 不会被逐轮空扫。
- **卡住分类**（互斥的三类问题 + 每个 stuck rank 的原因）：
  - `param_mismatch`：全员到齐但参数不符，回包给出不一致字段及每个 rank 的取值；
  - `missing_member_calls`：成员漏调——某成员提交的清单里根本没有这次调用；
  - `deadlock_cycles`：跨组互等——等待图上存在环，回包给出完整等待环
    （每个 rank 卡在哪个组、哪个位置、等谁）。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 服务起在 http://localhost:8000 ，交互文档在 http://localhost:8000/docs
```

`/docs` 里 `POST /precheck` 的请求体自带 6 个可选样例（正常交错 / 参数不符 /
成员漏调 / 跨组互等 / 长子组清单接通全局归约 / 长子组清单后全局归约参数不符），
选中即可直接 Try it out。

## 可直接试的样例

服务启动后：

```bash
./examples/run_samples.sh            # 依次提交 examples/ 下全部样例
# 或单独提交：
curl -sX POST localhost:8000/precheck -H 'Content-Type: application/json' \
  --data @examples/04_cross_group_deadlock.json | python3 -m json.tool
```

## API

### `POST /precheck`

请求体：

```json
{
  "groups": [{"group_id": "G1", "ranks": [0, 1]}],
  "ranks": [
    {"rank": 0, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]},
    {"rank": 1, "calls": [
      {"group_id": "G1", "op": "all_reduce", "dtype": "float32", "numel": 1024}
    ]}
  ]
}
```

- `calls` 按该 rank 的执行顺序排列；`broadcast` 必填 `src`（须为组成员），
  `all_reduce` 不得填 `src`。
- 组成员可以不出现在 `ranks` 里，按空清单处理（其第一次组调用即构成漏调）。
- 引用未定义的组、非成员发起组调用、`src` 不在组内、组 ID 重复等返回 400。

响应要点：

| 字段 | 含义 |
| --- | --- |
| `ok` | 全部调用都能完成时为 `true` |
| `completed_calls[]` | 已完成的会合：组、组内第几次、参数、各成员及其调用位置、第几轮完成 |
| `issues.param_mismatch[]` | 参数不符：组、位置、不一致字段及每个 rank 的取值 |
| `issues.missing_member_calls[]` | 成员漏调：已到齐的 rank 及位置、漏调的 rank 及其对该组实际提交的次数 |
| `issues.deadlock_cycles[]` | 跨组互等：环上的 rank 及完整等待环（组、位置、等谁） |
| `stuck_ranks[]` | 每个被卡 rank 的当前调用与原因（`param_mismatch` / `deadlock_cycle` / `waiting_for_member` / `missing_member_call`） |

`positions` 等对象的 key 是 rank 的字符串形式（JSON 限制）。

## 本地开发与测试

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # 本地起服务
pytest tests/ -q                     # 22 个用例
```

## 目录结构

```
app/
  main.py      # FastAPI 入口与业务校验
  checker.py   # 按会合索引推进 + 卡住分类 + 迭代版等待环检测
  models.py    # 请求/响应模型与 /docs 样例
examples/      # 6 个可直接提交的样例 + run_samples.sh
tests/         # pytest 用例
Dockerfile / docker-compose.yml
```

## 已知限制（待补）

- 只覆盖 `all_reduce`(SUM) / `broadcast`；未建模 `all_gather` / `reduce_scatter` /
  `send`/`recv` 等原语。
- 假设每个 rank 的调用严格串行（单流）；未建模多 stream 并发或非阻塞调用。
- 参数一致性按 `dtype`/`numel`/`src` 精确匹配，不校验真实张量与设备。
- 每个等待强连通分量只输出一条代表环，不枚举所有基本环。
- 无鉴权/限流，仅供内网开跑前预检使用。
