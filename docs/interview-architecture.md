# EcomCare Agent 架构全景

一次请求经过身份校验、会话互斥和任务预算。LangGraph 按意图选择确定性流程或有界 ReAct。订单归属、工具授权和写入确认由服务端执行。下图包含可选路径，实际开关见 [.env.example](../.env.example)。

```mermaid
flowchart TD
    UI["Web / API 客户端"] --> API["FastAPI 认证、配额、会话归属"]
    API --> IN["输入检查、PII 脱敏"]
    IN --> RT["Runtime 租约锁、deadline、ExecutionScope"]
    RT <--> CP["LangGraph Checkpointer · SQLite / Redis"]
    RT --> ENTRY["task_entry"]
    ENTRY -->|高危或取消| LOG["安全答复与消息审计"]
    ENTRY -->|继续| ROUTE["指代消解、快速路径、分级意图分类"]
    ROUTE --> FLOW["物流与售后 Workflow"]
    ROUTE --> RAG["公共 FAQ / 政策检索"]
    ROUTE --> AG["ReAct 主备模型与工具路由"]
    CTX["TaskContext 证据、范围、预算"] <--> AG
    MEM["历史窗口与滚动摘要"] --> AG
    RAG --> L1["L1 精确缓存"]
    L1 -->|未命中| EMB["批量 Embedding"]
    EMB --> L2["L2 语义缓存"]
    L2 -->|未命中| L3["Milvus Dense + BM25 → RRF → Rerank"]
    L1 -->|命中| EV["证据门控"]
    L2 -->|命中| EV
    L3 --> EV
    EV -->|充分| AG
    EV -->|低置信| LOG
    AG -->|多个只读调用| PRE["顺序预检与预算预扣"]
    PRE --> EXEC["有界并发、按原序写回"]
    EXEC --> TOOL["Tool Engine 本地契约与身份注入"]
    FLOW --> TOOL
    TOOL --> MCP["内置业务工具 / MCP 物流与售后"]
    TOOL --> AG
    AG -->|建单| HITL["interrupt → 一次性令牌 → resume"]
    HITL --> SQL["MySQL 消息、工单唯一键、审计与知识反馈"]
    AG --> GUARD["答复证据检查"]
    FLOW -->|专用规则| LOG
    GUARD --> LOG
    LOG --> SQL
    LOG --> OUT["HTTP / SSE"]
    TOOL -. 审计 .-> BUS["Redis Streams / 内存队列"]
    HITL -. 建单通知 .-> BUS
    EV -. 低置信引用 .-> BUS
    BUS --> WORK["消费者组、PEL 认领、幂等与 ACK"]
    WORK --> SQL
    WORK -->|重试耗尽| DLQ["DLQ 管理员查看与重放"]
    DLQ --> BUS
    RT -. 调用与耗时 .-> OBS["Prometheus / 管理员指标 / 离线评测"]
    WORK -. 投递指标 .-> OBS
```

## 模块索引

| 阶段 | 解决的问题 | 代码入口 |
|---|---|---|
| M1 | 同会话并发、用户与全局配额、精确缓存和版本失效 | [租约](../app/core/locks.py) · [滑窗](../app/core/rate_limit.py) · [缓存](../app/core/cache.py) |
| M2 | 拆句、批量编码、有界检索、确定性快速路径与阶段耗时 | [检索](../app/core/retrieval.py) · [执行范围](../app/core/execution.py) |
| M3 | 写操作预览、确认绑定、重复写入防护 | [HITL](../app/core/hitl.py) · [事务](../app/db/repository.py) |
| M4 | 独立合成语料、五策略消融与运行指标 | [评测](../app/evaluation/rag_ablation.py) · [观测](../app/api/observability.py) |
| M5 | 跨 Worker 恢复、熔断与主备、注入防护、Judge 校准 | [快照](../app/graph/checkpointer.py) · [熔断](../app/core/resilience.py) · [模型](../app/core/model_router.py) · [护栏](../app/core/guardrails.py) · [评委](../app/evaluation/judge_calibration.py) |
| M6 | 异步投递、公共知识语义复用、候选工具裁剪、只读调度与参数修复 | [事件](../app/core/event_bus.py) · [L2](../app/core/semantic_cache.py) · [路由](../app/tools/tool_router.py) · [图节点](../app/graph/nodes.py) · [引擎](../app/tools/engine.py) |

## 九项架构取舍

1. **同会话顺序与吞吐量。** Redis 租约锁只串行化同一会话。Watchdog 续期，Lua 比较持有者后释放。进程暂停超过租约仍可能失锁，关键写入另有数据库唯一键保护。
2. **恢复能力与保存成本。** 单机默认 SQLite。多 Worker 应共用 Redis 锁、检查点和令牌存储。写入刷新整个线程的 TTL，默认七天。长会话需监控大键，过期或切换后端会影响未完成的中断。
3. **延迟与证据质量。** 明确的首轮请求可走快速路径。复杂任务在限定预算内查询，证据不足时拒答并记录。Milvus 同步调用仍使用单线程执行器，子句并发主要重叠网络等待。
4. **成本与可用性。** 小模型必须显式给出足够置信度才直出。主备助手共享同一工具授权。熔断按进程计数，降级的 RRF 分数只表达排序强度，降级结果不写入正常检索缓存。
5. **命中率与误复用。** L2 仅接收公共知识结果，按版本、集合、策略、条数和类目分区。复用已有向量，进程内线性比较余弦相似度，默认阈值 0.93、512 条、TTL 1800 秒。近义并不保证适用条件相同，涉及个人、订单或私有语料的调用应明确设置 `use_cache=False`。旧版本条目由 TTL 和 LRU 淘汰。
6. **上下文预算与工具召回。** 先应用权限和任务约束，再按中英文 BM25 与可选向量排序。默认保留五个候选，优先订单查询和符合条件的建单工具。复合清单保持固定。模型仍可能选错，执行引擎独立检查本地契约。修复提示只引用可信字段名或枚举值。
7. **并发与确定性。** 主协程按原序检查作用域、重复签名与预算，再以信号量执行独立只读调用。证据依赖只使用预检时已核验的事实。按原序合并结果，遇禁止访问终止任务。含写入的轮次串行处理，取消时收拢子任务。
8. **写入一致性与事件可靠性。** 用户确认令牌只消费一次，工单按幂等键写入。事件处理用临时租约防止同时执行，成功后用 Lua 写入 24 小时完成标记并 ACK。MySQL 提交与 Redis 操作分属两个事务，崩溃窗口仍可能漏发通知或重复写审计。事件不能替代工单表作为事实来源。
9. **诊断与隐私。** 指标标签保持固定。异步审计只传元数据与调用 ID 摘要，低置信事件用会话和消息 ID 回查用户消息，省去原始召回快照。死信只记录安全元数据和失败类型。错误信息精度有所下降，排查时需结合受控数据库记录。

## M6 开关与运维

四个开关默认均为 `false`。语义缓存还需 `CACHE_ENABLED=true`。工具裁剪和只读并发分别由 `TOOL_ROUTER_ENABLED` 与 `PARALLEL_TOOL_CALLS_ENABLED` 控制，默认并发上限为 4。

启用 `ASYNC_EVENT_BUS_ENABLED` 后，每个应用进程启动一个消费者。未配置 Redis 时队列只在本进程存活。多进程使用同一 Redis 6.2+ 与消费者组，按部署隔离键前缀。跨键 Lua 在集群模式下要求相关键同槽。默认空闲 30 秒后认领 PEL，最多尝试 3 次（含首次），重试间隔从 100 ms 起倍增，上限 5 秒。流按约 10000 条裁剪，需监控积压，避免未确认记录被裁剪。发布失败时审计与低置信收集回退同步，建单通知失败仅记录告警。

管理员可用 `GET /api/observability/dlq?limit=50` 检查最近死信，修复故障后用 `POST /api/observability/dlq/{entry_id}/replay` 单条重放。重放保留事件 ID 并重置尝试次数。监控 `GET /metrics` 和 `GET /api/observability/runtime-metrics` 时按 Worker 聚合。

## 本地测量

以下为一次 Windows 本地模拟，30 个请求、并发 10。模拟 LLM、Embedding、Milvus 和 Rerank 分别等待 600、150、30、250 ms。第一张表比较串行基线与缓存、批量编码和快速路由的组合。第二张表独立运行三个专项，未把收益叠加到第一张表。

| 指标 | Baseline | Optimized | 变化 |
|---|---:|---:|---:|
| P50 (ms) | 2535.91 | 608.68 | -76.0% |
| P95 (ms) | 2802.41 | 1271.92 | -54.6% |
| P99 (ms) | 2833.1 | 1272.23 | -55.1% |
| QPS | 3.81 | 12.63 | +231.5% |
| Embedding 调用 | 72 | 2 | -97.2% |
| Milvus 调用 | 72 | 8 | -88.9% |
| Rerank 调用 | 72 | 8 | -88.9% |
| LLM 调用 | 60 | 24 | -60.0% |
| Embedding 命中率 | 0.0% | 6.2% | +6.2 pp |
| RAG 命中率 | 0.0% | 55.6% | +55.6 pp |
| Singleflight 合并 | 0 | 32 | — |

| 模拟专项 | 基线 | 启用后 |
|---|---:|---:|
| 同义改写命中率（10 对合成向量） | 0.0% | 100.0% |
| Milvus 调用（含预热） | 20 | 10 |
| 平均 Schema Token 估算（50 → 5） | 5870.0 | 587.4 |
| Schema Token 节省率 | — | 90.0% |
| Recall@5（10 题） | — | 100.0% |
| 3 个只读工具 × 80 ms，5 轮 P50 (ms) | 281.04 | 92.98 |

语义基准为十对人工构造的近邻向量，检验缓存路径。工具基准使用十个主题各五种操作和十条合成查询，只用词项排序，按项目字符换算估算 Token。并发基准经过真实图节点和工具引擎，模拟只读工具并替换审计 I/O。以上数据不能推算生产命中率、实际账单或线上吞吐。

### 80 题离线检索消融

40 条合成文档、68 道可答题和 12 道拒答题。排序分数只统计可答题。RRF 使用开发集校准口径，非留出集泛化。宏平均 F1 从 0.50638 升到 0.50837，拒答改善伴随可答召回损失，线上阈值未变。

| 策略 | R@3 | R@5 | MRR@5 | NDCG@5 | 可答 F1 | 拒答 F1 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7941 | 0.8603 | 0.7946 | 0.7957 | 0.823 | 0.389 |
| 向量 | 0.9706 | 0.9926 | 0.9694 | 0.9679 | 0.978 | 0.880 |
| RRF 默认 | 0.9191 | 0.9853 | 0.8951 | 0.9096 | 0.895 | 0.118 |
| RRF 校准 | 0.9191 | 0.9853 | 0.8951 | 0.9096 | 0.760 | 0.256 |
| 混合重排 | 0.9853 | 0.9853 | 0.9828 | 0.9714 | 0.963 | 0.800 |
| 混合重排加拆句 | 0.9779 | 0.9926 | 0.9711 | 0.9755 | 0.963 | 0.800 |

[离线门禁与复现命令](../README.md#配置与复现) 覆盖十二文件专项套件及兼容回归。本次分别通过 145 项和 446 项，各跳过 1 项，另有 25 个子测试通过。额外运行旧版 `tests/tools/test_engine.py`，M5 基线与 M6 都为 8 通过、15 失败，涉及旧工具契约、格式化回退与身份注入等断言。未运行需要本机 Redis 和 MySQL 的[真机验收](../scripts/verify_live_stack.py)。

```bash
uv run --locked --group dev --no-group ml python scripts/bench_latency.py --mode simulated --requests 30 --concurrency 10
uv run --locked --group dev --no-group ml python scripts/run_rag_ablation.py --mode offline
```
