# 实际执行链与源码定位

根README的Mermaid省略投诉/话术和实验分支，以便快速阅读。以下入口对应实际代码，不把固定Workflow描述为全自主规划。

| 链路 | 源码入口 | 关键职责 |
| --- | --- | --- |
| 请求与身份 | [agent.py](../app/api/agent.py) `run_agent`、[auth.py](../app/core/auth.py) | Principal来自服务端，检查会话归属 |
| 轮次生命周期 | [runtime.py](../app/graph/runtime.py) `_bounded_run/_prepare_scope` | 进程内互斥或 Redis 租约锁、deadline、checkpoint、取消收尾 |
| 图组装 | [build.py](../app/graph/build.py) `_builder` | task_entry → resolve_reference → classify_intent → 分支 |
| 物流固定流程 | [logistics.py](../app/graph/logistics.py) `extract_logistics/investigate_logistics` | 诉求提取、核验订单、查询物流、程序规则与模板答复 |
| ReAct | [nodes.py](../app/graph/nodes.py) `main_agent/agent_tools` | 模型提出调用，结果回流ToolMessage，再生成或停止 |
| TaskContext | [task_context.py](../app/graph/task_context.py) `begin_turn/current_facts/guard_tool_call/record_tool_result` | claims与核验事实分离；用户/会话/任务/订单scope；默认TTL900秒；换单及失败撤销 |
| 工具注册 | [registry.py](../app/tools/registry.py) `get_all_specs/permission_for` | MCP发现后的本地允许表与结果契约要求；不信远端自报权限 |
| 执行与回流 | [engine.py](../app/tools/engine.py) `execute_tool_call` | 参数校验、可信身份注入、权限、deadline、只读有限重试、结果契约、ToolRun与审计 |
| MCP | [mcp_client.py](../app/tools/mcp_client.py)、[物流服务](../mcp_servers/logistics_server.py) | 本地Streamable HTTP服务，返回Mock物流；不是独立完整的身份边界 |
| RAG | [retrieval.py](../app/core/retrieval.py) `search_knowledge`、[milvus_client.py](../app/kb/milvus_client.py) | Dense与中文BM25召回 → SDK RRFRanker → 外部Rerank；query_faq工具也调用该链 |
| 政策核验 | [policy_evidence.py](../app/core/policy_evidence.py) `evaluate_citations` | 来源审批、版本、正文哈希、时间/地域/履约及有限条款条件；不足则UNKNOWN |
| Memory | [memory.py](../app/core/memory.py)、[summarizer.py](../app/core/summarizer.py) | 历史、滑窗、分层压缩和摘要；摘要不是订单授权或当前事实 |
| 输出证据 | [answer_guard.py](../app/graph/answer_guard.py) `guard_answer` | 当前scope、必要证据、明显未执行写入断言的有限规则检查 |
| 评测/Usage | [dev_batch.py](../app/evaluation/dev_batch.py)、[usage_meter.py](../app/evaluation/usage_meter.py)、[money_guard.py](../app/evaluation/money_guard.py) | 物理HTTP含重试、请求Usage、费用已知/未知与停止契约 |

## 必须解释的例外

- `nodes.fetch_order` 先校验订单归属，缺少有效订单时中断供本人选择。直读快照后复用 `contracts.validate_result` 校验 `query_order`，通过后才写入任务事实。工具事件和数据库审计独立记录，审计失败仅告警。
- 物流Workflow以自身授权、规则及模板完成输出，不经过通用answer_guard。
- TaskContext在Graph层约束业务依赖；工具引擎本身不是完整任务状态机。
- MySQL 保存消息与审计，SQLite 保存演示认证。检查点默认使用 SQLite，多实例可选共享 Redis。跨库没有统一事务，所有实例仍须独立校验身份和会话归属。
- 直接建单和退款入口保持关闭。只有显式开启 HITL 后，非复合任务的内置建单工具才可通过用户确认写入。

## M1–M6 源码与运行约束

### M1 并发与缓存

[locks.py](../app/core/locks.py) 使用 Redis 租约、持有者校验和续期任务。[rate_limit.py](../app/core/rate_limit.py) 通过单条 Lua 脚本维护滑动窗口，依次检查用户和全局配额。Redis 故障时按 `RATE_LIMIT_FAIL_OPEN` 决定是否放行。此容灾策略不适用于建单授权。

[cache.py](../app/core/cache.py) 按模型与文本缓存向量，按集合版本、策略、过滤条件和检索文本缓存叶子结果。Singleflight 在进程内合并相同回源请求。[dualwrite.py](../app/kb/dualwrite.py) 在 Milvus 刷盘成功后递增版本，旧键自然过期。写入和检索进程须使用同一 Redis 和前缀并开启缓存。版本更新失败时旧结果可能持续到 TTL 到期。

### M2 延迟与诊断

[retrieval.py](../app/core/retrieval.py) 对缺失子句批量编码，再有界并发检索，保留 Milvus 专用单线程。策略扩展查询在 [nodes.py](../app/graph/nodes.py) 的 `retrieve_policy` 并发执行，各自按输入顺序合并，同一块取最高重排分。两个并发限制都按单次调用生效。快速路由仅在没有历史锚点的首轮省略消解，在确定性物流覆盖时省略意图模型。

[execution.py](../app/core/execution.py) 记录各阶段单调时钟耗时，嵌套和并行区间不能直接相加。[runtime.py](../app/graph/runtime.py) 的 SSE 进度只传固定标签，回答仍走证据检查。[模拟压测](../scripts/bench_latency.py) 统计路由及检索，在线流式 TTFT 从请求发出算至首个回答片段，进度标签不计入。

### M3 工单确认

1. [nodes.py](../app/graph/nodes.py) 先验证内置工具参数。[hitl.py](../app/core/hitl.py) 将用户、会话、工具和参数绑定到操作摘要，再按任务、工具调用 ID 和摘要生成幂等键。确认卡只回传会话 ID、布尔选择和一次性令牌。
2. [runtime.py](../app/graph/runtime.py) 在会话锁内检查 SQL 归属、检查点身份与挂起中断。确认必须匹配当前预览。Redis 用 Lua 校验后原子删除，内存存储仅适合单进程。取消尽力撤销，授权存储不可用时拒绝确认。检查点含预览与短期令牌，应限制访问。
3. 恢复会从节点开头执行。服务端重新核对参数指纹和幂等键，使用 ContextVar 向 [tickets.py](../app/tools/builtin/tickets.py) 注入写授权。[repository.py](../app/db/repository.py) 在同一事务中创建工单并更新会话，唯一键冲突回滚重查。只有本轮核验的工单号支持成功声明。
4. 令牌消费和数据库提交不在同一个事务中。中断或超时后应先按幂等键核实落库状态，禁止自动换键重试。过期后需重新预览。新任务产生的新键不能防止用户再次发起独立申请。

### M4 消融与运行指标

[管理接口](../app/api/observability.py) 的 `runtime-metrics` 返回当前进程计数和配置白名单，不提供连接串或密钥。[消融引擎](../app/evaluation/rag_ablation.py) 验证清单摘要、分桶、相关性等级及引用。68 道可答题计算宏平均 Recall、MRR 与分级 NDCG。全体 80 题按返回结果最高分与策略阈值计算可答和拒答 P/R/F1。离线 RRF 同时报告默认与校准阈值，在线模式保留原阈值。

离线 BM25 使用字符二元组，向量使用同义概念及字符特征。RRF 融合两路排序，本地重排综合问句、关键词、正文和词法得分。拆句版对各子句召回，重排时参考整句消解省略，再用 [rag_merge.py](../app/core/rag_merge.py) 轮转去重。词表与规则在此开发集上迭代，不能据此推断未见样本表现。

在线模式调用真实 [search_knowledge](../app/core/retrieval.py)，使用线上模型和拆句逻辑。先用项目 Milvus schema 在隔离环境导入 `data/rag_ablation/corpus.json`，保留整数主键 101–140、原问题、答案、分类和小节，按分类、问题、答案拼接 text 并生成 dense 向量。设置 `CACHE_ENABLED=false`、`SUBQUERY_SPLIT=true`，再运行 `python scripts/run_rag_ablation.py --mode online --collection <专用集合名>`。脚本检查集合是否存在及主键、问答是否匹配，不主动导入数据；在线模型调用可能收费。

### M5 共享状态、容错与安全

**状态与恢复**　[AsyncRedisSaver](../app/graph/checkpointer.py) 在 `CHECKPOINTER_BACKEND=redis` 时通过公共异步客户端接入。缺少 `REDIS_URL` 会阻止启动。各 Worker 共享同一 Redis 和 `CHECKPOINTER_KEY_PREFIX`，默认前缀为 `ecomcare:ckpt:`。每个 thread 使用独立 Hash，字段按 namespace 和检查点 ID 隔离。使用 LangGraph typed serde 和 Base64 保存快照、元数据、父指针及待处理写入。Lua 按有序 UUID 更新最新指针，原子合并同一任务的写入。每次写入刷新整个会话的 TTL，默认 604800 秒。活跃会话会保留历史版本，需监测大键与内存。过期后无法续跑旧中断，`adelete_thread` 删除该线程全部版本。切换后端没有自动迁移。Redis 应限制访问，按恢复要求配置持久化和副本，并为短期令牌单独设置过期时间。

**入口**　[guardrails.py](../app/core/guardrails.py) 在普通和 SSE 对话写入消息前统一处理文本。`INPUT_GUARDRAIL_ENABLED=true` 时，归一化后匹配指令劫持、伪造角色、越权退款或跨账号查询。高风险只保留固定占位符和规则名，`task_entry → log` 结束并跳过后台摘要，终止原因是 `input_guardrail_blocked`。中风险继续走原权限和证据检查。规则可能漏检或误判，业务授权始终以服务端身份和工具策略为准。

`PII_REDACTION_ENABLED=true` 时，手机号、身份证号和银行卡号在入库前替换。对话模型的请求体、向量和重排输入还会检查历史内容。脱敏器返回局部映射，只有核验原用户后才可调用 `restore`。当前入口直接丢弃映射，不自动回显，不回写历史数据。

**模型与检索**　[model_router.py](../app/core/model_router.py) 的常规意图路径默认 `INTENT_MODE=accuracy`。设置 `cost` 与 `INTENT_SMALL_MODEL` 后，仅当小模型返回合法结构和显式置信度且达到 `INTENT_CONF_THRESHOLD`（默认 0.6）时采用结果。其余情况升级到 `INTENT_MODEL` 或主聊天模型，记录实际配置模型名和层级。确定性快速路由和复合联合分诊各自保持独立。配置 `FALLBACK_CHAT_MODEL` 后，主助手遇上游异常或熔断会以相同工具权限切换，记录计数和耗时。独立地址需要显式提供 `FALLBACK_CHAT_API_KEY`。

[resilience.py](../app/core/resilience.py) 由 `CIRCUIT_BREAKER_ENABLED` 控制。每个 Worker 按服务分别计数。默认连续失败 5 次开路，30 秒后放行 2 次探测。全部成功恢复，任一失败重新开路，取消释放名额，上一轮迟到的结果不会覆盖新状态。启用熔断且 `RERANK_FALLBACK_TO_HYBRID=true` 时，重排故障保留原始 RRF 顺序并标注 `rerank_degraded`。回退分按两路 RRF 理论上限 `2/61` 归一化，仅代表排序强度，不能解释为相关概率。降级结果跳过正常缓存。

**观测与评测**　`GET /metrics` 公开进程级 Prometheus 文本，部署时应通过入口网络策略限制访问并分别抓取 Worker。缓存、限流、路由和护栏计数仅使用固定标签。熔断状态 0、1、2 分别表示关闭、半开和打开。管理员可通过 `GET /api/observability/runtime-metrics` 查看同进程摘要。

[judge_calibration.py](../app/evaluation/judge_calibration.py) 提供抗冗长偏置的 `RUBRIC`。用 `await pairwise_debiased_judge(question, a, b, judge_fn)` 注入同步或异步裁判，每对调用两次，返回标签须为 A、B 或 tie。交换位置后映射到原答案，始终选择同一位置记为 `tie_position_bias`，出现平局保守判平。将原始顺序的人类标签与最终标签传给 `calibration_report` 可得到一致率、Cohen’s κ、位置偏置率和混淆矩阵（行是人工，列是裁判）。完全一致的单类样本按约定记 κ=1。

**开发集校准口径，非留出集泛化**　[离线消融](../scripts/run_rag_ablation.py) 枚举不同最高分和全拒答边界，无命中始终拒答，最大化可答与拒答的宏平均 F1。80 题上 RRF 阈值从 0.03 调到约 0.0327868852，拒答 F1 从 0.118 升至 0.256，可答 F1 从 0.895 降到 0.760，宏平均从 0.50638 升至 0.50837。排序不变，生产参数不变。加 `--fixed-rrf` 可复现原结果。

### M6 事件投递、语义缓存与工具调度

[全景图、取舍与基准](interview-architecture.md) 说明四个独立开关、死信重放、公共知识缓存边界和只读工具调度。所有开关默认关闭。

### 复现与验收

按 [README](../README.md) 初始化环境。Push 与 PR 按 [offline.yml](../.github/workflows/offline.yml) 先执行兼容门禁，再执行十二文件套件。离线复现命令如下。

```bash
uv run --locked --group dev --no-group ml python -B scripts/check_agent_core.py --tests-only --compatible-course
uv run --locked --group dev --no-group ml python -m pytest tests/core/test_conversation_lock.py tests/core/test_rate_limit.py tests/core/test_cache.py tests/core/test_latency_opt.py tests/core/test_hitl_idempotency.py tests/core/test_rag_ablation.py tests/core/test_checkpointer_redis.py tests/core/test_resilience_router.py tests/core/test_guardrails_judge.py tests/core/test_event_bus.py tests/core/test_semantic_cache_tool_router.py tests/core/test_parallel_tools.py -v
uv run --locked --group dev --no-group ml python scripts/run_rag_ablation.py --mode offline
```

本机已完成建表与 [HITL 迁移](../sql/ch11-hitl-idempotency.sql) 后，将 Redis 和 MySQL 地址设为回环地址，运行 [verify_live_stack.py](../scripts/verify_live_stack.py)。脚本检查续租与防误删、滑动窗口、缓存换代、跨实例中断恢复、令牌防重放、Streams 消费与死信重放和工单唯一写入。每次使用独立 Redis 前缀和随机用户，结束时按范围清理，失败返回非零。异常中断时可按 `ecomcare:verify:` 前缀及合成用户核对残留。输出默认打印到终端，可指定 `--output-json` 和 `--output-markdown`。仅显式附加 `--include-online-llm` 时发起可能收费的聊天请求。

```bash
docker compose up -d --wait mysql redis
uv run --locked --group dev --no-group ml python scripts/verify_live_stack.py
```
