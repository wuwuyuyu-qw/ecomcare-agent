# EcomCare Agent｜电商智能客服 Agent

**基于 LangGraph 的电商客服智能体与可靠性增强。** 面向订单物流调查、知识问答和售后条件说明，重点处理多轮换单后的事实复用、工具执行约束及用量可观察性。

## 项目解决的问题

- **订单物流调查：**核验订单归属，再读取物流证据，区分正常、停滞及签收争议；缺少订单号先澄清，当前只给调查结果或人工处理建议。
- **多轮事实管理：**用户陈述、历史摘要和工具核验事实分离；事实绑定用户、会话、任务、订单及 TTL，换单或复核失败时旧依赖失效。
- **受约束工具调用：**模型可以提出工具请求，服务端负责身份、允许表、参数与返回契约、只读重试及整轮 deadline。
- **可追溯评测：**Graph/Tool Trace 与供应商 HTTP Usage 分层统计；业务评分、保护审计、未知费用分别报告。

订单、商品与物流均为 **Mock 数据**；退款写入关闭，工单写入默认关闭。项目可本地运行，不代表已经生产上线或完成通用防注入验证。

## 架构

```mermaid
flowchart TD
    U[用户请求] --> API[FastAPI：认证 / 会话归属]
    API --> IN[滑动窗口限流 / 注入检查 / PII 脱敏]
    IN --> RT[Runtime：单会话互斥 / 整轮 deadline]
    RT -. 高风险 .-> DENY[安全答复与规则审计]
    RT --> G[LangGraph：任务入口 / 指代消解 / 意图路由]
    TC[TaskContext：claims / verified facts / scope / TTL] -. 当前事实与依赖 .-> G
    MEM[Memory：消息历史 / 滑窗 / 摘要] -. 非授权依据 .-> G
    G --> WF[固定物流 Workflow]
    G --> RE[有界 ReAct：main_agent 与 agent_tools]
    G --> K[知识 / 售后核验分支]
    WF --> TE[Tool Engine：身份 / 契约 / 权限 / 重试]
    RE --> TE
    TE --> B[内置 Mock 订单 / 商品]
    TE --> MCP[MCP：物流 / 售后服务]
    TE --> FAQ[query_faq]
    FAQ --> RAG[Milvus Dense + BM25 → RRF → Rerank]
    K --> RAG
    K --> FO[fetch_order：归属校验、结果契约与审计]
    RAG --> EV[证据充分性 / 政策来源与适用条件]
    EV --> RE
    EV --> FB[证据不足：保守答复]
    B --> TC
    MCP --> TC
    WF --> WD[物流自身校验 / 规则判定 / 答复]
    RE --> AG[输出证据 Guard]
    WD --> OUT[答复 / 人工处理建议]
    AG --> OUT
    FB --> OUT
    RT -. 恢复状态 .-> CP[SQLite 或共享 Redis 检查点]
    RE -. 写入预览 .-> HITL[一次性确认 / MySQL 唯一幂等键]
    RE -. 模型调用 .-> CB[主备模型与熔断器]
    OUT --> AUD[MySQL 消息 / 工具审计]
    OBS[评测 Trace / HTTP Usage / 预算保护] -. 受控评测启用 .-> RT
```

物流走固定业务 Workflow；业务问答可进入 ReAct 工具循环；知识分支先检索再生成。所有路径并非共用一个 Guard，`fetch_order` 也不是经 Tool Engine 读取。[架构与源码导航](docs/architecture.md)。

**核心技术：**Python 3.12、FastAPI/Pydantic、LangGraph/LangChain、MCP、Milvus、MySQL/SQLAlchemy、Redis、SQLite、HTTPX、Docker。

## 三项二次开发重点

| 工程问题 | 实现 | 代码入口 |
| --- | --- | --- |
| 换单后旧物流事实污染判断 | 事实来源与 scope/TTL、依赖撤销、失败刷新失效 | [TaskContext](app/graph/task_context.py) |
| 模型调用工具缺少业务约束 | 服务端身份注入、MCP 本地允许表、输入输出契约、deadline / 取消 | [工具引擎](app/tools/engine.py)、[注册表](app/tools/registry.py)、[Runtime](app/graph/runtime.py) |
| 成本与成功率观察不可信 | 请求级 Usage、未知保留、跨流状态隔离、缺测停止及离线回放 | [Usage](app/evaluation/usage_meter.py)、[费用闸](app/evaluation/money_guard.py)、[流式封装](app/core/llm.py) |

政策版本、审批、正文哈希及适用条件检查属于额外约束，不等于任意政策资格或自然语言断言都已证明。[贡献与验证边界](docs/contributions.md)。

## 生产级工程升级（M1–M6）

[架构全景与面试复盘](docs/interview-architecture.md) 包含请求链路、九项架构取舍、离线回归与模拟基准。

- **M1** 配置 `REDIS_URL` 后启用分布式会话租约锁。滑动窗口限流和 Embedding/RAG 缓存分别通过 `RATE_LIMIT_ENABLED`、`CACHE_ENABLED` 开启。留空 Redis 地址时各进程独立计数和缓存。
- **M2** 多子句先查缓存，批量编码缺失文本，再按 `SUBQUERY_MAX_CONCURRENCY` 有界检索。快速路由和 SSE 进度事件默认关闭。请求摘要的 `stage_timings` 记录各阶段耗时。
- **M3** 工单写入默认关闭。已有 MySQL 库须先执行一次 [增量迁移](sql/ch11-hitl-idempotency.sql)，新库由 Compose 初始化。设置 `HITL_TICKET_WRITE_ENABLED=true` 后，用户核对预览并确认才可建单。令牌默认有效 300 秒，多进程须共享 Redis。退款和直接写入接口仍关闭。
- **M4** 管理员可从 `GET /api/observability/runtime-metrics` 查看当前进程的缓存、锁、限流和功能配置。[独立合成评测集](data/rag_ablation/manifest.json) 包含 40 条文档与 80 题，数值条款仅供实验，不得导入生产知识库。

- **M5** 多 Worker 可将会话锁、检查点和确认令牌放在共享 Redis。意图模型支持按置信度升级，主助手可切备用模型，Rerank 故障可退回混合召回。入口提供注入检查和敏感号码脱敏。评测增加位置对调、Cohen’s κ 和 RRF 阈值扫描。Prometheus 可抓取 `GET /metrics`，部署时请限制抓取来源。

- **M6** 四项能力默认关闭。将 `ASYNC_EVENT_BUS_ENABLED` 设为 `true` 后可使用 Redis Streams 与管理员死信队列。无 Redis 时使用进程内队列。公共知识库 L2 需要同时开启 `CACHE_ENABLED` 和 `SEMANTIC_CACHE_ENABLED`。`TOOL_ROUTER_ENABLED` 控制候选工具裁剪，`PARALLEL_TOOL_CALLS_ENABLED` 控制同轮只读并发，含写入的轮次保留原确认流程。

### 配置与复现

默认使用 SQLite 和单次主意图分类。熔断、输入检查和脱敏均默认关闭。启用多 Worker 时在各实例使用相同的 `REDIS_URL`、键前缀与 `CHECKPOINTER_BACKEND=redis`，切换前处理完旧后端的挂起会话。可选配置见 [.env.example](.env.example) 和[架构说明](docs/architecture.md#m5-共享状态容错与安全)。

在项目根目录用 Python 3.12、uv 和本地 `.env` 运行。离线命令无需有效服务密钥，干净环境可使用 [CI 的占位配置](.github/workflows/offline.yml)。

```bash
uv run --locked --group dev --no-group ml python -B scripts/check_agent_core.py --tests-only --compatible-course
uv run --locked --group dev --no-group ml python -m pytest tests/core/test_conversation_lock.py tests/core/test_rate_limit.py tests/core/test_cache.py tests/core/test_latency_opt.py tests/core/test_hitl_idempotency.py tests/core/test_rag_ablation.py tests/core/test_checkpointer_redis.py tests/core/test_resilience_router.py tests/core/test_guardrails_judge.py tests/core/test_event_bus.py tests/core/test_semantic_cache_tool_router.py tests/core/test_parallel_tools.py -v
uv run --locked --group dev --no-group ml python scripts/bench_latency.py --mode simulated --requests 30 --concurrency 10
uv run --locked --group dev --no-group ml python scripts/run_rag_ablation.py --mode offline
```

压测模拟上游延迟，覆盖路由和检索。消融的 `mode=offline_local_scorer` 使用本地字符与概念特征，结果只用于开发集对比。压测和消融都支持 `--output-json <路径>`。默认展示 RRF 固定阈值与开发集校准结果，加 `--fixed-rrf` 可复现原基线。真实 HTTP 压测需显式指定 `--mode online --token <登录令牌>`。在线检索评测需指定 `--mode online --collection <独立评测集合>`，详见[架构与评测口径](docs/architecture.md)。两种在线模式均可能产生费用。

**本机真机验收** 先完成下方环境初始化、MySQL 表迁移和 Redis 启动，在 `.env` 设置回环地址的 `DATABASE_URL` 与 `REDIS_URL`（默认端口示例为 `redis://127.0.0.1:16379/0`）。执行以下命令将写入并清理独立测试数据，输出 JSON 与 Markdown。默认不调用在线模型，显式增加 `--include-online-llm` 会产生一次可能收费的聊天请求。

```bash
docker compose up -d --wait mysql redis
uv run --locked --group dev --no-group ml python scripts/verify_live_stack.py
```

## Windows 快速开始

推荐 Windows + VSCode + WSL（Ubuntu）+ Docker Desktop，WSL 启用 Docker 集成。Python 3.12 和 uv 已安装时，在仓库根目录的 WSL 终端执行：

```bash
uv sync --locked --group dev --no-group ml
uv run --locked python scripts/init_local_env.py
export PYTHONPATH="$PWD"
```

脚本仅创建新的 `.env`，生成随机本地数据库/MinIO 凭据，不覆盖已有配置。私下填入 `CHAT_API_KEY`、`EMBED_API_KEY`、`RERANK_API_KEY`，确认模型和服务可用。模板不含真实密钥。

```bash
docker compose up -d
docker compose ps
uv run --locked python scripts/build_kb.py
```

等待容器健康。`build_kb.py` 只把仓库自写的合成知识切块写入本地 MySQL。下一步**会调用嵌入 API，可能收费，操作者确认后手动执行**：

```bash
uv run --locked python scripts/vectorize_kb.py
```

准备好知识索引后，在同一个终端启动：

```bash
uv run --locked python scripts/init_demo_auth.py
export MEWHELP_FIXTURE_PROFILE=task-v1
uv run --locked python scripts/run_local_agent.py --env-file "$PWD/.env"
```

打开 <http://127.0.0.1:8000>，使用初始化时生成的合成账号密码登录；主动发送问题会调用真实模型。Ctrl+C 只关闭本次 API/MCP，保留数据容器。当前保持 **1 worker**。

PowerShell 原生环境的等价命令、端口和排障见 [运行文档](docs/running.md)。本轮验证了实际 API/MCP 启动及本机已有依赖，未把它描述成全新 Docker 数据卷或 Windows 原生服务验收。

## 演示与测试

演示输入：正常物流、异常调查、多轮换单、无权请求与工具异常处理，见 [演示说明](docs/demo.md)。[静态证据页](demo/index.html)是历史/离线摘要，不是真实聊天界面，也不调用模型。

零外部请求回归：

```bash
uv run --locked --group dev --no-group ml python -B scripts/check_agent_core.py --tests-only --compatible-course
```

这是指定的离线套件，禁止网络、业务数据库、`.env` 和旧留出标签读取。不要直接把课程完整 `pytest` 指向日常数据库；部分历史测试会重建测试库，部分旧写入契约与当前只读模式不同。

| 实验 / 验证 | 结果与解释 |
| --- | --- |
| 历史真实模型 + Mock 业务 | 12 个冻结合成任务 / 13 轮业务 PASS 12；**当时预算保护审计失败**，不能称完整合规 Baseline 或生产准确率 |
| 缺 Usage 后停止的离线回放 | 61 条观察；第 14 条缺测后 47 次后续发送被阻止；不是原始响应字节重放 |
| 本次公开版离线回归 | 446 passed、1 skipped、25 subtests passed；包含 4 项无旧 Git 历史的来源快照回归 |

最新 Usage 修复未做新的在线端到端验收。公开版采用新写的合成知识材料，不把历史知识条件下的结果移植为公开版成绩。[评测口径](docs/evaluation.md) · [本轮发布验证](docs/release-validation.md)。

## 目录

```text
app/                 FastAPI、Graph、Memory、Tool、RAG、Evaluation
mcp_servers/         实际物流/售后 MCP 服务
scripts/             启动、建库、离线回归与显式在线评测入口
tests/               原工程测试与新增安全/Usage回归
data/                自写合成知识、业务Fixture与实验定义
sql/                 课程数据库结构与自写演示种子
docs/                部署、架构、贡献、演示、评测边界
provenance/          不携带旧Git历史的课程Prompt来源快照
```

## 当前限制与来源

真实工单/退款、生产容量、多实例恢复、正式政策资格和未见样本泛化未验收。多进程会话互斥需要配置共享 Redis；评测金额闸不等于手动聊天入口金额封顶。免费 Rerank 若不提供 Usage，严格评测应停止，不能把未知 Token 填成 0。

原代码保留课程作者来源注释；第三方框架按各自许可证使用。本仓库没有替课程源码擅自添加 MIT / Apache 再许可。[版权及公开说明](COPYRIGHT.md) · [第三方组件](THIRD-PARTY-NOTICES.md)。
