"""Compare routing + retrieval offline, or measure an explicitly authorized HTTP endpoint."""
import argparse
import asyncio
import gc
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Four knowledge requests per logistics lookup, with shared and distinct clauses.
_HOT = "运费怎么计算，多久可以到货，会员有何优惠"
_RELATED = "运费怎么计算，多久可以到货，偏远地区包邮吗"
_LOOKUP = "帮我查询订单1001的物流状态"
_WORKLOAD = (_HOT, _HOT, _RELATED, _HOT, _LOOKUP)


def _percentile(values, p):
    return round(sorted(values)[math.ceil(len(values) * p / 100) - 1], 2) if values else None


async def _measure(requests, concurrency, operation):
    """Closed-loop workers. Latency starts at dispatch, throughput uses total wall time."""
    if requests < 1 or concurrency < 1:
        raise ValueError("requests and concurrency must be positive")
    indices = iter(range(requests))
    latencies, first_tokens = [], []
    errors = 0

    async def worker():
        nonlocal errors
        for i in indices:
            start = time.perf_counter()
            ok, ttft = await operation(i, _WORKLOAD[i % len(_WORKLOAD)], start)
            if not ok:
                errors += 1
                continue
            latencies.append((time.perf_counter() - start) * 1000)
            if ttft is not None:
                first_tokens.append(ttft)

    start = time.perf_counter()
    async with asyncio.TaskGroup() as group:
        for _ in range(min(requests, concurrency)):
            group.create_task(worker())
    elapsed = time.perf_counter() - start
    return {**{f"p{p}_ms": _percentile(latencies, p) for p in (50, 95, 99)},
            "qps": round(len(latencies) / elapsed, 2), "errors": errors,
            "error_rate": errors / requests, "ttft_samples": len(first_tokens),
            "ttft_p50_ms": _percentile(first_tokens, 50), "ttft_p95_ms": _percentile(first_tokens, 95)}


async def _simulate(optimized, requests, concurrency, delays):
    from langchain_core.messages import HumanMessage
    from app.config import settings
    from app.core import cache, embeddings, retrieval
    from app.core.execution import execution_scope
    from app.core.vector_contract import DENSE_DIMENSION
    from app.graph import nodes

    counts = dict(llm_calls=0, embedding_calls=0, milvus_calls=0, rerank_calls=0)
    milvus_slot = asyncio.Lock()

    async def delay(name):
        counts[name + "_calls"] += 1
        await asyncio.sleep(delays[name] / 1000)

    async def resolve(query, history):
        await delay("llm")
        return query

    async def classify(query, history):
        await delay("llm")
        return {"intent": "物流" if query == _LOOKUP else "商品咨询", "confidence": 0.95}

    async def create(*, input, **kwargs):
        await delay("embedding")
        return SimpleNamespace(usage=None, data=[
            SimpleNamespace(index=i, embedding=[float(len(text))] * DENSE_DIMENSION)
            for i, text in enumerate(input)])

    async def acall(fn):
        # Model the existing single-thread Milvus executor, including queueing.
        async with milvus_slot:
            await delay("milvus")
            return fn()

    def search(client, vector, text, *args):
        return [{"id": text, "section_path": text, "question": text, "answer": "示例"}]

    async def rerank(query, docs, top_n):
        await delay("rerank")
        return [(0, 0.9)]

    async def run(i, text, start):
        with execution_scope(120):
            state = {"messages": [HumanMessage(content=text)]}
            state.update(await nodes.resolve_reference(state))
            route = (await nodes.classify_intent(state))["route"]
            if text == _LOOKUP:
                if route != "logistics":
                    raise RuntimeError("unexpected logistics route")
                return True, None
            if route != "knowledge":
                raise RuntimeError("unexpected knowledge route")
            # Vary the result limit on later rounds to exercise warm embedding keys.
            top_k = 3 + (i // 10) % 2
            clauses = retrieval.split_clauses(text)
            if optimized:
                hits = await retrieval.search_knowledge(text, top_k=top_k)
            else:
                per = [await retrieval.search_knowledge(c, top_k=top_k, split=False)
                       for c in clauses]
                hits = retrieval._merge_round_robin(per)[:top_k]
            if [h["id"] for h in hits] != clauses:
                raise RuntimeError("retrieval order changed")
            return True, None

    # This harness runs in isolation. Restore all application globals even on failure.
    with ExitStack() as stack:
        def replace(obj, name, value):
            stack.enter_context(patch.object(obj, name, value))

        for name, value in dict(cache_enabled=optimized, fast_path_routing_enabled=optimized,
                                subquery_split=True, subquery_max_concurrency=4,
                                compound_agent_enabled=False, skip_coref_without_history=False,
                                semantic_cache_enabled=False, circuit_breaker_enabled=False,
                                langfuse_public_key="", redis_url="").items():
            replace(settings, name, value)
        replace(cache, "_backend", cache.InMemoryTTLCache())
        replace(cache, "_flights", cache.AsyncSingleflight())
        replace(cache, "metrics", cache.CacheMetrics())
        replace(nodes.coref, "resolve", resolve)
        replace(nodes.intent_mod, "classify", classify)
        replace(embeddings, "_client", lambda: SimpleNamespace(embeddings=SimpleNamespace(create=create)))
        replace(retrieval.milvus_client, "acall", acall)
        replace(retrieval.milvus_client, "get_client", object)
        replace(retrieval.milvus_client, "ensure_collection", lambda *a, **kw: None)
        replace(retrieval.milvus_client, "hybrid_search", search)
        replace(retrieval.rerank, "rerank", rerank)
        # Keep import/previous-run garbage collection outside both measured windows.
        gc.collect()
        result = await _measure(requests, concurrency, run)
        stats = cache.metrics.snapshot()
        return {**result, **counts, **stats, "coalesced": stats["emb_coalesced"] + stats["rag_coalesced"]}


async def _semantic_benchmark():
    """Fixed synthetic vectors isolate the cache path from embedding quality."""
    from app.config import settings
    from app.core import cache, retrieval, semantic_cache
    pairs = [("运费规则", "配送费用怎么算"), ("退货期限", "多久之内能退货"),
             ("会员权益", "开通会员有哪些好处"), ("开具发票", "如何申请电子发票"),
             ("保修范围", "哪些损坏可以保修"), ("积分有效期", "积分会过期吗"),
             ("换货条件", "什么情况能换货"), ("优惠券叠加", "多张券能一起用吗"),
             ("包邮地区", "哪些地方免邮"), ("支付方式", "支持哪些付款渠道")]
    vectors = {}
    for i, (original, rewrite) in enumerate(pairs):
        axis = [float(j == i) for j in range(len(pairs))]
        vectors[original] = axis + [0.]
        vectors[rewrite] = axis + [.2]

    async def embed(text):
        return vectors[text]

    async def run(enabled):
        calls = 0

        async def milvus(fn):
            nonlocal calls
            calls += 1
            return [{"id": calls, "question": "示例", "answer": "公开条款"}]

        with patch.object(settings, "semantic_cache_enabled", enabled), \
             patch.object(cache, "_backend", cache.InMemoryTTLCache()), \
             patch.object(cache, "metrics", cache.CacheMetrics()), \
             patch.object(retrieval.milvus_client, "acall", milvus):
            for question, _ in pairs:
                await retrieval.search_knowledge(question, strategy="vector", split=False)
            for i, (_, rewrite) in enumerate(pairs):
                hits = await retrieval.search_knowledge(rewrite, strategy="vector", split=False)
                if enabled and hits[0]["id"] != i+1:
                    raise RuntimeError("unexpected semantic match")
            return {"hits": cache.metrics.rag_semantic_hits, "milvus_calls": calls}

    with patch.object(settings, "cache_enabled", True), patch.object(retrieval.embeddings, "embed_query", embed), \
         patch.object(semantic_cache, "public_cache", semantic_cache.SemanticCache(threshold=.93)):
        return {"pairs": len(pairs), "l1": await run(False), "l2": await run(True)}


def _routing_benchmark():
    from app.tools import tool_router
    from app.tools.registry import ToolSpec

    topics = ["发票", "会员", "积分", "物流", "保修", "退货", "支付", "运费", "优惠券", "库存"]
    actions = ["进度", "费用", "适用条件", "历史记录", "异常处理"]
    specs = [ToolSpec(f"lookup_{i}_{j}", f"查询{topic}相关的{action}",
                      {"type": "object", "properties": {"keyword": {"type": "string", "description": topic}}},
                      None, "read", "builtin")
             for i, topic in enumerate(topics) for j, action in enumerate(actions)]
    cases = [("发票开到哪一步了", 0), ("我的会员需要交多少费用", 6), ("积分能抵扣的条件", 12),
             ("想看看之前的物流记录", 18), ("保修异常怎么处理", 24), ("退货办完了没", 25),
             ("查一下支付手续费", 31), ("运费减免条件", 37), ("优惠券使用历史", 43), ("库存不对怎么处理", 49)]
    hits = original = selected = 0
    with patch.object(tool_router, "tool_router_metrics", tool_router.ToolRouterMetrics()):
        for query, target in cases:
            result = tool_router.select_tools(query, specs, top_k=5)
            hits += specs[target] in result.selected
            original += result.original_schema_tokens
            selected += result.selected_schema_tokens
    return {"tools": len(specs), "queries": len(cases), "recall_at_5": hits / len(cases),
            "original_tokens": original / len(cases), "selected_tokens": selected / len(cases),
            "saved_fraction": 1 - selected / original}


async def _parallel_benchmark():
    from unittest.mock import AsyncMock
    from langchain_core.messages import AIMessage
    from app.config import settings
    from app.graph import nodes
    from app.tools.registry import ToolSpec

    async def read(args):
        await asyncio.sleep(.08)
        return {"available": True}

    specs = [ToolSpec(f"read_{i}", "模拟只读查询", {"type": "object"},
                      SimpleNamespace(ainvoke=read), "read", "builtin") for i in range(3)]
    calls = [{"name": spec.name, "args": {}, "id": str(i)} for i, spec in enumerate(specs)]
    state = {"user_id": "synthetic", "messages": [AIMessage(content="", tool_calls=calls)]}
    times = {False: [], True: []}
    with patch.object(nodes.registry, "get_all_specs", AsyncMock(return_value=specs)), \
         patch.object(nodes.engine, "_audit", AsyncMock()), patch.object(settings, "tool_max_concurrency", 3):
        for _ in range(5):
            for enabled in times:
                with patch.object(settings, "parallel_tool_calls_enabled", enabled):
                    start = time.perf_counter()
                    result = await nodes.agent_tools(state)
                    times[enabled].append((time.perf_counter()-start)*1000)
                    if ([m.tool_call_id for m in result["messages"]] != ["0", "1", "2"]
                            or not all(m.status == "success" for m in result["messages"])):
                        raise RuntimeError("unexpected tool result")
    return {"rounds": 5, "delay_ms": 80, "serial_p50_ms": _percentile(times[False], 50),
            "parallel_p50_ms": _percentile(times[True], 50)}


async def run_simulated_benchmark(requests=40, concurrency=10, *, llm_ms=600, embedding_ms=150,
                                  milvus_ms=30, rerank_ms=250):
    delays = dict(llm=llm_ms, embedding=embedding_ms, milvus=milvus_ms, rerank=rerank_ms)
    if min(delays.values()) < 0:
        raise ValueError("simulated delays must be nonnegative")
    # Standalone CLI also works in a checkout without a .env file.
    with patch.dict(os.environ, CHAT_MODEL="offline", CHAT_API_KEY="offline",
                    CHAT_BASE_URL="http://127.0.0.1:9", EMBED_API_KEY="offline", RERANK_API_KEY="offline",
                    DATABASE_URL="mysql+asyncmy://offline@127.0.0.1:9/offline", LANGFUSE_PUBLIC_KEY=""):
        baseline = await _simulate(False, requests, concurrency, delays)
        optimized = await _simulate(True, requests, concurrency, delays)
        semantic = await _semantic_benchmark()
        routing = _routing_benchmark()
        parallel = await _parallel_benchmark()
    reductions = {k: 1 - optimized[k] / baseline[k] for k in baseline
                  if k.endswith("_calls") and baseline[k]}
    return {"mode": "simulated", "requests": requests, "concurrency": concurrency,
            "delays_ms": delays, "baseline": baseline, "optimized": optimized,
            "call_reductions": reductions, "semantic": semantic, "routing": routing, "parallel": parallel}


async def _chat(client, text, start):
    ttft, terminal = None, False
    async with client.stream("POST", "/api/chat", json={"message": text}) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.strip() == "event: error":
                return False, None
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if not isinstance(event, dict) or event.get("event") in ("error", "termination"):
                return False, None
            if event.get("delta") and ttft is None:
                ttft = (time.perf_counter() - start) * 1000
            if event.get("event") in ("done", "interrupt"):
                terminal = True
    return terminal, ttft


async def run_online_benchmark(requests, concurrency, *, base_url, token, endpoint="chat"):
    import httpx

    if not token or not token.strip():
        raise ValueError("online mode requires --token")
    if endpoint not in {"agent", "chat"}:
        raise ValueError("invalid endpoint")
    async with httpx.AsyncClient(base_url=base_url, headers={"Authorization": f"Bearer {token}"},
                                 timeout=130, trust_env=False, follow_redirects=False) as client:
        async def send(i, text, start):
            try:
                if endpoint == "chat":
                    return await _chat(client, text, start)
                response = await client.post("/api/agent", json={"message": text})
                response.raise_for_status()
                data = response.json()
                return isinstance(data, dict) and "conversation_id" in data, None
            except (httpx.HTTPError, ValueError):
                return False, None

        return {"mode": "online", "endpoint": endpoint, "requests": requests,
                "concurrency": concurrency, **await _measure(requests, concurrency, send)}


def _table(report):
    before, after = report["baseline"], report["optimized"]
    print("| 指标 | Baseline | Optimized | 变化 |")
    print("|---|---:|---:|---:|")
    for name, key in [("P50 (ms)", "p50_ms"), ("P95 (ms)", "p95_ms"), ("P99 (ms)", "p99_ms"),
                      ("QPS", "qps"), ("Embedding 调用", "embedding_calls"),
                      ("Milvus 调用", "milvus_calls"), ("Rerank 调用", "rerank_calls"),
                      ("LLM 调用", "llm_calls"), ("Embedding 命中率", "emb_hit_rate"),
                      ("RAG 命中率", "rag_hit_rate"), ("Singleflight 合并", "coalesced")]:
        a, b = before[key], after[key]
        if key.endswith("_rate"):
            print(f"| {name} | {a:.1%} | {b:.1%} | {(b-a)*100:+.1f} pp |")
        else:
            change = f"{b/a-1:+.1%}" if a else "—"
            print(f"| {name} | {a} | {b} | {change} |")


    sem, route, tools = report["semantic"], report["routing"], report["parallel"]
    print("\n| 模拟专项 | 基线 | 启用后 |")
    print("|---|---:|---:|")
    print(f"| 同义改写命中率（{sem['pairs']} 对合成向量） | {sem['l1']['hits']/sem['pairs']:.1%} | "
          f"{sem['l2']['hits']/sem['pairs']:.1%} |")
    print(f"| Milvus 调用（含预热） | {sem['l1']['milvus_calls']} | {sem['l2']['milvus_calls']} |")
    print(f"| 平均 Schema Token 估算（50 → 5） | {route['original_tokens']:.1f} | {route['selected_tokens']:.1f} |")
    print(f"| Schema Token 节省率 | — | {route['saved_fraction']:.1%} |")
    print(f"| Recall@5（{route['queries']} 题） | — | {route['recall_at_5']:.1%} |")
    print(f"| 3 个只读工具 × 80 ms，5 轮 P50 (ms) | {tools['serial_p50_ms']} | {tools['parallel_p50_ms']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["simulated", "online"], default="simulated")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--endpoint", choices=["chat", "agent"], default="chat")
    parser.add_argument("--token", help="required for online mode only")
    for name, ms in (("llm", 600), ("embedding", 150), ("milvus", 30), ("rerank", 250)):
        parser.add_argument(f"--{name}-ms", type=int, default=ms)
    args = parser.parse_args()
    if min(args.requests, args.concurrency) < 1:
        parser.error("--requests and --concurrency must be positive")
    if args.mode == "simulated":
        delays = {k: v for k, v in vars(args).items() if k.endswith("_ms")}
        if min(delays.values()) < 0:
            parser.error("simulated delays must be nonnegative")
        result = asyncio.run(run_simulated_benchmark(args.requests, args.concurrency, **delays))
        _table(result)
    else:
        if not args.token or not args.token.strip():
            parser.error("online mode requires --token")
        result = asyncio.run(run_online_benchmark(args.requests, args.concurrency, base_url=args.base_url,
                                                  token=args.token, endpoint=args.endpoint))
        print(json.dumps(result, indent=2))
    if args.output_json:
        args.output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
