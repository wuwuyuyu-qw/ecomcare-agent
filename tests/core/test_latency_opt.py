import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.core import cache, embeddings, execution, retrieval
from app.graph import nodes, runtime

CLAUSES = ["运费多少", "多久到货", "能否退换"]
QUERY = "，".join(CLAUSES)


@pytest.fixture
async def rag(monkeypatch):
    monkeypatch.setattr(settings, "subquery_split", True)
    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(cache, "metrics", cache.CacheMetrics())
    cache.set_cache_backend_for_test(cache.InMemoryTTLCache())
    calls = SimpleNamespace(batches=[], active=0, peak=0, searches=[])

    async def embed(texts):
        calls.batches.append(list(texts))
        await asyncio.sleep(0.08)
        return [[CLAUSES.index(t)] for t in texts]

    def search(client, vec, text, *args):
        calls.searches.append(text)
        assert CLAUSES[vec[0]] == text
        return [{"id": text + str(i), "question": text, "answer": str(i),
                 "section_path": text + str(i)} for i in range(2)]

    async def rank(query, docs, top_n):
        calls.active += 1
        calls.peak = max(calls.active, calls.peak)
        try:
            await asyncio.sleep(0.10 if query == CLAUSES[0] else 0.08)
            return [(1, 0.9), (0, 0.7)]
        finally:
            calls.active -= 1

    monkeypatch.setattr(embeddings, "embed_texts", embed)
    monkeypatch.setattr(retrieval.milvus_client, "get_client", Mock())
    monkeypatch.setattr(retrieval.milvus_client, "ensure_collection", Mock())
    monkeypatch.setattr(retrieval.milvus_client, "hybrid_search", search)
    monkeypatch.setattr(retrieval.rerank, "rerank", rank)
    try:
        yield calls
    finally:
        await cache.close_cache_backend()


async def test_batch_bounded_parallel_and_order(rag, monkeypatch):
    monkeypatch.setattr(settings, "subquery_max_concurrency", 2)
    with execution.execution_scope(5) as scope:
        start = time.monotonic()
        hits = await retrieval.search_knowledge(QUERY, top_k=6)
        elapsed = time.monotonic() - start
    assert rag.batches == [CLAUSES]
    assert rag.peak == 2
    assert elapsed < 0.41  # 串行至少 3 × (80 + 80) ms。
    assert [h["id"] for h in hits] == [c + i for i in ("1", "0") for c in CLAUSES]
    stages = [s["stage"] for s in scope.summary()["stage_timings"]]
    assert stages.count("rag_embedding") == 1
    assert stages.count("rag_milvus") == stages.count("rag_rerank") == 3


async def test_partial_and_full_rag_hits_avoid_embedding(rag, monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    await retrieval.search_knowledge(CLAUSES[1])
    rag.batches.clear()
    first = await retrieval.search_knowledge(QUERY)
    assert rag.batches == [[CLAUSES[0], CLAUSES[2]]]
    assert await retrieval.search_knowledge(QUERY) == first
    assert len(rag.searches) == 3 and len(rag.batches) == 1
    assert (cache.metrics.rag_hits, cache.metrics.rag_misses) == (4, 3)


async def test_repeated_clauses_and_bm25(rag, monkeypatch):
    await retrieval.search_knowledge(QUERY + "，" + CLAUSES[0], strategy="hybrid")
    assert rag.batches == [CLAUSES]
    monkeypatch.setattr(retrieval.milvus_client, "bm25_search", Mock(return_value=[]))
    assert await retrieval.search_knowledge(QUERY, strategy="bm25") == []
    assert rag.batches == [CLAUSES]


@pytest.mark.parametrize("cached", [False, True])
async def test_failure_cancels_siblings(rag, monkeypatch, cached):
    monkeypatch.setattr(settings, "cache_enabled", cached)
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def rank(query, docs, top_n):
        if query == CLAUSES[0]:
            await asyncio.wait_for(started.wait(), 1)
            raise ValueError("rerank failed")
        started.set()
        try:
            await asyncio.sleep(5)
        finally:
            await asyncio.sleep(0.01)
            cancelled.set()

    monkeypatch.setattr(settings, "subquery_max_concurrency", 2)
    monkeypatch.setattr(retrieval.rerank, "rerank", rank)
    with pytest.raises(ValueError, match="rerank failed"):
        await retrieval.search_knowledge(QUERY)
    assert cancelled.is_set()


async def test_spans_report_failures_without_request_content():
    async with execution.trace_span("outside"):
        execution.record_span("ignored", 7)
    with execution.execution_scope(5) as scope:
        async with execution.trace_span("batch", {"batch_size": 3, "query": "private"}):
            await asyncio.sleep(0.01)
        with pytest.raises(ValueError):
            async with execution.trace_span("failed", {"token": "private"}):
                raise ValueError("private")
        execution.record_span("work", 8, {"prompt": "private"})
    spans = scope.summary()["stage_timings"]
    assert [e["stage"] for e in spans] == ["batch", "failed", "work"]
    assert spans[0]["duration_ms"] >= 5 and spans[0]["ok"]
    assert spans[0]["meta"] == {"batch_size": 3}
    assert spans[1]["ok"] is False
    assert spans[2]["duration_ms"] == 8
    assert "private" not in str(spans)


@pytest.mark.parametrize("enabled", [False, True])
async def test_fast_path_and_original_behavior(monkeypatch, enabled):
    monkeypatch.setattr(settings, "fast_path_routing_enabled", enabled)
    monkeypatch.setattr(settings, "skip_coref_without_history", False)
    monkeypatch.setattr(settings, "compound_agent_enabled", False)
    text = "帮我查一下订单1001的物流"
    coref = AsyncMock(return_value=text)
    classify = AsyncMock(return_value={"intent": "订单", "confidence": 0.93})
    tag = Mock()
    monkeypatch.setattr(nodes.coref, "resolve", coref)
    monkeypatch.setattr(nodes.intent_mod, "classify", classify)
    monkeypatch.setattr(nodes, "tag_intent", tag)
    state = {"messages": [HumanMessage(content=text)]}
    with execution.execution_scope(5) as scope:
        resolved = await nodes.resolve_reference(state)
        result = await nodes.classify_intent({**state, **resolved})
    assert result["route"] == "logistics" and result["intent_confidence"] is None
    assert result["trace"]["route_override_reason"] == "explicit_logistics_lookup"
    assert coref.await_count == classify.await_count == tag.call_count == int(not enabled)
    if enabled:
        assert result["trace"]["intent_fast_path"]
        assert result["trace"]["intent_model_attempted"] is False
        assert resolved["trace"]["coref_model_attempted"] is False
    else:
        assert result["trace"]["model_intent"] == "订单"
        tag.assert_called_once_with("订单", 0.93)
    assert [s["stage"] for s in scope.stage_timings] == ["resolve_reference", "classify_intent"]


async def test_history_and_policy_still_use_models(monkeypatch):
    monkeypatch.setattr(settings, "fast_path_routing_enabled", True)
    monkeypatch.setattr(settings, "compound_agent_enabled", False)
    coref = AsyncMock(return_value="如何查询快递的运费规则")
    classify = AsyncMock(return_value={"intent": "商品咨询", "confidence": 0.91})
    monkeypatch.setattr(nodes.coref, "resolve", coref)
    monkeypatch.setattr(nodes.intent_mod, "classify", classify)
    monkeypatch.setattr(nodes, "tag_intent", Mock())
    state = {"messages": [HumanMessage(content="我想了解快递"), AIMessage(content="好的"),
                          HumanMessage(content="如何查询运费规则")]}
    resolved = await nodes.resolve_reference(state)
    result = await nodes.classify_intent({**state, **resolved})
    assert result["route"] == "knowledge" and result["intent_confidence"] == 0.91
    assert coref.await_count == classify.await_count == 1


@pytest.mark.parametrize("enabled", [False, True])
async def test_progress_never_exposes_unguarded_answers(monkeypatch, enabled):
    async def source(*args, **kwargs):
        yield "messages", (AIMessage(content="private"), {"langgraph_node": "main_agent"})
        for node in ("resolve_reference", "retrieve_knowledge", "retrieve_policy",
                     "logistics_investigate", "agent_tools"):
            yield "updates", {node: {"trace": {"secret": "private"}}}
        yield "updates", {"main_agent": {"answer": "private"}}
        yield "updates", {"evidence_guard": {"answer": "safe"}}

    monkeypatch.setattr(runtime, "get_graph", lambda: SimpleNamespace(astream=source))
    monkeypatch.setattr(settings, "stream_progress_events_enabled", enabled)
    events = [ev async for ev in runtime._stream_events(1, {})]
    assert "private" not in str(events)
    assert [ev["text"] for ev in events if ev["type"] == "delta"] == ["safe"]
    labels = [ev["label"] for ev in events if ev["type"] == "progress"]
    expected = ["正在理解问题", "正在检索知识库", "正在检索知识库", "正在核验订单与物流", "正在调用业务工具"]
    assert labels == (expected if enabled else [])
    assert events[-1]["type"] == "done"


async def test_simulated_benchmark_measures_real_savings():
    from scripts.bench_latency import run_simulated_benchmark

    before = (settings.cache_enabled, settings.fast_path_routing_enabled, cache.metrics)
    report = await run_simulated_benchmark(requests=10, concurrency=5, llm_ms=55,
                                           embedding_ms=40, milvus_ms=5, rerank_ms=40)
    baseline, optimized = report["baseline"], report["optimized"]
    assert baseline["llm_calls"] == 20
    assert baseline["embedding_calls"] == baseline["rerank_calls"] == 24
    assert optimized["llm_calls"] == 8
    assert optimized["embedding_calls"] < 12 and optimized["rerank_calls"] < 12
    assert optimized["p50_ms"] < 0.75 * baseline["p50_ms"]
    assert optimized["qps"] > baseline["qps"]
    assert optimized["rag_hit_rate"] > 0 and optimized["coalesced"] > 0
    assert (settings.cache_enabled, settings.fast_path_routing_enabled, cache.metrics) == before


async def test_lock_span_ends_before_business_work(monkeypatch):
    from app.core.locks import InMemoryConversationLock

    lock = InMemoryConversationLock()
    monkeypatch.setattr(runtime, "get_lock_backend", lambda: lock)
    with execution.execution_scope(5) as scope:
        async with runtime._conversation_guard(42):
            assert scope.stage_timings[0]["stage"] == "lock_acquire"
            with pytest.raises(runtime.ConversationBusy):
                async with runtime._conversation_guard(42):
                    pytest.fail("busy lock acquired")
    assert [s["ok"] for s in scope.stage_timings] == [True, False]


@pytest.mark.parametrize("resume", [False, True])
async def test_sse_endpoints_forward_only_progress_fields(resume, monkeypatch):
    from app.api import actions, chat
    from app.core.auth import Principal

    async def source(*args, **kwargs):
        yield {"type": "progress", "stage": "agent_tools", "label": "正在调用业务工具",
               "answer": "private"}
        yield {"type": "done", "conversation_id": 1}

    principal = Principal("customer", "customer", "test")
    monkeypatch.setattr(settings, "stream_progress_events_enabled", True)
    if resume:
        monkeypatch.setattr(actions, "require_conversation_owner", AsyncMock())
        monkeypatch.setattr(runtime, "stream_resume", source)
        response = await actions.resume_action(actions.ResumeRequest(conversation_id=1, order_id="1001"),
                                               principal)
    else:
        monkeypatch.setattr(runtime, "stream_turn", source)
        response = await chat.chat(chat.ChatRequest(message="查询"), principal)
    frames = [frame async for frame in response.body_iterator]
    assert json.loads(frames[0].removeprefix("data: ")) == {
        "event": "progress", "stage": "agent_tools", "label": "正在调用业务工具"}
    assert "private" not in str(frames)


async def test_online_requires_token_and_ignores_progress_for_ttft():
    import httpx
    from scripts import bench_latency

    with pytest.raises(ValueError, match="token"):
        await bench_latency.run_online_benchmark(1, 1, base_url="http://127.0.0.1:9", token="")

    async def respond(request):
        return httpx.Response(200, text='data: {"event":"progress"}\n\ndata: {"event":"done"}\n\n')

    async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
        assert await bench_latency._chat(client, "hi", time.perf_counter()) == (True, None)
