import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fakeredis.aioredis import FakeRedis

from app.config import settings
from app.core import cache, embeddings, retrieval
from app.core.execution import execution_scope
from app.core.vector_contract import DENSE_DIMENSION


async def test_memory_ttl_and_lru():
    now = 0
    backend = cache.InMemoryTTLCache(max_entries=2, clock=lambda: now)
    await backend.set_json("a", [{"value": 1}], 5)
    await backend.set_json("b", [], 10)
    (await backend.get_json("a"))[0]["value"] = 2
    await backend.set_json("c", [3], 10)
    assert await backend.get_json("b") is None
    now = 4
    assert await backend.get_json("a") == [{"value": 1}]
    now = 5
    assert await backend.get_json("a") is None
    assert await backend.get_json("c") == [3]
    await backend.close()


@pytest.mark.parametrize("fails", [False, True])
async def test_singleflight_broadcast_and_retry(fails):
    group = cache.AsyncSingleflight()
    calls = 0

    async def load():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        if fails:
            raise ValueError("provider failed")
        return [{"nested": []}]

    results = await asyncio.gather(*(group.run("hot", load) for _ in range(20)),
                                   return_exceptions=True)
    assert calls == 1
    assert group.coalesced == 19
    if fails:
        assert all(isinstance(r, ValueError) and str(r) == "provider failed" for r in results)
        fails = False
    else:
        assert all(r == [{"nested": []}] for r in results)
        assert len({id(r[0]["nested"]) for r in results}) == 20
    assert await group.run("hot", load) == [{"nested": []}]
    assert calls == 2


async def test_cancel_one_waiter_preserves_shared_work():
    group = cache.AsyncSingleflight()
    started, release = asyncio.Event(), asyncio.Event()

    async def load():
        started.set()
        await release.wait()
        return 42

    first, second = [asyncio.create_task(group.run("hot", load)) for _ in range(2)]
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert await second == 42


@pytest.fixture
async def backend(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "cache_key_prefix", "test:")
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(cache, "metrics", cache.CacheMetrics())
    store = cache.InMemoryTTLCache()
    cache.set_cache_backend_for_test(store)
    try:
        yield store
    finally:
        await cache.close_cache_backend()


async def test_redis_json_version_and_close(backend):
    client = FakeRedis(decode_responses=True)
    store = cache.RedisCacheBackend(client)
    cache.set_cache_backend_for_test(store)
    await store.set_json("test:data", [{"nested": "退货"}], 60)
    assert 0 < await client.ttl("test:data") <= 60
    assert await store.get_json("test:data") == [{"nested": "退货"}]
    assert await cache.get_kb_version("knowledge") == 1
    versions = await asyncio.gather(*(cache.bump_kb_version("knowledge") for _ in range(5)))
    assert sorted(versions) == [2, 3, 4, 5, 6]
    assert await client.get("test:kb_ver:knowledge") == "6"
    assert await cache.get_kb_version("other") == 1
    await store.close()
    assert await store.get_json("test:data") is None
    assert await store.incr("version") is None


def vector(text):
    return [float(ord(text.strip()[0]))] * DENSE_DIMENSION


@pytest.fixture
def provider(monkeypatch):
    async def create(model, input, **kwargs):
        await asyncio.sleep(0)
        return SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=vector(input[i]))
                  for i in reversed(range(len(input)))],
            usage=SimpleNamespace(prompt_tokens=len(input)))

    api = SimpleNamespace(create=AsyncMock(side_effect=create))
    monkeypatch.setattr(embeddings, "_client", lambda: SimpleNamespace(embeddings=api))
    return api


async def test_embedding_partial_hit_dedup_order_and_usage(backend, provider):
    # SHA-256("A")，独立预置命中项。
    digest = "559aead08264d5795d3909718cdd05abd49572e84fe55590eef31a88a08fdffd"
    await backend.set_json(f"test:emb:v1:{settings.embed_model}:{digest}", vector("A"), 60)
    with execution_scope(30) as scope:
        result = await embeddings.embed_texts(["A", "B", "A", "C"])
        assert result == [vector(c) for c in "ABAC"]
        result[0][0] = 0
        assert result[2] == vector("A")
        assert [u["input_tokens"] for u in scope.usage] == [2]
    stats = cache.metrics.snapshot()
    assert (stats["emb_hits"], stats["emb_misses"], stats["emb_hit_rate"]) == (1, 2, 1 / 3)
    with execution_scope(30) as scope:
        assert await embeddings.embed_texts([" A ", "C", "B"]) == [vector(c) for c in "ACB"]
        assert scope.usage == []
    provider.create.assert_awaited_once()
    assert provider.create.await_args.kwargs["input"] == ["B", "C"]


async def test_embedding_singleflight(backend, provider):
    results = await asyncio.gather(*(embeddings.embed_query("B") for _ in range(20)))
    assert results == [vector("B")] * 20
    assert len({id(v) for v in results}) == 20
    provider.create.assert_awaited_once()
    assert cache.metrics.emb_coalesced == 19


async def test_invalid_batch_never_cached(backend, provider):
    create = provider.create.side_effect
    provider.create.side_effect = None
    provider.create.return_value = SimpleNamespace(data=[], usage=None)
    with pytest.raises(ValueError):
        await embeddings.embed_texts(["A", "B"])
    provider.create.side_effect = create
    assert await embeddings.embed_texts(["A", "B"]) == [vector("A"), vector("B")]
    assert provider.create.await_count == 2


@pytest.fixture
def search_apis(monkeypatch, provider):
    milvus = retrieval.milvus_client
    client = Mock()
    monkeypatch.setattr(milvus, "get_client", lambda: client)
    monkeypatch.setattr(milvus, "ensure_collection", Mock())
    hits = [{"id": 1, "question": "运费", "answer": "免邮"}]
    search = Mock(return_value=hits)
    rank = AsyncMock(return_value=[(0, 0.9)])
    monkeypatch.setattr(milvus, "hybrid_search", search)
    monkeypatch.setattr(retrieval.rerank, "rerank", rank)
    return search, rank


@pytest.mark.parametrize("redis", [False, True])
async def test_rag_hit_and_version_invalidation(backend, search_apis, redis):
    if redis:
        client = FakeRedis(decode_responses=True)
        client.keys = AsyncMock(side_effect=AssertionError("禁止扫描键"))
        cache.set_cache_backend_for_test(cache.RedisCacheBackend(client))
    search, rank = search_apis

    async def query():
        return await retrieval.search_knowledge("运费", collection="knowledge")

    first = await query()
    first[0]["rerank_score"] = -1
    assert (await query())[0]["rerank_score"] == 0.9
    assert search.call_count == rank.await_count == 1
    assert await cache.bump_kb_version("knowledge") == 2
    assert (await query())[0]["rerank_score"] == 0.9
    assert search.call_count == rank.await_count == 2
    assert cache.metrics.rag_hits == 1
    assert cache.metrics.rag_misses == 2
    assert cache.metrics.snapshot()["rag_hit_rate"] == 1 / 3
    if redis:
        client.keys.assert_not_awaited()


async def test_rag_singleflight_and_key_isolation(backend, search_apis, monkeypatch):
    monkeypatch.setattr(settings, "rerank_top_k", 10)
    monkeypatch.setattr(settings, "retrieval_collection", "knowledge")
    search, rank = search_apis
    results = await asyncio.gather(*(retrieval.search_knowledge("运费") for _ in range(20)))
    assert len({id(result[0]) for result in results}) == 20
    assert cache.metrics.rag_coalesced == 19
    assert search.call_count == rank.await_count == 1
    for kwargs in ({"bm25_text": "快递"}, {"category": "其他"}, {"top_k": 3},
                   {"collection": "other"}, {"client": Mock()}, {"use_cache": False}):
        await retrieval.search_knowledge("运费", **kwargs)
    assert search.call_count == rank.await_count == 7


async def test_only_leaves_cached_and_warmup_bypasses(backend, monkeypatch):
    milvus = retrieval.milvus_client
    client = Mock()
    client.query.return_value = [{"question": "运费多少"}]
    monkeypatch.setattr(milvus, "get_client", lambda: client)
    monkeypatch.setattr(milvus, "ensure_collection", Mock())
    search = Mock(return_value=[{"id": 1}])
    monkeypatch.setattr(milvus, "bm25_search", search)
    monkeypatch.setattr(settings, "subquery_split", True)
    for use in (True, True, False):
        await retrieval.search_knowledge("运费多少，多久到货", strategy="bm25", top_k=1, use_cache=use)
    assert (cache.metrics.rag_misses, cache.metrics.rag_hits) == (2, 2)
    assert search.call_count == 4
    assert await retrieval.warmup_knowledge()
    assert search.call_count == 5


async def test_redis_outage_does_not_break_answers(backend, provider, search_apis):
    client = AsyncMock()
    client.get.side_effect = ConnectionError("offline")
    client.set.side_effect = TimeoutError("offline")
    cache.set_cache_backend_for_test(cache.RedisCacheBackend(client))
    assert await embeddings.embed_texts(["A"]) == [vector("A")]
    assert (await retrieval.search_knowledge("运费"))[0]["rerank_score"] == 0.9
    assert provider.create.await_count == 2
    assert client.get.await_count >= 3 and client.set.await_count >= 2
    assert await cache.bump_kb_version("knowledge") is None


async def test_vectorize_bumps_only_after_successful_flush(backend, provider, monkeypatch):
    from app.kb import dualwrite

    row = SimpleNamespace(id=1, category="订单", questions="运费", answer="免邮",
                          section_path="", content_type="")
    repo, milvus = dualwrite.repository, dualwrite.milvus_client
    monkeypatch.setattr(repo, "list_pending_chunks", AsyncMock(side_effect=[[], [row], [row]]))
    monkeypatch.setattr(repo, "mark_chunk_vectorized", AsyncMock())
    monkeypatch.setattr(milvus, "ensure_collection", Mock())
    monkeypatch.setattr(milvus, "upsert_vectors", Mock())
    flush = Mock(side_effect=[RuntimeError("flush failed"), None])
    monkeypatch.setattr(milvus, "flush", flush)
    assert await dualwrite.vectorize_pending(client=Mock(), collection="new") == 0
    flush.assert_not_called()
    with pytest.raises(RuntimeError, match="flush failed"):
        await dualwrite.vectorize_pending(client=Mock(), collection="new")
    assert await cache.get_kb_version("new") == 1
    assert await dualwrite.vectorize_pending(client=Mock(), collection="new") == 1
    assert await cache.get_kb_version("new") == 2
    assert await cache.get_kb_version("other") == 1


async def test_memory_pressure_does_not_reset_version(backend):
    store = cache.InMemoryTTLCache(max_entries=3)
    cache.set_cache_backend_for_test(store)
    assert await cache.bump_kb_version("knowledge") == 2
    for i in range(10):
        await store.set_json(str(i), [i], 60)
    assert await store.get_json("7") is None
    assert await store.get_json("8") == [8]
    assert await cache.get_kb_version("knowledge") == 2
    assert await cache.bump_kb_version("knowledge") == 3


async def test_malformed_cache_values_are_misses(backend, provider, search_apis):
    client = AsyncMock()
    client.get.side_effect = lambda key: "1" if "kb_ver:" in key else '"bad data"'
    cache.set_cache_backend_for_test(cache.RedisCacheBackend(client))
    assert await embeddings.embed_query("A") == vector("A")
    assert (await retrieval.search_knowledge("运费"))[0]["rerank_score"] == 0.9
    assert cache.metrics.emb_hits == cache.metrics.rag_hits == 0


async def test_disabled_cache_preserves_original_provider_inputs(monkeypatch, provider, search_apis):
    monkeypatch.setattr(settings, "cache_enabled", False)
    texts = [" A ", "B", " A "]
    await embeddings.embed_texts(texts)
    assert provider.create.await_args.kwargs["input"] == texts
    for _ in range(2):
        await retrieval.search_knowledge("运费")
    assert search_apis[0].call_count == search_apis[1].await_count == 2
    assert provider.create.await_count == 3
