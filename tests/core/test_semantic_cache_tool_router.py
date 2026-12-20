from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.core import cache, retrieval, semantic_cache
from app.graph import nodes
from app.tools.registry import ToolSpec
from app.tools.tool_router import select_tools


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "semantic_cache_enabled", True)
    monkeypatch.setattr(cache, "_backend", cache.InMemoryTTLCache())
    monkeypatch.setattr(cache, "metrics", cache.CacheMetrics())
    monkeypatch.setattr(semantic_cache, "public_cache", semantic_cache.SemanticCache())
    calls = AsyncMock(return_value=[{"id": 1, "question": "问", "answer": "答"}])
    rank = AsyncMock(return_value=[(0, .9)])
    embed = AsyncMock(side_effect=lambda text: [0., 1.] if "会员" in text else [1., .01 * len(text)])
    monkeypatch.setattr(retrieval.embeddings, "embed_query", embed)
    monkeypatch.setattr(retrieval.milvus_client, "acall", calls)
    monkeypatch.setattr(retrieval.rerank, "rerank", rank)
    return calls, rank, embed


async def test_three_tiers_and_isolation(rag):
    calls, rank, embed = rag

    async def ask(q, **kwargs):
        return await retrieval.search_knowledge(q, collection="faq", split=False, **kwargs)

    a = await ask("运费")
    a[0]["answer"] = "modified"
    assert (await ask("配送费如何计算"))[0]["answer"] == "答"
    assert calls.await_count == rank.await_count == cache.metrics.rag_semantic_hits == 1
    await ask("配送费如何计算")
    assert embed.await_count == 2 and cache.metrics.rag_hits == 1
    await ask("会员权限")
    await ask("运费", category="限时")
    await ask("运费", top_k=3)
    assert await cache.bump_kb_version("faq") == 2
    await ask("运费")
    assert calls.await_count == rank.await_count == 5
    await ask("订单3003运费")
    await ask("专用", client=object())
    await ask("跳过", use_cache=False)
    assert calls.await_count == rank.await_count == 8


async def test_split_batches_only_missing_vectors(rag, monkeypatch):
    calls, rank, embed = rag
    batch = AsyncMock(return_value=[[1., 0.], [0., 1.]])
    monkeypatch.setattr(retrieval.embeddings, "embed_texts", batch)
    await retrieval.search_knowledge("运费多少，会员权限")
    await retrieval.search_knowledge("配送费多少，会员待遇")
    assert batch.await_count == 2 and embed.await_count == 0
    assert calls.await_count == rank.await_count == 2
    assert cache.metrics.rag_semantic_hits == 2


def test_lru_ttl_and_private_fields():
    now = 0
    store = semantic_cache.SemanticCache(max_entries=2, ttl_seconds=5, clock=lambda: now)
    ns = (1, "faq", "vector", 3, "*")
    with pytest.raises(TypeError):
        store.put(ns, [1], [], user_id="private")
    with pytest.raises(TypeError):
        store.get(ns, [1], order_id="private")
    store.put(ns, [1], [{"order_id": "3003"}])
    assert store.get(ns, [1]) is None
    for v in ([1., 0.], [0., 1.]):
        store.put(ns, v, [{"answer": "ok"}])
    assert store.get(ns, [3., 0.])
    store.put(ns, [-1., 0.], [{"answer": "ok"}])
    assert store.get(ns, [0., 1.]) is None
    assert store.get((1, "other", "vector", 3, "*"), [1., 0.]) is None
    now = 5
    assert store.get(ns, [1., 0.]) is None


def specs():
    topics = ["物流", "退货", "发票", "商品库存", "积分", "优惠券", "运费", "保修", "会员", "支付"]
    return [ToolSpec(f"service_{i}_{j}", f"{topic}业务的{action}查询",
                     {"type": "object", "properties": {"keyword": {"type": "string"}}},
                     object(), "read", "builtin")
            for i, topic in enumerate(topics) for j, action in enumerate(["进度", "规则", "记录", "费用", "异常"])]


def test_50_tool_recall_and_savings():
    pool = specs()
    assert len(pool) == 50
    for query, target in [("物流到哪了，查进度", 0), ("查发票记录", 12), ("保修费用", 38),
                          ("会员规则", 41), ("支付出现异常", 49), ("优惠券使用记录", 27)]:
        result = select_tools(query, pool, top_k=5)
        assert pool[target] in result.selected and len(result.selected) == 5
        assert result.selected_schema_tokens <= .30 * result.original_schema_tokens


def test_permission_priority_and_vector():
    pool = specs()
    pool[0].permission = "deny"
    pool[1].source = "mcp"
    result = select_tools("无匹配", pool, top_k=2, always_include={s.name for s in pool[:3]},
                          query_vector=[0, 1], spec_vectors={pool[-1].name: [0, 1]})
    assert result.selected == [pool[2], pool[-1]]


async def test_agent_binds_pruned_set(monkeypatch):
    pool = specs()
    monkeypatch.setattr(settings, "tool_router_enabled", True)
    monkeypatch.setattr(nodes.registry, "get_all_specs", AsyncMock(return_value=pool))
    chat = Mock()
    chat.bind_tools.return_value.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: chat)
    await nodes.main_agent({"messages": [HumanMessage(content="支付异常")]})
    bound = chat.bind_tools.call_args.args[0]
    assert len(bound) == 5 and pool[-1].tool in bound
