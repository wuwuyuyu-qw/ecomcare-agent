import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.config import settings
from app.core import intent, retrieval
from app.core.execution import execution_scope
from app.core.model_router import invoke_with_fallback, router_metrics
from app.core.resilience import CircuitBreaker, CircuitOpenError, get_breaker, reset_breakers_for_test
from app.graph import nodes


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    reset_breakers_for_test()
    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "cb_failure_threshold", 2)
    yield
    reset_breakers_for_test()


async def test_half_open_concurrency_failure_cancellation_and_recovery():
    now = 0
    cb = CircuitBreaker("test", 2, 10, 2, clock=lambda: now)
    fail = AsyncMock(side_effect=TimeoutError)
    success = AsyncMock(return_value="ok")
    for expected in ("closed", "open"):
        with pytest.raises(TimeoutError):
            await cb.call(fail)
        assert cb.state.value == expected
    with pytest.raises(CircuitOpenError):
        await cb.call(success)
    success.assert_not_called()
    now = 10
    release = asyncio.Event()
    probes = [asyncio.create_task(cb.call(release.wait)) for _ in range(2)]
    await asyncio.sleep(0)
    assert cb.state.value == "half_open"
    with pytest.raises(CircuitOpenError):
        await cb.call(success)
    probes[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await probes[0]
    with pytest.raises(TimeoutError):
        await cb.call(fail)
    release.set()
    await probes[1]  # late success cannot close the new open generation
    assert cb.state.value == "open"
    now += 10
    assert await cb.call(success) == "ok"
    assert cb.state.value == "half_open"
    await cb.call(success)
    assert cb.state.value == "closed" and cb.failures == 0
    with pytest.raises(asyncio.CancelledError):
        await cb.call(AsyncMock(side_effect=asyncio.CancelledError))
    assert cb.failures == 0


@pytest.mark.parametrize("confidence", [0.6, 0.59, None, "error"])
async def test_upward_routing(monkeypatch, confidence):
    for k, v in dict(intent_mode="cost", intent_small_model="cheap",
                     intent_model="expert", intent_conf_threshold=0.6).items():
        monkeypatch.setattr(settings, k, v)
    calls = []

    def structured(schema, *, slot, model):
        async def run(prompt):
            calls.append(model)
            if model == "expert":
                return schema(intent="售后", confidence=0.81)
            if confidence == "error":
                raise TimeoutError
            return schema(intent="订单", **({} if confidence is None else {"confidence": confidence}))
        return RunnableLambda(run)

    monkeypatch.setattr(intent.llm, "structured", structured)
    result = await intent.classify("订单问题")
    if confidence == 0.6:
        assert calls == ["cheap"]
        assert result == dict(intent="订单", confidence=0.6, model="cheap", routed_tier="small")
    else:
        assert calls == ["cheap", "expert"]
        assert result == dict(intent="售后", confidence=0.81, model="expert", routed_tier="large_escalated")


async def test_primary_open_skips_provider_and_records_span():
    primary, backup = AsyncMock(side_effect=TimeoutError), AsyncMock(return_value="ok")
    count = router_metrics.snapshot()["fallback"]
    with execution_scope(30) as scope:
        for _ in range(3):
            assert await invoke_with_fallback("chat_primary", primary, "chat_fallback", backup) == "ok"
    assert primary.await_count == 2 and backup.await_count == 3
    assert router_metrics.snapshot()["fallback"] == count + 3
    assert scope.stage_timings[-1]["meta"]["fallback"] == 1
    with pytest.raises(asyncio.CancelledError):
        await invoke_with_fallback("other", AsyncMock(side_effect=asyncio.CancelledError), "backup", backup)
    assert backup.await_count == 3


async def test_agent_uses_configured_backup(monkeypatch):
    monkeypatch.setattr(settings, "fallback_chat_model", "backup")
    monkeypatch.setattr(nodes.registry, "get_all_specs", AsyncMock(return_value=[]))
    factory = Mock(side_effect=[Mock(ainvoke=AsyncMock(side_effect=TimeoutError)),
                                Mock(ainvoke=AsyncMock(return_value=AIMessage(content="ok")))])
    monkeypatch.setattr(nodes, "get_chat_model", factory)
    result = await nodes.main_agent({"messages": [HumanMessage(content="你好")]})
    assert result["messages"][0].content == "ok"
    assert factory.call_args.kwargs["slot"] == "fallback_chat"


async def test_rerank_degrades_in_original_rrf_order(monkeypatch):
    hits = [dict(id=i, question="Q", answer="A", score=0.03-i*0.005) for i in range(3)]
    monkeypatch.setattr(retrieval.milvus_client, "acall", AsyncMock(return_value=hits))
    provider = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(retrieval.rerank, "rerank", provider)
    for _ in range(3):
        out = await retrieval._search_leaf("Q", "hybrid_rerank", 2, None, None, "kb", "Q", [1])
        assert [h["id"] for h in out] == [0, 1]
        assert all(h["rerank_degraded"] for h in out)
        assert 1 >= out[0]["rerank_score"] > out[1]["rerank_score"] >= 0
    assert provider.await_count == 2 and get_breaker("rerank").state.value == "open"
    monkeypatch.setattr(settings, "rerank_fallback_to_hybrid", False)
    with pytest.raises(CircuitOpenError):
        await retrieval._search_leaf("Q", "hybrid_rerank", 2, None, None, "kb", "Q", [1])


def test_backup_never_inherits_secret_across_endpoints(monkeypatch):
    monkeypatch.setattr(settings, "fallback_chat_base_url", "https://backup.invalid/v1")
    monkeypatch.setattr(settings, "fallback_chat_api_key", "")
    with pytest.raises(ValueError, match="FALLBACK_CHAT_API_KEY"):
        intent.llm.resolve_slot("fallback_chat")


async def test_accuracy_does_not_invoke_small(monkeypatch):
    monkeypatch.setattr(settings, "intent_mode", "accuracy")
    monkeypatch.setattr(settings, "intent_small_model", "cheap")
    structured = Mock(return_value=RunnableLambda(lambda prompt: intent.IntentResult(intent="物流", confidence=0.77)))
    monkeypatch.setattr(intent.llm, "structured", structured)
    assert await intent.classify("物流") == {"intent": "物流", "confidence": 0.77}
    structured.assert_called_once_with(intent.IntentResult, slot="intent")
