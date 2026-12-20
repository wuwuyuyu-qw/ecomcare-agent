import asyncio
from unittest.mock import AsyncMock

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import settings
from app.core import event_bus as events
from app.core.event_bus import DomainEvent, InMemoryEventBus, RedisStreamEventBus


@pytest.fixture(params=["memory", "redis"])
async def bus(request):
    backend = (InMemoryEventBus() if request.param == "memory" else
               RedisStreamEventBus(FakeRedis(decode_responses=True)))
    await backend.ensure_group()
    await backend.ensure_group()
    yield backend
    await backend.close()
    with pytest.raises(RuntimeError):
        await backend.publish(DomainEvent("closed", "test", {}))


async def test_ack_and_dedup(bus):
    handler = AsyncMock()
    before = events.event_bus_metrics.dedup_skipped
    for _ in range(2):
        await bus.publish(DomainEvent("same", "test", {"value": 1}))
    await bus.consume_once("alice", handler)
    assert await bus.consume_once("bob", handler) == 0
    handler.assert_awaited_once()
    assert events.event_bus_metrics.dedup_skipped == before + 1
    if isinstance(bus, RedisStreamEventBus):
        assert (await bus.client.xpending(bus.stream_key, bus.group))["pending"] == 0
        assert await bus.client.ttl(bus.stream_key + ":done:same") > 0


async def test_poison_retry_dlq_and_replay(bus):
    attempts = []

    async def fail(event):
        attempts.append((event.event_id, event.attempt))
        if event.event_id == "bad":
            raise ValueError("private 13812345678")

    for key in ("bad", "good"):
        await bus.publish(DomainEvent(key, "test", {}))
    for _ in range(3):
        await bus.consume_once("worker", fail)
    assert attempts == [("bad", 0), ("good", 0), ("bad", 1), ("bad", 2)]
    rows = await bus.list_dlq()
    assert len(rows) == 1 and rows[0]["error_type"] == "ValueError"
    assert "13812345678" not in str(rows)
    if isinstance(bus, RedisStreamEventBus):
        assert (await bus.client.xpending(bus.stream_key, bus.group))["pending"] == 0
    assert await bus.replay_dlq(rows[0]["id"])
    assert not await bus.replay_dlq(rows[0]["id"])
    assert not await bus.list_dlq()
    handler = AsyncMock()
    await bus.consume_once("worker", handler)
    replayed = handler.await_args.args[0]
    assert replayed.event_id == "bad" and replayed.attempt == 0


async def test_crashed_consumer_is_claimed(monkeypatch):
    monkeypatch.setattr(settings, "event_bus_claim_idle_ms", 100)
    client = FakeRedis(decode_responses=True)
    bus = RedisStreamEventBus(client)
    await bus.ensure_group()
    await bus.publish(DomainEvent("orphan", "test", {}))
    assert await client.xreadgroup(bus.group, "A", {bus.stream_key: ">"}, count=1)
    handler = AsyncMock()
    assert await bus.consume_once("B", handler) == 0
    await asyncio.sleep(0.15)
    assert await bus.consume_once("B", handler) == 1
    handler.assert_awaited_once()
    assert (await client.xpending(bus.stream_key, bus.group))["pending"] == 0
    await bus.close()


async def test_concurrent_duplicate(bus):
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def handle(event):
        calls.append(event.event_id)
        started.set()
        await release.wait()

    for _ in range(2):
        await bus.publish(DomainEvent("twice", "test", {}))
    first = asyncio.create_task(bus.consume_once("A", handle, count=1))
    await asyncio.wait_for(started.wait(), 2)
    await bus.consume_once("B", handle, count=1)
    release.set()
    await first
    assert calls == ["twice"]


@pytest.mark.parametrize("payload", [{"nested": [{"api_key": "no"}]}, {"password": "no"},
                                    {"text": "手机13812345678"}, {"text": "a@example.com"}])
def test_no_secrets(payload):
    with pytest.raises(ValueError):
        DomainEvent("unsafe", "test", payload)


def test_admin_dlq(monkeypatch):
    from app.api import observability
    app = FastAPI()
    app.include_router(observability.router)
    bus = AsyncMock()
    bus.list_dlq.return_value = [{"id": "1-0"}]
    bus.replay_dlq.return_value = True
    monkeypatch.setattr(events, "_backend", bus)
    monkeypatch.setattr(settings, "async_event_bus_enabled", True)
    path = "/api/observability/dlq"
    with TestClient(app) as client:
        assert client.get(path).status_code == client.post(path + "/1-0/replay").status_code == 401
        app.dependency_overrides[observability.require_admin] = lambda: object()
        assert client.get(path).json()["items"] == [{"id": "1-0"}]
        assert client.post(path + "/1-0/replay").json()["replayed"]
        bus.replay_dlq.assert_awaited_once_with("1-0")


async def test_async_audit_dispatch_does_not_transport_arguments(monkeypatch):
    from app.tools import engine
    bus = InMemoryEventBus()
    monkeypatch.setattr(events, "_backend", bus)
    monkeypatch.setattr(settings, "async_event_bus_enabled", True)
    write = AsyncMock()
    monkeypatch.setattr(engine.repository, "log_tool_audit", write)
    await engine._audit(1, "tool-id", "query_order", None, {"password": "private"}, None,
                        "成功", None, 0, 42)
    write.assert_not_called()
    await bus.consume_once("test", events.dispatch_event)
    write.assert_awaited_once()
    assert write.await_args.kwargs["duration_ms"] == 42 and "private" not in str(write.await_args)


async def test_live_streams_probe_offline():
    from scripts.verify_live_stack import streams_check
    async with FakeRedis(decode_responses=True) as client:
        await streams_check(client, "isolated:")


async def test_low_confidence_uses_database_reference(monkeypatch):
    from app.graph import nodes
    from langchain_core.messages import HumanMessage
    bus = InMemoryEventBus()
    monkeypatch.setattr(settings, "async_event_bus_enabled", True)
    monkeypatch.setattr(events, "_backend", bus)
    write = AsyncMock()
    lookup = AsyncMock(return_value="订单问题")
    monkeypatch.setattr(nodes.repository, "get_user_message_text", lookup)
    monkeypatch.setattr(nodes.repository, "insert_low_confidence", write)
    await nodes.fallback_reply({"conversation_id": 4, "messages": [HumanMessage(content="订单问题", id="db-8")]})
    write.assert_not_called()

    async def handle(event):
        assert "订单问题" not in event.encode()
        await events.dispatch_event(event)

    await bus.consume_once("worker", handle)
    lookup.assert_awaited_once_with(4, 8)
    assert write.await_args.args[:2] == (4, "订单问题")


async def test_worker_lifecycle_and_metrics(monkeypatch):
    from app.api.observability import prometheus_metrics
    monkeypatch.setattr(settings, "async_event_bus_enabled", True)
    monkeypatch.setattr(settings, "redis_url", "")
    delivered = asyncio.Event()

    async def consume(event):
        delivered.set()

    monkeypatch.setattr(events, "dispatch_event", consume)
    await events.init_event_bus()
    bus = events.get_event_bus()
    try:
        await bus.publish(DomainEvent("one", "test", {}))
        await asyncio.wait_for(delivered.wait(), 2)
    finally:
        await events.close_event_bus()
    assert events._worker is None and bus._closed
    metrics = (await prometheus_metrics()).body.decode()
    assert 'ecomcare_event_bus_events_total{event="acked"}' in metrics
    assert 'ecomcare_cache_requests_total{tier="rag",outcome="semantic_hit"}' in metrics
    assert 'ecomcare_tool_router_events_total{event="saved_schema_tokens"}' in metrics


async def test_cancelled_delivery_is_not_marked_done(bus):
    await bus.publish(DomainEvent("retryable", "test", {}))
    with pytest.raises(asyncio.CancelledError):
        await bus.consume_once("A", AsyncMock(side_effect=asyncio.CancelledError))
    if isinstance(bus, RedisStreamEventBus):
        assert not await bus.client.exists(bus.stream_key + ":done:retryable")
        bus.claim_idle_ms = 100
        await asyncio.sleep(.15)
    handler = AsyncMock()
    await bus.consume_once("B", handler)
    handler.assert_awaited_once()


async def test_damaged_envelope_is_quarantined_without_raw_data():
    client = FakeRedis(decode_responses=True)
    bus = RedisStreamEventBus(client)
    await bus.ensure_group()
    await client.xadd(bus.stream_key, {"event": "corrupted 13812345678"})
    await bus.publish(DomainEvent("healthy", "test", {}))
    handler = AsyncMock()
    await bus.consume_once("A", handler)
    handler.assert_awaited_once()
    dead = await bus.list_dlq()
    assert len(dead) == 1 and dead[0]["error_type"] == "InvalidEnvelope"
    assert "13812345678" not in str(dead)
    assert (await client.xpending(bus.stream_key, bus.group))["pending"] == 0
    await bus.close()


async def test_ticket_notification_only_after_successful_confirmation(monkeypatch):
    from app.core import hitl
    from app.core.execution import execution_scope
    from app.graph import nodes
    from app.tools.builtin.tickets import create_ticket
    from app.tools.registry import spec_from_langchain_tool

    bus = InMemoryEventBus()
    monkeypatch.setattr(settings, "async_event_bus_enabled", True)
    monkeypatch.setattr(settings, "demo_ticket_delay_seconds", 0)
    monkeypatch.setattr(events, "_backend", bus)
    monkeypatch.setattr(nodes.repository, "create_ticket_idempotent", AsyncMock(return_value=("T1", True)))
    monkeypatch.setattr(nodes, "interrupt", lambda preview: {"confirmed": True})
    spec = spec_from_langchain_tool(create_ticket, source="builtin", inject_conversation=True)
    args = {"description": "private 13812345678", "ticket_type": "售后"}
    call = {"id": "call", "name": "create_ticket", "args": args}
    digest = hitl.compute_action_digest("create_ticket", "alice", 4, args)
    key = hitl.compute_idempotency_key("task", "call", digest)
    with execution_scope(30) as scope:
        scope.ticket_decision = (hitl.ConfirmationRecord("alice", 4, digest, key), True)
        result = await nodes._ticket_call(call, 4, "alice", {spec.name: spec}, {"task_id": "task"})
    assert result.ok
    handler = AsyncMock()
    await bus.consume_once("worker", handler)
    observed = [c.args[0] for c in handler.await_args_list]
    assert [ev.event_type for ev in observed] == ["tool_audit", "ticket_created"]
    assert observed[-1].event_id == f"ticket:{key}"
    assert "13812345678" not in str(observed) and "alice" not in str(observed)
