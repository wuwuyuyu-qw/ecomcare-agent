import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from fakeredis.aioredis import FakeRedis
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.core import hitl
from app.core.execution import execution_scope, utc_now
from app.db import base, repository
from app.db.models import Conversation, Ticket
from app.graph import nodes, runtime, task_context

ARGS = {"description": "外包装破损，需要人工协助", "ticket_type": "售后"}


@pytest.mark.parametrize("redis", [False, True])
async def test_bound_single_use_and_revoke(redis):
    store = hitl.RedisConfirmationStore(FakeRedis()) if redis else hitl.InMemoryConfirmationStore()
    digest = hitl.compute_action_digest("create_ticket", "alice", 1, ARGS)
    assert digest == hitl.compute_action_digest("create_ticket", "alice", 1, dict(reversed(ARGS.items())))
    altered = hitl.compute_action_digest("create_ticket", "alice", 1, {**ARGS, "ticket_type": "投诉"})
    record = hitl.ConfirmationRecord("alice", 1, digest, hitl.compute_idempotency_key("t", "c", digest))
    token = await store.issue(record, 30)
    binding = dict(user_id="alice", conversation_id=1, action_digest=digest)
    for bad in (dict(user_id="bob"), dict(conversation_id=2), dict(action_digest=altered)):
        with pytest.raises(hitl.InvalidConfirmationToken):
            await store.consume(token, **(binding | bad))
    await store.revoke(token, user_id="bob", conversation_id=1)
    results = await asyncio.gather(*(store.consume(token, **binding) for _ in range(8)), return_exceptions=True)
    assert results.count(record) == 1
    assert sum(isinstance(r, hitl.InvalidConfirmationToken) for r in results) == 7
    with pytest.raises(hitl.InvalidConfirmationToken):
        await store.consume(token, **binding)
    token = await store.issue(record, 30)
    await store.revoke(token, user_id="alice", conversation_id=1)
    with pytest.raises(hitl.InvalidConfirmationToken):
        await store.consume(token, **binding)
    token = await store.issue(record, 1)
    await asyncio.sleep(1.05)
    with pytest.raises(hitl.InvalidConfirmationToken):
        await store.consume(token, **binding)
    await store.close()
    with pytest.raises(RuntimeError):
        await store.issue(record, 30)


@pytest.fixture
async def db(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for table in (Conversation.__table__, Ticket.__table__):
            await conn.run_sync(table.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(base, "async_session", sessions)
    async with sessions.begin() as s:
        s.add(Conversation(id=1, user_id="alice"))
    try:
        yield sessions
    finally:
        await engine.dispose()


async def test_idempotent_and_conflict(db, monkeypatch):
    params = dict(conversation_id=1, user_id="alice", **ARGS, idempotency_key="a"*64, action_digest="b"*64)
    create = repository.create_ticket_idempotent
    no, created = await create(**params)
    assert created and await create(**params) == (no, False)
    for bad in (dict(user_id="bob"), dict(action_digest="c"*64), dict(conversation_id=2)):
        with pytest.raises(repository.IdempotencyConflictError):
            await create(**(params | bad))
    # Simulate a stale first read. The second INSERT hits SQLite's real unique constraint.
    async with db() as session:
        scalar = session.scalar
        async def stale(*args, **kwargs):
            monkeypatch.setattr(session, "scalar", scalar)
            return None
        monkeypatch.setattr(session, "scalar", stale)
        monkeypatch.setattr(base, "async_session", lambda: session)
        rollback = AsyncMock(wraps=session.rollback)
        monkeypatch.setattr(session, "rollback", rollback)
        assert await create(**params) == (no, False)
        rollback.assert_awaited_once()
    async with db() as s:
        assert await s.scalar(select(func.count()).select_from(Ticket)) == 1


def ticket_state(args=ARGS):
    message = "请帮我创建售后工单"
    context = task_context.begin_turn(None, "alice", 1, message,
                                      {"now": utc_now(), "task_id": "task", "request_id": "r"})
    return {"messages": [HumanMessage(content=message), AIMessage(content="", tool_calls=[
        {"id": "call-1", "name": "create_ticket", "args": args}])],
        "task_context": context, "conversation_id": 1, "user_id": "alice", "route": "business"}


@pytest.fixture
async def ticket(monkeypatch):
    from app.tools.builtin.tickets import create_ticket
    spec = nodes.registry.spec_from_langchain_tool(create_ticket, source="builtin", inject_conversation=True)
    monkeypatch.setattr(nodes.registry, "get_all_specs", AsyncMock(return_value=[spec]))
    monkeypatch.setattr(repository, "insert_tool_audit", AsyncMock())
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "hitl_ticket_write_enabled", True)
    monkeypatch.setattr(settings, "demo_ticket_delay_seconds", 0)
    monkeypatch.setattr(settings, "context_window_max_tokens", 65536)
    try:
        yield spec
    finally:
        await hitl.close_confirmation_store()


@pytest.mark.parametrize("confirm", [True, False])
async def test_checkpoint_resume_and_guard(db, ticket, confirm, monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph, START, END
    from app.graph.state import ConversationState

    builder = StateGraph(ConversationState)
    builder.add_node("agent_tools", nodes.agent_tools)
    builder.add_edge(START, "agent_tools")
    builder.add_edge("agent_tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)
    monkeypatch.setattr(runtime, "_post_turn_maintenance", AsyncMock())
    store = hitl.get_confirmation_store()
    issue = AsyncMock(wraps=store.issue)
    monkeypatch.setattr(store, "issue", issue)
    events = [event async for event in runtime._stream_events(1, ticket_state())]
    preview = events[-1]
    assert preview["kind"] == "confirm_ticket" and preview["preview"] == ARGS
    assert "idempotency_key" not in preview
    token = preview["confirmation_token"]
    choice = {"confirmed": confirm, "confirmation_token": token}
    with pytest.raises(runtime.InvalidResume):
        await runtime.resume_turn(1, {"confirmed": True, "confirmation_token": "wrong-token"}, user_id="alice")
    result = await runtime.resume_turn(1, choice, user_id="alice")
    issue.assert_awaited_once()
    assert hitl.current_write_execution() is None
    state = result["state"]
    ctx = state["task_context"]
    assert token not in str(ctx)
    async with db() as s:
        rows = (await s.scalars(select(Ticket))).all()
    assert len(rows) == int(confirm)
    guard = nodes.answer_guard.guard_answer
    assert guard(state, "已创建工单")["allowed"] is confirm
    assert not guard(state, "已创建工单，已为您退款成功")["allowed"]
    if confirm:
        no = rows[0].ticket_no
        assert ctx["verified_facts"]["ticket_no"]["value"] == no
        assert guard(state, f"已创建工单，工单号为 {no}")["allowed"]
        assert not guard(state, "已创建工单，工单号为 T000000")["allowed"]
        assert json.loads(state["messages"][-1].content)["idempotent_replay"] is False
    with pytest.raises(hitl.InvalidConfirmationToken):
        await store.consume(token, user_id="alice", conversation_id=1, action_digest=preview["action_digest"])
    with pytest.raises((runtime.InvalidResume, runtime.ConversationNotFound)):
        await runtime.resume_turn(1, choice, user_id="alice")


async def test_feature_gate_and_invalid_arguments(ticket, monkeypatch):
    from app.api import actions
    from fastapi import HTTPException
    from app.core.auth import Principal

    mock = Mock()
    mock.bind_tools.return_value = mock
    mock.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kwargs: mock)
    monkeypatch.setattr(actions, "require_conversation_owner", AsyncMock())
    monkeypatch.setattr(settings, "hitl_ticket_write_enabled", False)
    await nodes.main_agent(ticket_state())
    mock.bind_tools.assert_not_called()
    result = await nodes.agent_tools(ticket_state())
    assert "write_service_not_ready" in result["messages"][0].content
    with pytest.raises(HTTPException) as exc:
        await actions.resume_action(actions.ResumeRequest(conversation_id=1, confirmed=True),
                                    Principal("alice", "customer", "test"))
    assert exc.value.status_code == 409
    monkeypatch.setattr(settings, "hitl_ticket_write_enabled", True)
    await nodes.main_agent(ticket_state())
    mock.bind_tools.assert_called_once_with([ticket.tool])
    result = await nodes.agent_tools(ticket_state({**ARGS, "idempotency_key": "injected"}))
    assert "参数校验" in result["messages"][0].content


async def test_fetch_order_contract_and_audit(monkeypatch):
    from app.tools import contracts

    monkeypatch.setattr(nodes.business, "owns_order", lambda uid, oid: oid == "1001")
    audit = AsyncMock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(repository, "log_tool_audit", audit)
    state = ticket_state()
    state["task_context"]["active_order_id"] = "1001"
    with execution_scope(3) as scope:
        result = await nodes.fetch_order(state)
        assert scope.tool_events[-1]["ok"] and scope.stage_timings[-1]["stage"] == "fetch_order"
        assert result["task_context"]["verified_facts"]["order_id"]["value"] == "1001"
        audit.assert_awaited_once()
        monkeypatch.setattr(nodes.business, "order_snapshot", lambda oid: {"order_id": "bad"})
        with pytest.raises(contracts.ContractError):
            await nodes.fetch_order(state)
        assert not scope.tool_events[-1]["ok"]
        assert not state["task_context"]["verified_facts"]


async def test_policy_bounded_ordered_merge(monkeypatch):
    from app.core import retrieval
    active = peak = 0

    async def search(q, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.03 if q == "first" else 0.01)
        active -= 1
        return [{"id": 2 if q == "last" else 1, "question": q, "answer": q,
                 "rerank_score": 0.8 if q == "first" else 0.95}]

    monkeypatch.setattr(settings, "subquery_max_concurrency", 2)
    monkeypatch.setattr(settings, "evidence_selection_enabled", False)
    monkeypatch.setattr(settings, "evidence_confidence_threshold", 0)
    monkeypatch.setattr(nodes.query_understanding, "expand_queries",
                        AsyncMock(return_value=["first", "second", "last"]))
    monkeypatch.setattr(retrieval, "search_knowledge", search)
    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", AsyncMock(return_value={"useful": True}))
    monkeypatch.setattr(nodes.policy_runtime, "build_citations", lambda rows: [
        {**r, "n": i} for i, r in enumerate(rows)])
    with execution_scope(3) as scope:
        result = await nodes.retrieve_policy(ticket_state())
        assert scope.stage_timings[-1]["stage"] == "retrieve_policy"
    assert peak == 2
    assert [c["question"] for c in result["citations"]] == ["second", "last"]


async def test_active_graph_preview_to_sse_confirmation(db, ticket, monkeypatch):
    from app.api import actions
    from app.core.auth import Principal
    from langgraph.checkpoint.memory import InMemorySaver

    monkeypatch.setattr(settings, "compound_agent_enabled", False)
    monkeypatch.setattr(nodes.coref, "resolve", AsyncMock(return_value="请转人工帮我建工单"))
    monkeypatch.setattr(nodes.intent_mod, "classify", AsyncMock(return_value={"intent": "人工", "confidence": 1.0}))
    model = Mock()
    model.bind_tools.return_value = model
    model.ainvoke = AsyncMock(side_effect=[ticket_state()["messages"][-1], AIMessage(content="已创建工单")])
    monkeypatch.setattr(nodes, "get_chat_model", lambda **kw: model)
    monkeypatch.setattr(repository, "append_message", AsyncMock(return_value=1))
    monkeypatch.setattr(runtime, "_post_turn_maintenance", AsyncMock())
    graph = runtime.build_graph(checkpointer=InMemorySaver())
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)
    turn = await runtime.run_turn("alice", "请转人工帮我建工单，外包装破损", 1)
    preview = turn["interrupt"]
    assert preview["type"] == "confirm_ticket" and "idempotency_key" not in preview
    async with db() as s:
        assert await s.scalar(select(func.count()).select_from(Ticket)) == 0
    req = actions.ResumeRequest(conversation_id=1, confirmed=True,
                                confirmation_token=preview["confirmation_token"])
    response = await actions.resume_action(req, Principal("alice", "customer", "test"))
    frames = [f async for f in response.body_iterator]
    assert preview["confirmation_token"] not in str(frames)
    assert any("已创建工单" in f for f in frames)
    async with db() as s:
        assert await s.scalar(select(func.count()).select_from(Ticket)) == 1
    assert (await runtime._final_state(1))["answer_validation"]["allowed"]
