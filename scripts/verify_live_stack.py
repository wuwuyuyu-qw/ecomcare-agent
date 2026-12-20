"""Explicit local Redis/MySQL integration checks. Online chat is opt-in."""
import argparse
import asyncio
import json
import os
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit
from uuid import uuid4

LOCAL = {"localhost", "127.0.0.1", "::1"}


class VerificationFailure(Exception):
    """Only fixed public check descriptions may be included in reports."""


def require(condition, check):
    if not condition:
        raise VerificationFailure(check)


async def lock_check(client, prefix):
    from app.core.locks import ConversationBusy, RedisConversationLock
    from app.core.redis_client import create_redis_client

    def lock(connection):
        return RedisConversationLock(connection, key_prefix=prefix, ttl_seconds=1.5,
                                     renew_interval_seconds=0.3)

    async with create_redis_client() as observer:
        async with lock(client).acquire(1):
            original = await observer.get(prefix + "1")
            await asyncio.sleep(2)
            require(original and await observer.get(prefix + "1") == original, "watchdog")
            try:
                async with lock(observer).acquire(1):
                    raise VerificationFailure("exclusive lease")
            except ConversationBusy:
                pass
            await observer.set(prefix + "1", "new-owner", ex=10)
        require(await observer.get(prefix + "1") == "new-owner", "compare and delete")
    async with lock(client).acquire(2):
        require(await client.exists(prefix + "2"), "acquire")
    require(not await client.exists(prefix + "2"), "release")


async def limit_check(client, prefix):
    from app.core.rate_limit import RedisSlidingWindowRateLimiter
    limiter = RedisSlidingWindowRateLimiter(client, key_prefix=prefix, fail_open=False)
    results = [await limiter.check("user", 2, 10) for _ in range(3)]
    require([r.allowed for r in results] == [True, True, False], "window")
    require(results[-1].retry_after_ms > 0 and await client.ttl(prefix + "user") > 0, "expiry")


async def cache_check(client, prefix):
    from app.config import settings
    from app.core import cache

    calls = 0

    async def load():
        nonlocal calls
        calls += 1
        return [{"id": calls}]

    async def read():
        return await cache.cached_retrieval(collection="probe", strategy="hybrid", top_k=1,
                                            category=None, query="q", bm25_text="q", loader=load)

    previous = settings.cache_key_prefix, settings.cache_enabled, cache._backend
    try:
        settings.cache_key_prefix, settings.cache_enabled = prefix, True
        cache.set_cache_backend_for_test(cache.RedisCacheBackend(client))
        require(await read() == await read() == [{"id": 1}], "cache hit")
        require(await cache.bump_kb_version("probe") == 2, "version")
        require(await read() == [{"id": 2}], "invalidation")
        keys = [key async for key in client.scan_iter(match=prefix + "rag:*")]
        require(len(keys) == 2 and all([await client.ttl(key) > 0 for key in keys]), "cache TTL")
    finally:
        settings.cache_key_prefix, settings.cache_enabled, cache._backend = previous


class Probe(TypedDict, total=False):
    question: str
    answer: str


async def checkpoint_check(client, prefix):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt
    from app.core.redis_client import create_redis_client
    from app.graph.checkpointer import AsyncRedisSaver

    def graph(saver):
        builder = StateGraph(Probe)
        builder.add_node("ask", lambda state: {"answer": interrupt(state["question"])})
        builder.add_edge(START, "ask")
        builder.add_edge("ask", END)
        return builder.compile(checkpointer=saver)

    cfg = {"configurable": {"thread_id": "probe"}}
    async with AsyncRedisSaver(create_redis_client(), key_prefix=prefix) as first:
        result = await graph(first).ainvoke({"question": "continue?"}, cfg)
        require(result["__interrupt__"][0].value == "continue?", "interrupt")
    async with AsyncRedisSaver(create_redis_client(), key_prefix=prefix) as second:
        other = graph(second)
        require((await other.aget_state(cfg)).next == ("ask",), "restore")
        result = await other.ainvoke(Command(resume="yes"), cfg)
        require(result["answer"] == "yes" and not (await other.aget_state(cfg)).next, "resume")
        await second.adelete_thread("probe")
        require(await second.aget_tuple(cfg) is None, "delete thread")


async def hitl_check(client, prefix):
    from app.core.hitl import ConfirmationRecord, InvalidConfirmationToken, RedisConfirmationStore
    store = RedisConfirmationStore(client, key_prefix=prefix)
    args = dict(user_id="probe", conversation_id=1, action_digest="test")
    record = ConfirmationRecord(**args, idempotency_key="once")
    token = await store.issue(record, 30)
    require(await store.consume(token, **args) == record, "consume")
    try:
        await store.consume(token, **args)
    except InvalidConfirmationToken:
        return
    raise VerificationFailure("replay")


async def streams_check(client, prefix):
    from app.core.event_bus import DomainEvent, RedisStreamEventBus

    bus = RedisStreamEventBus(client, stream_key=prefix + "events", dlq_key=prefix + "dlq",
                              group="verify", max_retries=3)
    await bus.ensure_group()
    delivered = []

    async def handle(event):
        delivered.append((event.event_id, event.attempt))

    async def poison(event):
        await handle(event)
        raise ValueError("synthetic failure")

    for _ in range(2):
        await bus.publish(DomainEvent("same", "probe", {}))
    await bus.consume_once("A", handle)
    require(delivered == [("same", 0)], "stream dedup")
    await bus.publish(DomainEvent("bad", "probe", {}))
    for _ in range(3):
        await bus.consume_once("A", poison)
    require(delivered[1:] == [("bad", i) for i in range(3)], "retry attempts")
    rows = await bus.list_dlq()
    require(len(rows) == 1 and rows[0]["event_id"] == "bad", "DLQ")
    require(await bus.replay_dlq(rows[0]["id"]) and not await bus.list_dlq(), "DLQ replay")
    require(await bus.consume_once("B", handle) == 1 and delivered[-1] == ("bad", 0), "redelivery")
    require((await client.xpending(bus.stream_key, bus.group))["pending"] == 0, "stream ACK")


async def redis_probe(check):
    from app.config import settings
    from app.core.redis_client import create_redis_client
    url = urlsplit(settings.redis_url)
    require(url.scheme in {"redis", "rediss"} and url.hostname in LOCAL and not url.query,
            "local REDIS_URL required")
    prefix = "ecomcare:verify:" + uuid4().hex + ":"
    async with create_redis_client() as client:
        await client.ping()
        try:
            await check(client, prefix)
        finally:
            keys = [k async for k in client.scan_iter(match=prefix + "*") if k.startswith(prefix)]
            if keys:
                await client.delete(*keys)


async def mysql_check():
    from sqlalchemy import delete, inspect, select
    from sqlalchemy.engine import make_url
    from app.config import settings
    from app.core.hitl import compute_action_digest, compute_idempotency_key
    from app.db import base, repository
    from app.db.models import Conversation, Ticket

    url = make_url(settings.database_url)
    require(url.get_backend_name() == "mysql" and url.host in LOCAL and not
            ({"host", "unix_socket"} & set(url.query)), "local DATABASE_URL required")

    def schema(connection):
        inspector = inspect(connection)
        columns = {c["name"] for c in inspector.get_columns("tickets")}
        require({"user_id", "idempotency_key", "action_digest"} <= columns, "ticket columns")
        unique = [i for i in inspector.get_indexes("tickets") if i["unique"]]
        unique.extend(inspector.get_unique_constraints("tickets"))
        require(any(i["column_names"] == ["idempotency_key"] for i in unique), "unique idempotency key")

    uid = "verify-" + uuid4().hex
    async with AsyncExitStack() as stack:
        stack.push_async_callback(base.engine.dispose)
        async with base.engine.connect() as conn:
            await conn.run_sync(schema)
        cid = await repository.create_conversation(uid)
        try:
            digest = compute_action_digest("create_ticket", uid, cid, {"description": "probe", "ticket_type": "咨询"})
            key = compute_idempotency_key(uid, "call", digest)
            args = cid, uid, "probe", "咨询", key, digest
            number, created = await repository.create_ticket_idempotent(*args)
            require(created and await repository.create_ticket_idempotent(*args) == (number, False), "replay")
            async with base.async_session() as session:
                numbers = await session.scalars(select(Ticket.ticket_no).where(Ticket.idempotency_key == key))
                require(numbers.all() == [number], "one ticket")
        finally:
            async with base.engine.begin() as conn:
                await conn.execute(delete(Ticket).where(Ticket.user_id == uid, Ticket.conversation_id == cid))
                await conn.execute(delete(Conversation).where(Conversation.user_id == uid, Conversation.id == cid))


async def online_check():
    from app.core.llm import get_chat_model
    result = await get_chat_model().ainvoke("Reply with OK only.")
    require(bool(result.content), "empty chat response")


async def verify(include_online_llm=False):
    checks = {}

    async def run(name, operation):
        try:
            await operation
            checks[name] = {"passed": True}
        except Exception as exc:
            # Do not render provider/connection errors, DSNs, SQL or parameters.
            checks[name] = {"passed": False, "error": type(exc).__name__}
            if isinstance(exc, VerificationFailure):
                checks[name]["check"] = str(exc)

    for check in (lock_check, limit_check, cache_check, checkpoint_check, hitl_check, streams_check):
        await run("redis_" + check.__name__.removesuffix("_check"), redis_probe(check))
    await run("mysql_ticket", mysql_check())
    if include_online_llm:
        await run("online_llm", online_check())
    return {"passed": all(c["passed"] for c in checks.values()),
            "include_online_llm": include_online_llm, "checks": checks}


def markdown(report):
    lines = ["# EcomCare 集成验收", "", "|检查|结果|详情|", "|---|---|---|"]
    for name, item in report["checks"].items():
        detail = item.get("check", item.get("error", ""))
        lines.append(f"|{name}|{'PASS' if item['passed'] else 'FAIL'}|{detail}|")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-online-llm", action="store_true", help="make one billable chat request")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    args = parser.parse_args()
    if not args.include_online_llm:
        for name in ("CHAT_API_KEY", "CHAT_MODEL", "CHAT_BASE_URL", "EMBED_API_KEY", "RERANK_API_KEY"):
            os.environ.setdefault(name, "offline")
    report = asyncio.run(verify(args.include_online_llm))
    data = json.dumps(report, ensure_ascii=False, indent=2)
    md = markdown(report)
    print(data, md, sep="\n\n")
    for path, content in ((args.output_json, data), (args.output_markdown, md)):
        if path:
            path.write_text(content + "\n", encoding="utf8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.exit(main())
