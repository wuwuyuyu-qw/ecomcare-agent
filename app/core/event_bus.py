"""Opt-in at-least-once delivery. Publish metadata and references, never user text."""
import asyncio
import json
import logging
import re
import time
from collections import deque
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Protocol
from uuid import uuid4

from redis.exceptions import ResponseError

from app.config import settings
from app.core.redis_client import create_redis_client

logger = logging.getLogger(__name__)
_PRIVATE = re.compile(
    r"(?i)(?:api[_-]?key|password|passwd|secret|authorization|access[_-]?token|bearer\s+|sk-[\w-]{8,}"
    r"|[\w.+-]+@[\w.-]+|(?<!\d)(?:1[3-9]\d{9}|\d{16,19})(?!\d)|身份证|手机号|密码)"
)
_PRIVATE_KEYS = {"phone", "email", "address", "mobile", "idcard", "bankcard", "user_id", "token",
                 "raw_question", "description", "arguments", "result_summary"}


def _safe(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and k.lower() not in _PRIVATE_KEYS and _safe(k) and _safe(v)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_safe(v) for v in value)
    if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
        return True  # pseudonymous tool-call digest
    return not _PRIVATE.search(str(value))


@dataclass(frozen=True)
class DomainEvent:
    event_id: str
    event_type: str
    payload: dict
    attempt: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if (not re.fullmatch(r"[\w:.-]{1,160}", self.event_id)
                or not re.fullmatch(r"[a-zA-Z][\w.-]{0,63}", self.event_type)
                or not isinstance(self.payload, dict) or not _safe(self.payload)
                or type(self.attempt) is not int or not 0 <= self.attempt <= 10):
            raise ValueError("invalid or sensitive event")
        datetime.fromisoformat(self.created_at)

    def encode(self):
        self._validate()  # mutable payload may have changed since construction
        return json.dumps(asdict(self), ensure_ascii=False, allow_nan=False)


@dataclass
class EventMetrics:
    published: int = 0
    acked: int = 0
    retried: int = 0
    dlq: int = 0
    dedup_skipped: int = 0

    def snapshot(self):
        return asdict(self)


event_bus_metrics = EventMetrics()


class EventBusBackend(Protocol):
    async def ensure_group(self): ...
    async def publish(self, event: DomainEvent) -> str: ...
    async def consume_once(self, consumer_name, handler, count=10, block_ms=0) -> int: ...
    async def list_dlq(self, limit=50) -> list[dict]: ...
    async def replay_dlq(self, message_id) -> bool: ...
    async def close(self): ...


def _text(value):
    return value.decode() if isinstance(value, bytes) else value


def _fields(values):
    return {_text(k): _text(v) for k, v in values.items()}


def _entry(mid, values):
    fields = _fields(values)
    return {"id": _text(mid), **asdict(DomainEvent(**json.loads(fields["event"]))),
            "error_type": fields["error_type"], "error_summary": fields["error_summary"]}


async def _process(fields, handler, max_retries):
    event = DomainEvent(**json.loads(fields["event"]))
    delay = min(5, float(fields.get("not_before", 0)) - time.time())
    if delay > 0:
        await asyncio.sleep(delay)
    try:
        async with asyncio.timeout(40):
            await handler(event)
    except Exception as exc:
        if event.attempt + 1 < max_retries:
            retry = replace(DomainEvent(**json.loads(fields["event"])), attempt=event.attempt + 1)
            due = time.time() + min(5, 0.1 * 2 ** event.attempt)
            return "retried", {"event": retry.encode(), "not_before": str(due)}
        name = type(exc).__name__
        if not re.fullmatch("[a-zA-Z_]{1,64}", name) or not _safe(name):
            name = "HandlerError"
        return "dlq", {"event": fields["event"], "error_type": name,
                       "error_summary": "handler failed"}
    return "success", {}


class _Base:
    def __init__(self, *, max_retries=None, maxlen=None):
        self.max_retries = max_retries or settings.event_bus_max_retries
        self.maxlen = maxlen or settings.event_bus_maxlen
        self._closed = False

    def _check(self):
        if self._closed:
            raise RuntimeError("event bus closed")

    @staticmethod
    def _record(outcome):
        event_bus_metrics.acked += 1
        if outcome == "retried":
            event_bus_metrics.retried += 1
        elif outcome == "dlq":
            event_bus_metrics.dlq += 1
        elif outcome == "duplicate":
            event_bus_metrics.dedup_skipped += 1


class InMemoryEventBus(_Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._queue = deque(maxlen=self.maxlen)
        self._dlq = {}
        self._done = {}
        self._busy = set()
        self._ready = asyncio.Event()

    async def ensure_group(self):
        self._check()

    async def publish(self, event):
        self._check()
        mid = uuid4().hex
        self._queue.append((mid, {"event": event.encode()}))
        self._ready.set()
        event_bus_metrics.published += 1
        return mid

    async def consume_once(self, consumer_name, handler, count=10, block_ms=0):
        self._check()
        if not self._queue and block_ms > 0:
            self._ready.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(self._ready.wait(), block_ms / 1000)
        while self._done and self._done[next(iter(self._done))] <= time.monotonic():
            del self._done[next(iter(self._done))]
        processed = 0
        for _ in range(min(count, len(self._queue))):
            if not self._queue:
                break
            mid, fields = self._queue.popleft()
            key = json.loads(fields["event"])["event_id"]
            if key in self._busy:
                self._queue.append((mid, fields))
                continue
            if key in self._done:
                self._record("duplicate")
            else:
                self._busy.add(key)
                try:
                    outcome, new = await _process(fields, handler, self.max_retries)
                except BaseException:
                    self._queue.appendleft((mid, fields))
                    raise
                finally:
                    self._busy.discard(key)
                if outcome == "success":
                    self._done[key] = time.monotonic() + 86400
                elif outcome == "retried":
                    self._queue.append((uuid4().hex, new))
                else:
                    self._dlq[mid] = new
                self._record(outcome)
            processed += 1
        return processed

    async def list_dlq(self, limit=50):
        self._check()
        return [_entry(mid, self._dlq[mid]) for mid in list(reversed(self._dlq))[:limit]]

    async def replay_dlq(self, message_id):
        self._check()
        row = self._dlq.get(message_id)
        if not row:
            return False
        await self.publish(replace(DomainEvent(**json.loads(row["event"])), attempt=0))
        del self._dlq[message_id]
        return True

    async def close(self):
        self._closed = True
        self._ready.set()


# Only the current lease holder may finish. XADD precedes XACK so an append
# failure leaves the original pending. A completed handler gets a 24h marker.
_FINISH = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then return 0 end
if ARGV[4] == 'success' then
    redis.call('SET', KEYS[3], '1', 'NX', 'EX', 86400)
elseif ARGV[4] ~= 'duplicate' then
    redis.call('XADD', KEYS[4], 'MAXLEN', '~', ARGV[5], '*', unpack(ARGV, 6))
end
redis.call('XACK', KEYS[1], ARGV[2], ARGV[3])
redis.call('DEL', KEYS[2])
return 1
"""
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
"""
_REPLAY = """
if #redis.call('XRANGE', KEYS[1], ARGV[1], ARGV[1]) == 0 then return 0 end
redis.call('XADD', KEYS[2], 'MAXLEN', '~', ARGV[2], '*', 'event', ARGV[3])
return redis.call('XDEL', KEYS[1], ARGV[1])
"""


class RedisStreamEventBus(_Base):
    def __init__(self, client, *, stream_key=None, dlq_key=None, group=None, claim_idle_ms=None, **kwargs):
        super().__init__(**kwargs)
        self.client = client
        self.stream_key = stream_key or settings.event_bus_stream_key
        self.dlq_key = dlq_key or settings.event_bus_dlq_key
        if self.stream_key == self.dlq_key:
            raise ValueError("DLQ requires a separate stream")
        self.group = group or settings.event_bus_group
        self.claim_idle_ms = claim_idle_ms or settings.event_bus_claim_idle_ms
        self._cursor = "0-0"
        self._ready = False

    async def ensure_group(self):
        self._check()
        try:
            await self.client.xgroup_create(self.stream_key, self.group, "0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._ready = True

    async def publish(self, event):
        self._check()
        mid = await self.client.xadd(self.stream_key, {"event": event.encode()},
                                     maxlen=self.maxlen, approximate=True)
        event_bus_metrics.published += 1
        return _text(mid)

    async def _handle(self, mid, raw, handler):
        damaged = False
        try:
            fields = _fields(raw)
            key = DomainEvent(**json.loads(fields["event"])).event_id
            float(fields.get("not_before", 0))
        except (ValueError, TypeError, KeyError, RecursionError):
            # Quarantine only a reference. Do not copy unvalidated bytes to the DLQ.
            damaged = True
            key = f"invalid:{_text(mid)}"
        lock = f"{self.stream_key}:processing:{key}"
        done = f"{self.stream_key}:done:{key}"
        owner = uuid4().hex
        # Bound handler time below lease expiry. A dead worker leaves no permanent lock.
        if not await self.client.set(lock, owner, nx=True, ex=60):
            return
        try:
            if damaged:
                outcome = "dlq"
                new = {"event": DomainEvent(key, "invalid_envelope", {}).encode(),
                       "error_type": "InvalidEnvelope", "error_summary": "invalid envelope"}
            elif await self.client.exists(done):
                outcome, new = "duplicate", {}
            else:
                async with asyncio.timeout(50):
                    outcome, new = await _process(fields, handler, self.max_retries)
            dst = self.dlq_key if outcome == "dlq" else self.stream_key
            args = [item for pair in new.items() for item in pair]
            if await self.client.eval(_FINISH, 4, self.stream_key, lock, done, dst,
                                      owner, self.group, mid, outcome, self.maxlen, *args):
                self._record(outcome)
        except BaseException:
            await self.client.eval(_RELEASE, 1, lock, owner)
            raise

    async def consume_once(self, consumer_name, handler, count=10, block_ms=0):
        self._check()
        if not self._ready:
            await self.ensure_group()
        try:
            claimed = await self.client.xautoclaim(self.stream_key, self.group, consumer_name,
                                                   self.claim_idle_ms, self._cursor, count=count)
            self._cursor, rows = claimed[0], list(claimed[1])
            if len(rows) < count:
                wait = block_ms if block_ms > 0 and not rows else None
                fresh = await self.client.xreadgroup(self.group, consumer_name, {self.stream_key: ">"},
                                                     count=count-len(rows), block=wait)
                for _, entries in fresh or []:
                    rows.extend(entries)
        except ResponseError as exc:
            if "NOGROUP" in str(exc):
                self._ready = False
            raise
        for mid, fields in rows:
            await self._handle(mid, fields, handler)
        return len(rows)

    async def list_dlq(self, limit=50):
        self._check()
        return [_entry(mid, row) for mid, row in await self.client.xrevrange(self.dlq_key, count=limit)]

    async def replay_dlq(self, message_id):
        self._check()
        if not re.fullmatch(r"\d+-\d+", message_id):
            return False
        rows = await self.client.xrange(self.dlq_key, message_id, message_id, count=1)
        if not rows:
            return False
        event = DomainEvent(**json.loads(_fields(rows[0][1])["event"]))
        replayed = await self.client.eval(_REPLAY, 2, self.dlq_key, self.stream_key,
                                          message_id, self.maxlen, replace(event, attempt=0).encode())
        event_bus_metrics.published += int(replayed)
        return bool(replayed)

    async def close(self):
        if not self._closed:
            self._closed = True
            await self.client.aclose()


_backend: EventBusBackend | None = None
_worker: asyncio.Task | None = None


def get_event_bus() -> EventBusBackend:
    global _backend
    if _backend is None:
        _backend = RedisStreamEventBus(create_redis_client()) if settings.redis_url else InMemoryEventBus()
    return _backend


async def dispatch_event(event: DomainEvent):
    from app.db import repository

    payload = event.payload
    if event.event_type == "tool_audit":
        await repository.log_tool_audit(**payload, arguments=None, result_summary=None)
    elif event.event_type == "low_confidence":
        cid = payload["conversation_id"]
        question = await repository.get_user_message_text(cid, payload["message_id"])
        await repository.insert_low_confidence(cid, question, payload["source"],
                                               f"evidence_confidence={payload['confidence']:.3f}")
    elif event.event_type == "ticket_created":
        logger.info("ticket_created conv=%s", payload["conversation_id"])
    else:
        raise ValueError("unknown event type")


async def _consume(bus):
    worker = uuid4().hex
    while True:
        try:
            await bus.consume_once(worker, dispatch_event, block_ms=500)
        except Exception as exc:
            logger.warning("event_consumer_failed type=%s", type(exc).__name__)
            await asyncio.sleep(1)


async def init_event_bus():
    global _worker
    if settings.async_event_bus_enabled and _worker is None:
        bus = get_event_bus()
        await bus.ensure_group()
        _worker = asyncio.create_task(_consume(bus), name="event-consumer")


async def close_event_bus():
    global _worker, _backend
    if _worker:
        _worker.cancel()
        with suppress(asyncio.CancelledError):
            await _worker
        _worker = None
    if _backend:
        await _backend.close()
        _backend = None
