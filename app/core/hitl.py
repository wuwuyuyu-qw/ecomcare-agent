"""Server-owned ticket authorization. Never pass these credentials to the model."""
import heapq
import json
import logging
import secrets
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Protocol

from app.config import settings
from app.core.redis_client import create_redis_client

logger = logging.getLogger(__name__)


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_action_digest(tool_name: str, user_id: str, conversation_id: int, args: dict) -> str:
    return sha256(_json([tool_name, user_id, conversation_id, args]).encode()).hexdigest()


def compute_idempotency_key(task_id: str, tool_call_id: str, action_digest: str) -> str:
    return sha256(_json([task_id, tool_call_id, action_digest]).encode()).hexdigest()


class InvalidConfirmationToken(ValueError):
    pass


@dataclass(frozen=True)
class ConfirmationRecord:
    user_id: str
    conversation_id: int
    action_digest: str
    idempotency_key: str


class ConfirmationTokenStore(Protocol):
    async def issue(self, record: ConfirmationRecord, ttl_seconds: int) -> str: ...
    async def consume(self, token: str, *, user_id: str, conversation_id: int,
                      action_digest: str) -> ConfirmationRecord: ...
    async def revoke(self, token: str, *, user_id: str, conversation_id: int) -> None: ...
    async def close(self) -> None: ...


class InMemoryConfirmationStore:
    def __init__(self):
        self._records: dict[str, ConfirmationRecord] = {}
        self._expiries: list[tuple[float, str]] = []
        self._closed = False

    def _prune(self):
        if self._closed:
            raise RuntimeError("确认存储已关闭")
        now = time.monotonic()
        while self._expiries and self._expiries[0][0] <= now:
            _, token = heapq.heappop(self._expiries)
            self._records.pop(token, None)

    async def issue(self, record, ttl_seconds):
        self._prune()
        token = secrets.token_urlsafe(24)
        self._records[token] = record
        heapq.heappush(self._expiries, (time.monotonic() + ttl_seconds, token))
        return token

    async def consume(self, token, *, user_id, conversation_id, action_digest):
        self._prune()
        record = self._records.get(token)
        if (not record or record.user_id != user_id or record.conversation_id != conversation_id
                or record.action_digest != action_digest):
            raise InvalidConfirmationToken("确认无效或已过期")
        return self._records.pop(token)

    async def revoke(self, token, *, user_id, conversation_id):
        self._prune()
        record = self._records.get(token)
        if record and record.user_id == user_id and record.conversation_id == conversation_id:
            del self._records[token]

    async def close(self):
        self._closed = True
        self._records.clear()
        self._expiries.clear()


# Match complete, newline-delimited fields before deleting. JSON escapes embedded newlines.
_TAKE = """
local value = redis.call('GET', KEYS[1])
if not value or string.sub(value, 1, #ARGV[1]) ~= ARGV[1] then return false end
redis.call('DEL', KEYS[1])
return string.match(value, '[^\\n]+$')
"""


def _owner(uid, cid):
    return _json([uid, cid]) + "\n"


class RedisConfirmationStore:
    def __init__(self, client, *, key_prefix=None):
        self._client = client
        self._prefix = settings.hitl_token_key_prefix if key_prefix is None else key_prefix
        self._closed = False

    def _key(self, token):
        if self._closed:
            raise RuntimeError("确认存储已关闭")
        return self._prefix + sha256(token.encode()).hexdigest()

    async def issue(self, record, ttl_seconds):
        token = secrets.token_urlsafe(24)
        value = (_owner(record.user_id, record.conversation_id)
                 + _json(record.action_digest) + "\n" + _json(asdict(record)))
        if not await self._client.set(self._key(token), value, ex=ttl_seconds, nx=True):
            raise RuntimeError("签发确认令牌失败")
        return token

    async def consume(self, token, *, user_id, conversation_id, action_digest):
        binding = _owner(user_id, conversation_id) + _json(action_digest) + "\n"
        raw = await self._client.eval(_TAKE, 1, self._key(token), binding)
        if not raw:
            raise InvalidConfirmationToken("确认无效或已过期")
        return ConfirmationRecord(**json.loads(raw))

    async def revoke(self, token, *, user_id, conversation_id):
        await self._client.eval(_TAKE, 1, self._key(token), _owner(user_id, conversation_id))

    async def close(self):
        if not self._closed:
            self._closed = True
            await self._client.aclose()


_store: ConfirmationTokenStore | None = None


def init_confirmation_store():
    global _store
    if settings.hitl_ticket_write_enabled and _store is None:
        _store = (RedisConfirmationStore(create_redis_client()) if settings.redis_url
                  else InMemoryConfirmationStore())


def get_confirmation_store() -> ConfirmationTokenStore:
    init_confirmation_store()
    if _store is None or not settings.hitl_ticket_write_enabled:
        raise RuntimeError("建单未开启")
    return _store


async def close_confirmation_store():
    global _store
    store, _store = _store, None
    if store:
        try:
            await store.close()
        except Exception:
            logger.warning("关闭确认存储失败")


@dataclass(frozen=True)
class WriteExecution:
    user_id: str
    idempotency_key: str
    action_digest: str


_write: ContextVar[WriteExecution | None] = ContextVar("ticket_write", default=None)


@contextmanager
def bind_write_execution(user_id, idempotency_key, action_digest):
    token = _write.set(WriteExecution(user_id, idempotency_key, action_digest))
    try:
        yield
    finally:
        _write.reset(token)


def current_write_execution():
    return _write.get()
