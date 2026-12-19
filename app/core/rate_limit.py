"""按用户和全局分别计数的滑动窗口限流。"""
import logging
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from fastapi import Depends, HTTPException
from redis.exceptions import RedisError

from app.config import settings
from app.core.auth import Principal, require_principal
from app.core.redis_client import _redact_redis_url, create_redis_client

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_ms: int
    scope: str


class RateLimiterBackend(Protocol):
    async def check(self, scope_key: str, limit: int, window_seconds: int) -> RateLimitDecision: ...
    async def close(self) -> None: ...


class InMemorySlidingWindowRateLimiter:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._windows: OrderedDict[str, deque[float]] = OrderedDict()
        self._max_window = 0

    async def check(self, scope_key: str, limit: int, window_seconds: int) -> RateLimitDecision:
        # 整段没有 await。按最后放行时间排序，顺便回收不再访问的用户。
        now = self._clock()
        self._max_window = max(self._max_window, window_seconds)
        while self._windows and next(iter(self._windows.values()))[-1] <= now - self._max_window:
            self._windows.popitem(last=False)
        times = self._windows.setdefault(scope_key, deque())
        while times and times[0] <= now - window_seconds:
            times.popleft()
        if len(times) >= limit:
            retry = max(1, math.ceil((times[0] + window_seconds - now) * 1000))
            return RateLimitDecision(False, limit, 0, retry, scope_key)
        times.append(now)
        self._windows.move_to_end(scope_key)
        return RateLimitDecision(True, limit, limit - len(times), 0, scope_key)

    async def close(self) -> None:
        self._windows.clear()


_CHECK = """
local now, window, limit = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - window)
local count = redis.call('ZCARD', KEYS[1])
if count >= limit then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    return {0, 0, math.max(1, tonumber(oldest[2]) + window - now)}
end
redis.call('ZADD', KEYS[1], now, ARGV[4])
redis.call('PEXPIRE', KEYS[1], window)
return {1, limit - count - 1, 0}
"""


class RedisSlidingWindowRateLimiter:
    def __init__(self, client, *, key_prefix: str = "ecomcare:rl:", fail_open: bool = True,
                 clock: Callable[[], float] = time.time):
        self._client = client
        self._prefix = key_prefix
        self._fail_open = fail_open
        self._clock = clock
        self._closed = False

    async def check(self, scope_key: str, limit: int, window_seconds: int) -> RateLimitDecision:
        if self._closed:
            raise RuntimeError("限流后端已关闭")
        now = int(self._clock() * 1000)
        try:
            allowed, remaining, retry = await self._client.eval(
                _CHECK, 1, self._prefix + scope_key, now, window_seconds * 1000,
                limit, f"{now}:{uuid4().hex}")
        except (RedisError, OSError) as exc:
            logger.warning("Redis 限流失败 (%s) fail_open=%s", type(exc).__name__, self._fail_open)
            return RateLimitDecision(self._fail_open, limit, 0, 0 if self._fail_open else 1000, scope_key)
        return RateLimitDecision(bool(allowed), limit, remaining, retry, scope_key)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()


_backend: RateLimiterBackend | None = None


def init_rate_limiter() -> None:
    global _backend
    if _backend is not None or not settings.rate_limit_enabled:
        return
    if settings.redis_url:
        _backend = RedisSlidingWindowRateLimiter(
            create_redis_client(), key_prefix=settings.rate_limit_key_prefix,
            fail_open=settings.rate_limit_fail_open)
        logger.info("Redis 限流已启用 %s", _redact_redis_url(settings.redis_url))
    else:
        _backend = InMemorySlidingWindowRateLimiter()


def get_rate_limiter() -> RateLimiterBackend:
    if _backend is None:
        init_rate_limiter()
    if _backend is None:
        raise RuntimeError("限流未开启")
    return _backend


async def close_rate_limiter() -> None:
    global _backend
    backend, _backend = _backend, None
    if backend is not None:
        try:
            await backend.close()
        except Exception as exc:
            logger.warning("关闭限流后端失败 (%s)", type(exc).__name__)


def set_rate_limiter_for_test(backend: RateLimiterBackend | None) -> None:
    global _backend
    _backend = backend


decision_counts = {scope: dict(allowed=0, rejected=0) for scope in ("user", "global")}


async def enforce_rate_limit(principal: Principal = Depends(require_principal)) -> None:
    if not settings.rate_limit_enabled:
        return
    backend = get_rate_limiter()
    for key, limit in ((f"user:{principal.user_id}", settings.rate_limit_user_rpm),
                       ("global", settings.rate_limit_global_rpm)):
        decision = await backend.check(key, limit, settings.rate_limit_window_seconds)
        scope = "global" if key == "global" else "user"
        decision_counts[scope]["allowed" if decision.allowed else "rejected"] += 1
        if not decision.allowed:
            raise HTTPException(
                status_code=429, detail="请求过于频繁，请稍后重试",
                headers={
                    "Retry-After": str(max(1, math.ceil(decision.retry_after_ms / 1000))),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
