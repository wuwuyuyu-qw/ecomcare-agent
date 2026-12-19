import asyncio
from unittest.mock import AsyncMock

import pytest
from fakeredis.aioredis import FakeRedis
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError

from app.config import settings
from app.core import rate_limit as rl
from app.core.auth import Principal, require_principal


@pytest.mark.parametrize("redis", [False, True])
async def test_sliding_window(redis):
    now = 59.75
    if redis:
        backend = rl.RedisSlidingWindowRateLimiter(FakeRedis(), clock=lambda: now)
    else:
        backend = rl.InMemorySlidingWindowRateLimiter(clock=lambda: now)

    async def check():
        return await backend.check("user:alice", 2, 60)

    try:
        assert await check() == rl.RateLimitDecision(True, 2, 1, 0, "user:alice")
        now = 59.875
        assert (await check()).remaining == 0
        now = 60.0  # 跨过整分钟不能再放一批。
        assert await check() == rl.RateLimitDecision(False, 2, 0, 59750, "user:alice")
        assert (await backend.check("user:bob", 2, 60)).allowed
        now = 119.75
        assert await check() == rl.RateLimitDecision(True, 2, 0, 0, "user:alice")
        assert (await check()).retry_after_ms == 125
        now = 119.875
        assert (await check()).allowed
    finally:
        await backend.close()


async def test_same_millisecond_across_workers():
    client = FakeRedis()
    workers = [rl.RedisSlidingWindowRateLimiter(client, clock=lambda: 123.0) for _ in range(2)]
    try:
        results = await asyncio.gather(*(w.check("global", 2, 60) for w in workers))
        assert sorted(d.remaining for d in results) == [0, 1]
        assert all(d.allowed for d in results)
        assert not (await workers[0].check("global", 2, 60)).allowed
        assert 0 < await client.pttl("ecomcare:rl:global") <= 60000
    finally:
        await asyncio.gather(*(w.close() for w in workers))
    with pytest.raises(RuntimeError):
        await workers[0].check("global", 2, 60)


@pytest.mark.parametrize("fail_open", [True, False])
@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
async def test_redis_outage(fail_open, error):
    client = AsyncMock()
    client.eval.side_effect = error("offline")
    backend = rl.RedisSlidingWindowRateLimiter(client, fail_open=fail_open)
    decision = await backend.check("global", 5, 60)
    assert decision.allowed is fail_open
    assert decision.retry_after_ms == (0 if fail_open else 1000)
    await backend.close()


def test_api_enforces_user_then_global_before_runtime(monkeypatch):
    from app.api import actions, agent, chat

    app = FastAPI()
    app.include_router(agent.router)
    app.include_router(chat.router)
    app.include_router(actions.router)
    user = "alice"
    app.dependency_overrides[require_principal] = lambda: Principal(user, "customer", "test")
    run = AsyncMock(return_value={"conversation_id": 1, "state": {"answer": "ok"}})
    monkeypatch.setattr(agent.runtime, "run_turn", run)
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "rate_limit_user_rpm", 1)
    monkeypatch.setattr(settings, "rate_limit_global_rpm", 2)
    monkeypatch.setattr(settings, "rate_limit_window_seconds", 60)
    rl.set_rate_limiter_for_test(rl.InMemorySlidingWindowRateLimiter(clock=lambda: 0))
    try:
        with TestClient(app) as client:
            def post():
                return client.post("/api/agent", json={"message": "查询"})

            assert post().status_code == 200
            response = post()
            assert response.status_code == 429
            assert response.json()["detail"] == "请求过于频繁，请稍后重试"
            assert response.headers["Retry-After"] == "60"
            assert response.headers["X-RateLimit-Remaining"] == "0"
            assert response.headers["X-RateLimit-Limit"] == "1"
            assert client.post("/api/chat", json={"message": "查询"}).status_code == 429
            resume = {"conversation_id": 1, "order_id": "O-1"}
            assert client.post("/api/actions/resume", json=resume).status_code == 429
            user = "bob"
            assert post().status_code == 200
            user = "carol"
            response = post()
            assert response.status_code == 429
            assert response.headers["X-RateLimit-Limit"] == "2"
            assert run.await_count == 2
            monkeypatch.setattr(settings, "rate_limit_enabled", False)
            assert post().status_code == 200
            assert run.await_count == 3
    finally:
        rl.set_rate_limiter_for_test(None)
