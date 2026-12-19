"""会话租约锁后端单元测试(app/core/locks.py)。

进程内锁保持旧版单进程非阻塞抢锁语义;Redis 锁在 Fake Async Redis 上验证
SET NX PX / Lua 续约 / Lua 防误删释放 / Watchdog 生命周期 / 客户端取消。
FakeRedis 只实现本模块用到的 redis.asyncio 子集,以单调时钟模拟 key 过期,
eval 按脚本文本精确匹配后执行等价语义——保证"防误删"等 Lua 原子性测试可信。
"""
import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest

from app.core.locks import (
    ConversationBusy,
    InMemoryConversationLock,
    RedisConversationLock,
    _RENEW_SCRIPT,
    _RELEASE_SCRIPT,
    _redact_redis_url,
    close_lock_backend,
    get_lock_backend,
    set_lock_backend_for_test,
)


@pytest.fixture(autouse=True)
def _reset_lock_backend():
    """每个测试后复位后端注册,避免跨测试泄漏(settings 的 monkeypatch 由 pytest 自动还原)。"""
    yield
    set_lock_backend_for_test(None)


class FakeRedis:
    """轻量 Fake Async Redis:实现本模块用到的子集,按单调时钟模拟 TTL 过期。

    - set(nx/px)/eval/ping/aclose 与 redis-py 同签名(redis.asyncio 语义);
    - eval 按脚本文本精确匹配 _RENEW_SCRIPT/_RELEASE_SCRIPT 执行等价语义,
      未知脚本直接炸响——防止实现静默改用其他 Lua 而测试仍绿;
    - calls 记录每次调用,供测试断言 Lua 的 KEYS/ARGV 参数(token 校验);
    - fail_next > 0 时 set 抛 ConnectionError 模拟 Redis 不可达;
    - force_expire 模拟 TTL 到期键被删除(防误删场景)。
    """

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float]] = {}  # key -> (token, 到期时刻)
        self.calls: list[tuple] = []
        self.fail_next = 0       # 之后 N 次 set 抛 ConnectionError
        self.eval_fail_next = 0  # 之后 N 次 eval 抛 ConnectionError(续约/释放共计数)
        self._closed = False

    @staticmethod
    def _now() -> float:
        return time.monotonic()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("client is closed")

    def _purge(self, key: str) -> None:
        entry = self._data.get(key)
        if entry is not None and entry[1] <= self._now():
            del self._data[key]

    def force_expire(self, key: str) -> None:
        self._data.pop(key, None)

    async def set(self, key, value, *, nx=False, px=None, **kwargs):
        self.calls.append(("set", key, value, nx, px))
        self._ensure_open()
        self._purge(key)
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ConnectionError("fake redis down")
        if nx and key in self._data:
            return None  # redis-py 语义:NX 失败返回 None
        self._data[key] = (value, self._now() + (px or 0) / 1000.0)
        return True

    async def get(self, key):
        self._purge(key)
        entry = self._data.get(key)
        return entry[0] if entry else None

    async def eval(self, script, numkeys, *keys_and_args):
        self.calls.append(("eval", script, numkeys, keys_and_args))
        self._ensure_open()
        if self.eval_fail_next > 0:
            self.eval_fail_next -= 1
            raise ConnectionError("fake redis down")
        key, token = keys_and_args[0], keys_and_args[1]
        self._purge(key)
        entry = self._data.get(key)
        if entry is None or entry[0] != token:
            return 0  # Lua:GET != ARGV[1] → 返回 0,不触碰任何状态
        if script == _RENEW_SCRIPT:
            ttl_ms = keys_and_args[2]
            self._data[key] = (token, self._now() + int(ttl_ms) / 1000.0)
            return 1
        if script == _RELEASE_SCRIPT:
            assert len(keys_and_args) == 2  # 释放脚本只有 KEYS[1] 与 ARGV[1]
            del self._data[key]
            return 1
        raise AssertionError(f"FakeRedis 收到未知 Lua 脚本: {script!r}")

    async def ping(self):
        self.calls.append(("ping",))
        self._ensure_open()
        return True

    async def aclose(self):
        self._closed = True


def _set_tokens(fake: FakeRedis, key: str) -> list[str]:
    return [c[2] for c in fake.calls if c[0] == "set" and c[1] == key]


def _release_calls(fake: FakeRedis) -> list[tuple]:
    return [c for c in fake.calls if c[0] == "eval" and c[1] == _RELEASE_SCRIPT]


def _watchdog_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks()
            if (t.get_name() or "").startswith("conv-lock-watchdog-")]


async def test_in_memory_mutex_raises_conversation_busy():
    lock = InMemoryConversationLock()
    async with lock.acquire(1):
        with pytest.raises(ConversationBusy):
            async with lock.acquire(1):
                pass  # pragma: no cover


async def test_in_memory_releases_on_exception():
    lock = InMemoryConversationLock()
    with pytest.raises(RuntimeError):
        async with lock.acquire(2):
            raise RuntimeError("业务异常")
    # 异常退出后锁已释放,可重新抢同一 cid
    async with lock.acquire(2):
        pass


async def test_redis_concurrent_acquire_exactly_one_wins():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    acquired, busy = [], []
    barrier = asyncio.Event()

    async def worker(name):
        await barrier.wait()
        try:
            async with lock.acquire(42):
                acquired.append(name)
                await asyncio.sleep(0.01)
        except ConversationBusy:
            busy.append(name)

    tasks = [asyncio.create_task(worker(n)) for n in ("a", "b")]
    barrier.set()  # 两个 worker 已挂在 barrier 上,同时放行
    await asyncio.gather(*tasks)
    assert len(acquired) == 1
    assert len(busy) == 1


async def test_redis_release_never_deletes_later_holders_lock():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    a_holds, b_holds, release_a, release_b = (asyncio.Event() for _ in range(4))

    async def holder_a():
        async with lock.acquire(1):
            fake.force_expire("t:1")  # 模拟 A 的租约 TTL 到期,键已被 Redis 删除
            a_holds.set()
            await release_a.wait()    # 等 B 抢到并持锁后才退出
        return _set_tokens(fake, "t:1")[0]

    async def holder_b():
        await a_holds.wait()
        async with lock.acquire(1):
            b_holds.set()
            await release_b.wait()
        return _set_tokens(fake, "t:1")[-1]

    task_a = asyncio.create_task(holder_a())
    task_b = asyncio.create_task(holder_b())
    await b_holds.wait()                       # B 已持锁
    token_b = _set_tokens(fake, "t:1")[-1]
    release_a.set()                            # A 退出,触发释放 Lua
    token_a = await task_a
    assert token_a != token_b
    assert await fake.get("t:1") == token_b    # A 的释放绝没删掉 B 的锁
    releases = _release_calls(fake)
    assert releases[-1][3] == ("t:1", token_a)  # A 释放校验的是自己的 token
    release_b.set()
    await task_b
    assert await fake.get("t:1") is None       # B 正常释放后键删除


async def test_redis_watchdog_renews_and_no_task_leaks():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.3, renew_interval_seconds=0.1,
                                 key_prefix="t:")
    async with lock.acquire(7):
        await asyncio.sleep(0.55)              # 远超 TTL(0.3s),锁活着全靠续约
        renewals = [c for c in fake.calls if c[0] == "eval" and c[1] == _RENEW_SCRIPT]
        assert len(renewals) >= 3              # 持续触发续约
        assert await fake.get("t:7") is not None   # 从未断租
    assert await fake.get("t:7") is None       # 正常退出即释放
    await asyncio.sleep(0)                     # 走一轮事件循环,收尾回调
    assert _watchdog_tasks() == []             # Watchdog 已停止,无后台任务泄漏


async def test_redis_cancellation_stops_watchdog_and_releases():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")

    async def hold_forever():
        async with lock.acquire(9):
            await asyncio.Event().wait()       # 挂起直到被取消

    holder = asyncio.create_task(hold_forever())
    await asyncio.sleep(0.05)                  # 确保已抢到锁并启动 Watchdog
    assert await fake.get("t:9") is not None
    assert _watchdog_tasks() != []             # Watchdog 确实在跑
    holder.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holder
    assert await fake.get("t:9") is None       # finally 已安全释放锁
    assert _watchdog_tasks() == []             # Watchdog 已干净取消,无泄漏
    async with lock.acquire(9):                # 后来者可以正常抢锁
        pass


async def test_redis_watchdog_recovers_after_transient_failure():
    fake = FakeRedis()
    fake.eval_fail_next = 2        # 前两次续约遇瞬态网络错误,之后恢复
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.1,
                                 key_prefix="t:")
    async with lock.acquire(8):
        await asyncio.sleep(0.55)  # 若首次失败即永久停止,锁在 0.5s 时已过期
        assert await fake.get("t:8") is not None   # 失败后恢复续约,租约未断
    assert await fake.get("t:8") is None           # 退出照常释放
    assert _watchdog_tasks() == []                 # 恢复续约的 Watchdog 也干净收尾


async def test_redis_different_cids_do_not_block_each_other():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    acquired = []
    barrier = asyncio.Event()

    async def worker(cid):
        await barrier.wait()
        async with lock.acquire(cid):
            acquired.append(cid)
            await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(worker(c)) for c in (1, 2)]
    barrier.set()
    await asyncio.gather(*tasks)
    assert sorted(acquired) == [1, 2]


async def test_redis_acquire_failure_propagates_without_watchdog_leak():
    fake = FakeRedis()
    fake.fail_next = 1                         # 首次 SET 模拟 Redis 不可达
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    with pytest.raises(ConnectionError):
        async with lock.acquire(5):
            pass  # pragma: no cover
    assert _watchdog_tasks() == []             # 抢锁失败绝不能残留 Watchdog
    async with lock.acquire(5):                # 网络恢复后可正常抢锁
        pass


async def test_redis_acquire_after_close_raises():
    fake = FakeRedis()
    lock = RedisConversationLock(fake, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    await lock.close()
    with pytest.raises((ConnectionError, RuntimeError)):  # 显式失败,绝不静默成功
        async with lock.acquire(6):
            pass  # pragma: no cover


class NaiveClient:
    """无任何关闭语义的假客户端:模拟 redis-py 8 的真实行为——aclose 之后
    客户端仍会静默重建连接继续服务,没有任何 closed 状态可依赖。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.aclosed = False

    async def set(self, key, value, *, nx=False, px=None, **kwargs):
        self.calls.append(("set", key, value))
        return True

    async def eval(self, script, numkeys, *keys_and_args):
        self.calls.append(("eval", script, keys_and_args))
        return 1

    async def ping(self):
        self.calls.append(("ping",))
        return True

    async def aclose(self):
        self.aclosed = True


async def test_redis_closed_backend_contract_does_not_rely_on_client():
    """关闭契约必须由 RedisConversationLock 自身保证:若类不自拒,底层 redis-py 8
    客户端 aclose 之后仍会静默重连,acquire 将假装成功。"""
    client = NaiveClient()
    lock = RedisConversationLock(client, ttl_seconds=0.5, renew_interval_seconds=0.2,
                                 key_prefix="t:")
    await lock.close()
    assert client.aclosed
    with pytest.raises(RuntimeError):        # 显式失败,而非靠客户端报错
        async with lock.acquire(6):
            pass  # pragma: no cover
    assert client.calls == []                # 关闭后再也不碰客户端(不重连)
    assert await lock.ping() is False        # ping 同样显式失败,而非静默重连


def test_redis_rejects_renew_interval_over_half_ttl():
    fake = FakeRedis()
    # 边界:等于 TTL 一半允许,超过即拒绝(给续约留下至少一个周期的余量)
    RedisConversationLock(fake, ttl_seconds=5.0, renew_interval_seconds=2.5,
                          key_prefix="t:")
    with pytest.raises(ValueError):
        RedisConversationLock(fake, ttl_seconds=5.0, renew_interval_seconds=2.6,
                              key_prefix="t:")
    with pytest.raises(ValueError):
        RedisConversationLock(fake, ttl_seconds=5.0, renew_interval_seconds=5.0,
                              key_prefix="t:")


def test_redact_redis_url_hides_credentials():
    assert _redact_redis_url("redis://alice:s3cret@127.0.0.1:16379/0") == \
        "redis://127.0.0.1:16379/0"
    redacted = _redact_redis_url("rediss://:pass@example.com:6380/2?ssl_cert_reqs=none")
    assert redacted == "rediss://example.com:6380/2"
    assert "pass" not in redacted and "ssl_cert_reqs" not in redacted


async def test_get_lock_backend_defaults_to_in_memory_without_redis_url(monkeypatch):
    monkeypatch.setattr("app.config.settings.redis_url", "")
    set_lock_backend_for_test(None)
    backend = get_lock_backend()
    try:
        assert isinstance(backend, InMemoryConversationLock)
    finally:
        await backend.close()
        set_lock_backend_for_test(None)


async def test_get_lock_backend_uses_redis_when_configured(monkeypatch):
    monkeypatch.setattr("app.config.settings.redis_url", "redis://127.0.0.1:16379/0")
    set_lock_backend_for_test(None)
    backend = get_lock_backend()
    try:
        assert isinstance(backend, RedisConversationLock)
    finally:
        # from_url 惰性建连,这里不会真连 127.0.0.1:16379;close 清理客户端
        await backend.close()
        set_lock_backend_for_test(None)


async def test_close_lock_backend_resets_to_lazy_init(monkeypatch):
    monkeypatch.setattr("app.config.settings.redis_url", "")
    set_lock_backend_for_test(None)
    first = get_lock_backend()
    await close_lock_backend()
    second = get_lock_backend()
    assert first is not second          # close 后注册复位,下次取用重新初始化
    await close_lock_backend()


async def test_runtime_guard_delegates_to_lock_backend():
    """runtime._conversation_guard 必须走后端,不再硬编码 _active_conversations 集合。"""
    from app.graph import runtime

    class RecordingBackend:
        """记录 acquire 调用并按互斥语义工作——证明 guard 确实委托给了后端。"""

        def __init__(self) -> None:
            self.held: list[int] = []
            self.acquires = 0

        @asynccontextmanager
        async def acquire(self, cid):
            self.acquires += 1
            if cid in self.held:
                raise ConversationBusy(cid)
            self.held.append(cid)
            try:
                yield
            finally:
                self.held.remove(cid)

        async def ping(self):
            return True

        async def close(self):
            pass

    backend = RecordingBackend()
    set_lock_backend_for_test(backend)
    try:
        async with runtime._conversation_guard(3):
            assert backend.held == [3]                 # 后端收到了 acquire
            with pytest.raises(ConversationBusy):       # 同 cid 重入被拒
                async with runtime._conversation_guard(3):
                    pass  # pragma: no cover
        assert backend.held == []                      # 退出即释放
        async with runtime._conversation_guard(3):     # 之后可再抢
            pass
        assert backend.acquires == 3
        # 异常同一性:API 层的 runtime.ConversationBusy 与 locks 的是同一个类
        assert runtime.ConversationBusy is ConversationBusy
    finally:
        set_lock_backend_for_test(None)


class _PingOnlyBackend:
    """只供 readyz 测试:ping 恒 True,其余方法占位。"""

    @asynccontextmanager
    async def acquire(self, cid):
        yield

    async def ping(self):
        return True

    async def close(self):
        pass


@pytest.fixture
def offline_database(monkeypatch):
    engine = Mock()
    engine.connect.side_effect = ConnectionError("offline readiness probe")
    monkeypatch.setattr("app.db.base.engine", engine)
    return engine


async def test_readyz_checks_unchanged_without_redis_url(monkeypatch, offline_database):
    """redis_url 为空时,/readyz 的 checks 结构保持原样(不出现 redis 键)。"""
    from app.main import app, readyz
    monkeypatch.setattr("app.config.settings.redis_url", "")
    app.state.graph_ready = True
    app.state.knowledge_ready = True
    response = await readyz()
    offline_database.connect.assert_called_once()
    checks = json.loads(response.body)["checks"]
    assert "redis" not in checks
    assert set(checks) == {"graph", "knowledge", "database"}


async def test_readyz_reports_redis_when_configured(monkeypatch, offline_database):
    """redis_url 非空时,checks 增加 redis 健康检查(ping 后端,不发模型请求)。"""
    from app.main import app, readyz
    monkeypatch.setattr("app.config.settings.redis_url", "redis://127.0.0.1:16379/0")
    set_lock_backend_for_test(_PingOnlyBackend())
    app.state.graph_ready = True
    app.state.knowledge_ready = True
    response = await readyz()
    checks = json.loads(response.body)["checks"]
    assert "redis" in checks
    assert checks["redis"] is True
    assert checks["database"] is False
    offline_database.connect.assert_called_once()


async def test_lifespan_initializes_and_closes_lock_backend(monkeypatch):
    """lifespan 启动时初始化锁后端,退出时关闭并复位注册。"""
    from app.main import app, lifespan

    async def noop(*args, **kwargs):
        pass

    async def warmup_boom():
        raise RuntimeError("milvus 不可达,预热应被容错")

    monkeypatch.setattr("app.config.settings.redis_url", "")
    monkeypatch.setattr("app.core.retrieval.warmup_knowledge", warmup_boom)
    monkeypatch.setattr("app.tools.registry.scan_builtin", lambda: None)
    monkeypatch.setattr("app.graph.runtime.init_graph", noop)
    monkeypatch.setattr("app.graph.runtime.close_graph", noop)
    monkeypatch.setattr("app.core.summarizer.close_background_tasks", noop)
    monkeypatch.setattr("app.core.embeddings.close_client", noop)
    monkeypatch.setattr("app.core.rerank.close_client", noop)

    set_lock_backend_for_test(None)
    async with lifespan(app):
        backend = get_lock_backend()
        assert isinstance(backend, InMemoryConversationLock)  # 启动即初始化
    # 退出后 close 必须复位注册:再次取用得到新实例(而非已关闭的旧实例)。
    # 若 lifespan 忘了 close,这里拿到的仍是同一实例,断言即红。
    assert get_lock_backend() is not backend


@pytest.mark.skipif(not os.environ.get("MEWHELP_REDIS_TEST_URL"),
                    reason="未设 MEWHELP_REDIS_TEST_URL,跳过真实 Redis 集成测试")
async def test_real_redis_integration_opt_in():
    """可选真实 Redis 集成:验证 SET NX PX 与两条 Lua 脚本在真实 redis-server 上的语义。

    跑法(需本机有 Redis,如 docker compose up -d redis):
      MEWHELP_REDIS_TEST_URL=redis://127.0.0.1:16379/0 uv run ... pytest \
          tests/core/test_conversation_lock.py::test_real_redis_integration_opt_in -v
    """
    from redis.asyncio import Redis
    client = Redis.from_url(os.environ["MEWHELP_REDIS_TEST_URL"], decode_responses=True)
    lock = RedisConversationLock(client, ttl_seconds=5.0, renew_interval_seconds=2.0,
                                 key_prefix="ecomcare:test:")
    try:
        assert await client.ping()
        async with lock.acquire(12345):
            with pytest.raises(ConversationBusy):   # 真 Redis 上 NX 互斥
                async with lock.acquire(12345):
                    pass  # pragma: no cover
            assert await client.get("ecomcare:test:12345") is not None
        assert await client.get("ecomcare:test:12345") is None  # Lua 释放真删了键
        await lock.close()                          # 关闭契约在真客户端上同样成立
        with pytest.raises(RuntimeError):
            async with lock.acquire(12345):
                pass  # pragma: no cover
    finally:
        await client.aclose()
