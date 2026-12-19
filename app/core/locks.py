"""可插拔会话租约锁:进程内锁(单机/离线默认)与 Redis 分布式租约锁(多 Worker)。

同一个会话(cid)同一时刻只允许一个 turn 执行:
- InMemoryConversationLock 复刻旧版 _active_conversations 的非阻塞抢锁语义;
- RedisConversationLock 用 SET NX PX 抢锁,后台 Watchdog 以 Lua 脚本原子续约,
  释放同样走 Lua(校验 Owner Token),锁过期/易主后绝不误删他人之锁。

Redis 客户端必须由调用方注入(生产用 redis.asyncio),模块导入本身不依赖 redis,
离线环境(redis_url 为空)完全不需要该依赖。
"""
import asyncio
import logging
import uuid
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from collections.abc import AsyncIterator
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

from app.config import settings
from app.core.execution import finish_cancellation

logger = logging.getLogger(__name__)

# 续约:只有持有者本人(ARGV[1]=token)才能 PEXPIRE 延长租约,否则返回 0。
_RENEW_SCRIPT = ('if redis.call("GET", KEYS[1]) == ARGV[1] then '
                 'return redis.call("PEXPIRE", KEYS[1], ARGV[2]) else return 0 end')
# 释放:校验 token 后才 DEL,租约过期被他人抢走后绝不误删他人之锁。
_RELEASE_SCRIPT = ('if redis.call("GET", KEYS[1]) == ARGV[1] then '
                   'return redis.call("DEL", KEYS[1]) else return 0 end')


class ConversationBusy(Exception):
    """同一会话已有执行中的 turn 持有锁。"""


class ConversationLockBackend(Protocol):
    """会话锁后端的统一抽象:acquire 返回异步上下文管理器,进则持锁、出则释放。"""

    def acquire(self, cid: int) -> AbstractAsyncContextManager[None]:
        """抢锁,失败立即抛 ConversationBusy;成功返回持有租约的上下文管理器。"""

    async def ping(self) -> bool:
        """健康检查:后端可用返回 True。"""

    async def close(self) -> None:
        """释放后端持有的连接等资源,幂等。"""


class InMemoryConversationLock:
    """进程内非阻塞锁,与旧版 _active_conversations 语义逐行为一致。"""

    def __init__(self) -> None:
        self._held: set[int] = set()

    @asynccontextmanager
    async def acquire(self, cid: int) -> AsyncIterator[None]:
        # 检查与登记之间没有 await 间隙,单事件循环内原子。
        if cid in self._held:
            raise ConversationBusy(cid)
        self._held.add(cid)
        try:
            yield
        finally:
            self._held.discard(cid)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        self._held.clear()


class RedisConversationLock:
    """Redis 分布式租约锁:SET NX PX 抢锁,后台 Watchdog 用 Lua 原子续约,Lua 校验 token 释放。

    client 必须是异步 Redis 客户端(生产注入 redis.asyncio.Redis,测试注入 Fake),
    本模块因此不依赖 redis 包的导入——离线环境零成本。
    """

    def __init__(self, client, *, ttl_seconds: float,
                 renew_interval_seconds: float, key_prefix: str) -> None:
        if not 0 < renew_interval_seconds <= ttl_seconds / 2:
            raise ValueError(
                f"续约间隔 {renew_interval_seconds}s 必须大于 0 且不超过 TTL {ttl_seconds}s 的一半,"
                "否则租约会在两次续约之间过期,持锁期间可能被第二个 Worker 抢走")
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._ttl_ms = int(ttl_seconds * 1000)
        self._renew_interval_seconds = renew_interval_seconds
        self._key_prefix = key_prefix
        self._closed = False

    def _key(self, cid: int) -> str:
        return f"{self._key_prefix}{cid}"

    @asynccontextmanager
    async def acquire(self, cid: int) -> AsyncIterator[None]:
        if self._closed:
            # redis-py 8 的 aclose 之后客户端仍会静默重连,关闭契约必须由本类保证。
            raise RuntimeError("会话锁后端已关闭")
        key = self._key(cid)
        token = uuid.uuid4().hex
        # SET key token NX PX ttl_ms:原子抢锁,失败立即返回 None。
        acquired = await self._client.set(key, token, nx=True, px=self._ttl_ms)
        if not acquired:
            raise ConversationBusy(cid)
        watchdog = asyncio.create_task(self._renew_loop(key, token),
                                       name=f"conv-lock-watchdog-{cid}")
        try:
            yield
        finally:
            # 先取消并等待 Watchdog 收尾(屏蔽其 CancelledError),再释放锁。
            watchdog.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog
            # 释放走 finish_cancellation(anyio shield 语义):外层任务已被取消时
            # 释放仍被保护执行完;内部 asyncio.timeout 限定 2s 有界清理。
            # 只捕获 Exception(TimeoutError/网络错误)记日志,绝不吞 CancelledError。
            try:
                await finish_cancellation(self._release_with_timeout(key, token))
            except Exception:
                logger.warning("释放会话锁失败,等待 TTL 自动过期 key=%s", key, exc_info=True)

    async def _release_with_timeout(self, key: str, token: str) -> None:
        async with asyncio.timeout(2.0):
            await self._release(key, token)

    async def _renew_loop(self, key: str, token: str) -> None:
        """Watchdog:周期性地用 Lua 原子续约。

        瞬态网络错误容忍连续 2 次(记 warning 后下一周期重试,成功清零);
        连续失败 3 次或 Lua 返回 0(租约已过期/易主)才停止。
        """
        consecutive_failures = 0
        while True:
            await asyncio.sleep(self._renew_interval_seconds)
            try:
                renewed = await self._client.eval(
                    _RENEW_SCRIPT, 1, key, token, str(self._ttl_ms))
            except asyncio.CancelledError:
                raise
            except Exception:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    logger.warning("会话锁续约连续失败 %d 次,停止续约(租约将按 TTL 自动过期) key=%s",
                                   consecutive_failures, key, exc_info=True)
                    return
                logger.warning("会话锁续约暂时失败(%d/3),下一周期重试 key=%s",
                               consecutive_failures, key, exc_info=True)
                continue
            if not renewed:
                logger.warning("会话锁续约失败:租约已过期或易主,停止续约 key=%s", key)
                return
            consecutive_failures = 0

    async def _release(self, key: str, token: str) -> None:
        deleted = await self._client.eval(_RELEASE_SCRIPT, 1, key, token)
        if not deleted:
            # 锁已过期/易主:Watchdog 已就同一事实告警过,这里只记 debug 避免重复噪声。
            logger.debug("释放会话锁未删键(租约已过期或易主) key=%s", key)

    async def ping(self) -> bool:
        if self._closed:
            return False
        try:
            return bool(await self._client.ping())
        except Exception:
            logger.warning("Redis 锁后端 ping 失败", exc_info=True)
            return False

    async def close(self) -> None:
        self._closed = True
        await self._client.aclose()


_backend: ConversationLockBackend | None = None


def _redact_redis_url(url: str) -> str:
    """日志用脱敏:去掉 userinfo/password/query,只保留 scheme://host:port/path。"""
    try:
        parts = urlsplit(url)
        netloc = parts.hostname or ""
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except ValueError:
        return "<unparseable-redis-url>"


def init_lock_backend() -> None:
    """按配置创建会话锁后端:redis_url 非空走 Redis 分布式锁,否则进程内锁。幂等。"""
    global _backend
    if _backend is not None:
        return
    if settings.redis_url:
        from redis.asyncio import Redis  # 惰性导入:离线环境(redis_url 为空)不触碰 redis 包
        client = Redis.from_url(settings.redis_url, decode_responses=True,
                                socket_connect_timeout=2.0, socket_timeout=3.0)
        _backend = RedisConversationLock(
            client,
            ttl_seconds=settings.conversation_lock_ttl_seconds,
            renew_interval_seconds=settings.conversation_lock_renew_interval_seconds,
            key_prefix=settings.conversation_lock_key_prefix,
        )
        # 严禁明文打印密码,日志只输出脱敏地址。
        logger.info("会话锁后端=Redis(%s) ttl=%.1fs renew=%.1fs",
                    _redact_redis_url(settings.redis_url),
                    settings.conversation_lock_ttl_seconds,
                    settings.conversation_lock_renew_interval_seconds)
    else:
        _backend = InMemoryConversationLock()
        logger.info("会话锁后端=进程内内存锁(redis_url 为空)")


def get_lock_backend() -> ConversationLockBackend:
    """取当前后端;未初始化时按配置惰性初始化(脚本/测试不经 lifespan 也安全)。"""
    if _backend is None:
        init_lock_backend()
    assert _backend is not None
    return _backend


async def close_lock_backend() -> None:
    """关闭并复位后端;幂等,异常只记日志——关闭钩子里任何失败都不该炸掉启动器。"""
    global _backend
    backend, _backend = _backend, None
    if backend is not None:
        try:
            await backend.close()
        except Exception:
            logger.warning("关闭会话锁后端失败", exc_info=True)


def set_lock_backend_for_test(backend: ConversationLockBackend | None) -> None:
    """测试注入/复位后端;None 表示复位为惰性初始化。"""
    global _backend
    _backend = backend
