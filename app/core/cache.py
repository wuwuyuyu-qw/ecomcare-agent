"""Embedding 和知识库检索共享的异步缓存。"""
import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from types import SimpleNamespace
from typing import Any, Protocol

from app.config import settings
from app.core.redis_client import _redact_redis_url, create_redis_client
from app.core.vector_contract import validate_embedding_batch

logger = logging.getLogger(__name__)


class CacheBackend(Protocol):
    async def get_json(self, key: str) -> Any: ...
    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None: ...
    async def get_int(self, key: str, default: int = 0) -> int | None: ...
    async def incr(self, key: str, initial: int = 0) -> int | None: ...
    async def close(self) -> None: ...


class InMemoryTTLCache:
    def __init__(self, max_entries: int = 2048, *, clock: Callable[[], float] = time.monotonic):
        if max_entries < 1:
            raise ValueError("max_entries 必须大于 0")
        self._limit = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._counters: OrderedDict[str, int] = OrderedDict()

    def _trim(self) -> None:
        # 版本号也占容量，优先淘汰有 TTL 的数据，避免旧版本重新生效。
        if len(self._entries) + len(self._counters) > self._limit:
            if self._entries:
                self._entries.popitem(last=False)
            else:
                self._counters.popitem(last=False)

    async def get_json(self, key: str) -> Any:
        if key not in self._entries:
            return None
        expiry, value = self._entries[key]
        if expiry <= self._clock():
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return deepcopy(value)

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        self._entries[key] = (self._clock() + ttl_seconds, deepcopy(value))
        self._entries.move_to_end(key)
        self._trim()

    async def get_int(self, key: str, default: int = 0) -> int:
        if key in self._counters:
            self._counters.move_to_end(key)
        return self._counters.get(key, default)

    async def incr(self, key: str, initial: int = 0) -> int:
        value = self._counters.get(key, initial) + 1
        self._counters[key] = value
        self._counters.move_to_end(key)
        self._trim()
        return value

    async def close(self) -> None:
        self._entries.clear()
        self._counters.clear()


@dataclass
class _Flight:
    task: asyncio.Task
    waiters: int = 0


class AsyncSingleflight:
    """同一事件循环内共用 Task。最后一个等待者退出才取消尚未完成的工作。"""

    def __init__(self):
        self._flights: dict[str, _Flight] = {}
        self.coalesced = 0

    async def run(self, key: str, loader: Callable[[], Awaitable[Any]], *,
                  on_coalesced: Callable[[], None] | None = None) -> Any:
        flight = self._flights.get(key)
        if flight is None:
            flight = _Flight(asyncio.create_task(loader()))
            self._flights[key] = flight
        else:
            self.coalesced += 1
            if on_coalesced:
                on_coalesced()
        flight.waiters += 1
        try:
            return deepcopy(await asyncio.shield(flight.task))
        finally:
            flight.waiters -= 1
            if not flight.waiters:
                del self._flights[key]
                if not flight.task.done():
                    flight.task.cancel()
                    # 最后一个等待者负责等回源协程清理完成，保留原始取消原因。
                    await asyncio.gather(flight.task, return_exceptions=True)


@contextmanager
def _best_effort(operation: str):
    try:
        yield
    except Exception as exc:
        # 不记录 URL、查询文本或可能包含凭证的异常消息。取消照常向上传播。
        logger.warning("缓存 %s 失败 (%s)", operation, type(exc).__name__)


class RedisCacheBackend:
    def __init__(self, client):
        self._client = client
        self._closed = False

    async def get_json(self, key: str) -> Any:
        if not self._closed:
            with _best_effort("GET"):
                raw = await self._client.get(key)
                return json.loads(raw) if raw is not None else None
        return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        if not self._closed:
            with _best_effort("SET"):
                raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                await self._client.set(key, raw, ex=ttl_seconds)

    async def get_int(self, key: str, default: int = 0) -> int | None:
        if not self._closed:
            with _best_effort("GET int"):
                raw = await self._client.get(key)
                return int(raw) if raw is not None else default
        return None

    async def incr(self, key: str, initial: int = 0) -> int | None:
        if not self._closed:
            with _best_effort("INCR"):
                if initial:
                    # 首次写入也从默认版本 1 递增到 2，NX 不覆盖并发更新。
                    await self._client.set(key, initial, nx=True)
                return await self._client.incr(key)
        return None

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            with _best_effort("close"):
                await self._client.aclose()


@dataclass
class CacheMetrics:
    emb_hits: int = 0
    emb_misses: int = 0
    emb_coalesced: int = 0
    rag_hits: int = 0
    rag_semantic_hits: int = 0
    rag_misses: int = 0
    rag_coalesced: int = 0

    def snapshot(self) -> dict[str, int | float]:
        result = asdict(self)
        for name in ("emb", "rag"):
            hits = result[f"{name}_hits"]
            total = hits + result[f"{name}_misses"]
            result[f"{name}_hit_rate"] = hits / total if total else 0.0
        return result


metrics = CacheMetrics()
_backend: CacheBackend | None = None


def init_cache_backend() -> None:
    global _backend
    if _backend is not None or not settings.cache_enabled:
        return
    if settings.redis_url:
        _backend = RedisCacheBackend(create_redis_client())
        logger.info("Redis 缓存已启用 %s", _redact_redis_url(settings.redis_url))
    else:
        _backend = InMemoryTTLCache(settings.cache_max_memory_entries)


def get_cache_backend() -> CacheBackend:
    if _backend is None:
        init_cache_backend()
    if _backend is None:
        raise RuntimeError("缓存未开启")
    return _backend


async def close_cache_backend() -> None:
    global _backend
    from app.core.semantic_cache import public_cache
    public_cache.clear()
    backend, _backend = _backend, None
    if backend is not None:
        with _best_effort("close"):
            await backend.close()


def set_cache_backend_for_test(backend: CacheBackend | None) -> None:
    global _backend
    from app.core.semantic_cache import public_cache
    public_cache.clear()
    _backend = backend


async def get_kb_version(collection: str) -> int | None:
    """无版本键时为 1。读失败返回 None，避免误读旧的 v1 数据。"""
    key = f"{settings.cache_key_prefix}kb_ver:{collection}"
    return await get_cache_backend().get_int(key, default=1)


async def bump_kb_version(collection: str) -> int | None:
    if settings.cache_enabled:
        key = f"{settings.cache_key_prefix}kb_ver:{collection}"
        with _best_effort("更新知识库版本"):
            return await get_cache_backend().incr(key, initial=1)
    return None


_flights = AsyncSingleflight()


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


async def cached_embeddings(
    texts: list[str], loader: Callable[[list[str]], Awaitable[list[list[float]]]],
) -> list[list[float]]:
    """命中/未命中按批内唯一键计数。同一批缺失的向量保留一次上游批量请求。"""
    backend = get_cache_backend()
    prefix = f"{settings.cache_key_prefix}emb:v1:{settings.embed_model}:"
    keys = [prefix + _digest(text.strip()) for text in texts]
    unique = dict(zip(keys, (text.strip() for text in texts)))
    values = await asyncio.gather(*(backend.get_json(key) for key in unique))
    found = {}
    for key, value in zip(unique, values):
        if value is not None:
            # JSON 可解析也可能是旧格式或损坏的向量，按上游同一契约校验。
            with _best_effort("校验向量"):
                item = SimpleNamespace(index=0, embedding=value)
                found[key] = validate_embedding_batch([item], 1)[0]
    missing = [key for key in unique if key not in found]
    metrics.emb_hits += len(found)
    metrics.emb_misses += len(missing)

    async def load():
        vectors = await loader([unique[key] for key in missing])
        await asyncio.gather(*(backend.set_json(key, vector, settings.embedding_cache_ttl_seconds)
                               for key, vector in zip(missing, vectors)))
        return vectors

    def joined():
        metrics.emb_coalesced += 1

    if missing:
        # 相同的有序缺失批次也合并，避免冷启动时多个请求重复预编码。
        flight_key = missing[0] if len(missing) == 1 else "batch:" + _digest(json.dumps(missing))
        vectors = await _flights.run(flight_key, load, on_coalesced=joined)
        found.update(zip(missing, vectors))
    return [found[key].copy() for key in keys]


async def lookup_retrieval(
    *, version: int | None, collection: str, strategy: str, top_k: int, category: str | None,
    query: str, bm25_text: str,
) -> tuple[str | None, list[dict] | None]:
    """分离查缓存与回源，供多子句请求先确定待编码的文本。"""
    if version is None or version < 1:
        metrics.rag_misses += 1
        return None, None
    digest = _digest(query + "\x00" + bm25_text)
    key = (f"{settings.cache_key_prefix}rag:v{version}:{collection}:"
           f"{strategy}:{top_k}:{category or '*'}:{digest}")
    backend = get_cache_backend()
    hits = await backend.get_json(key)
    if isinstance(hits, list) and all(isinstance(h, dict) for h in hits):
        metrics.rag_hits += 1
        return key, hits
    metrics.rag_misses += 1
    return key, None


async def load_retrieval(key: str | None, loader: Callable[[], Awaitable[list[dict]]]) -> list[dict]:
    if key is None:
        return await loader()
    backend = get_cache_backend()

    async def load():
        result = await loader()
        # 固定使用读取时的版本，即使写入期间版本变化也不会污染新版。
        if not any(hit.get("rerank_degraded") for hit in result):
            await backend.set_json(key, result, settings.rag_cache_ttl_seconds)
        return result

    def joined():
        metrics.rag_coalesced += 1

    return await _flights.run(key, load, on_coalesced=joined)


async def cached_retrieval(
    *, collection: str, strategy: str, top_k: int, category: str | None,
    query: str, bm25_text: str, loader: Callable[[], Awaitable[list[dict]]],
) -> list[dict]:
    key, hits = await lookup_retrieval(
        version=await get_kb_version(collection), collection=collection, strategy=strategy,
        top_k=top_k, category=category, query=query, bm25_text=bm25_text)
    return hits if hits is not None else await load_retrieval(key, loader)
