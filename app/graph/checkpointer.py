"""Async LangGraph checkpoint storage. One expiring Redis hash per thread."""
import json
import re
from base64 import b64decode, b64encode, urlsafe_b64decode, urlsafe_b64encode

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP, BaseCheckpointSaver, CheckpointTuple, get_checkpoint_id, get_checkpoint_metadata,
)

from app.config import settings

# LangGraph checkpoint IDs are time-ordered UUIDs. Late completion of a previous
# save must never rewind the head. Namespace and thread components are encoded.
_PUT = """
local latest = redis.call('HGET', KEYS[1], ARGV[1])
redis.call('HSET', KEYS[1], ARGV[2], ARGV[4])
if not latest or latest < ARGV[3] then
    redis.call('HSET', KEYS[1], ARGV[1], ARGV[3])
end
redis.call('EXPIRE', KEYS[1], ARGV[5])
"""

_GET = """
local id = ARGV[2]
if id == '' then id = redis.call('HGET', KEYS[1], 'head:' .. ARGV[1]) end
if not id then return false end
local suffix = ARGV[1] .. ':' .. id
return redis.call('HMGET', KEYS[1], 'cp:' .. suffix, 'writes:' .. suffix)
"""

# All write values are opaque strings. The special channels (interrupt,
# resume, etc.) replace previous values; ordinary task writes are first-wins.
_WRITES = """
local rows = cjson.decode(redis.call('HGET', KEYS[1], ARGV[1]) or '{}')
for i=4,#ARGV,2 do
    if ARGV[3] == 'replace' or not rows[ARGV[i]] then rows[ARGV[i]] = ARGV[i+1] end
end
redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(rows))
redis.call('EXPIRE', KEYS[1], ARGV[2])
"""


def _encode(text):
    return urlsafe_b64encode(str(text).encode()).decode()


def _decode(text):
    return urlsafe_b64decode(text).decode()


def _config(thread, ns, cid):
    return {"configurable": {"thread_id": thread, "checkpoint_ns": ns, "checkpoint_id": cid}}


class AsyncRedisSaver(BaseCheckpointSaver[int]):
    def __init__(self, client, *, key_prefix=None, ttl_seconds=None, serde=None):
        super().__init__(serde=serde)
        self._client = client
        self._prefix = key_prefix or settings.checkpointer_key_prefix
        self._ttl = ttl_seconds or settings.checkpointer_redis_ttl_seconds
        self._closed = False

    def _check(self):
        if self._closed:
            raise RuntimeError("Redis checkpointer closed")

    def _key(self, thread):
        self._check()
        return self._prefix + _encode(thread)

    def _pack(self, value):
        kind, raw = self.serde.dumps_typed(value)
        return kind, b64encode(raw).decode("ascii")

    def _unpack(self, value):
        kind, raw = value
        return self.serde.loads_typed((kind, b64decode(raw)))

    async def setup(self):
        self._check()
        await self._client.ping()

    async def __aenter__(self):
        self._check()
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self):
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    async def aput(self, config, checkpoint, metadata, new_versions):
        cfg = config["configurable"]
        thread, ns = str(cfg["thread_id"]), cfg.get("checkpoint_ns", "")
        cid = checkpoint["id"]
        payload = json.dumps([self._pack(checkpoint), self._pack(get_checkpoint_metadata(config, metadata)),
                              get_checkpoint_id(config)])
        await self._client.eval(_PUT, 1, self._key(thread), "head:" + _encode(ns),
                                f"cp:{_encode(ns)}:{cid}", cid, payload, self._ttl)
        return _config(thread, ns, cid)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        cfg = config["configurable"]
        key = self._key(cfg["thread_id"])
        if not writes:
            return
        field = f"writes:{_encode(cfg.get('checkpoint_ns', ''))}:{cfg['checkpoint_id']}"
        mode = "replace" if all(ch in WRITES_IDX_MAP for ch, _ in writes) else "ignore"
        args = []
        for index, (channel, value) in enumerate(writes):
            slot = json.dumps([task_id, WRITES_IDX_MAP.get(channel, index)])
            args.extend((slot, json.dumps([channel, self._pack(value)])))
        await self._client.eval(_WRITES, 1, key, field, self._ttl, mode, *args)

    async def aget_tuple(self, config):
        cfg = config["configurable"]
        thread, ns = str(cfg["thread_id"]), cfg.get("checkpoint_ns", "")
        raw = await self._client.eval(_GET, 1, self._key(thread), _encode(ns), get_checkpoint_id(config) or "")
        if not raw or not raw[0]:
            return None
        packed, metadata, parent = json.loads(raw[0])
        checkpoint = self._unpack(packed)
        rows = json.loads(raw[1] or "{}")
        pending = []
        for slot in sorted(rows, key=json.loads):
            task_id, _ = json.loads(slot)
            channel, value = json.loads(rows[slot])
            pending.append((task_id, channel, self._unpack(value)))
        return CheckpointTuple(_config(thread, ns, checkpoint["id"]), checkpoint, self._unpack(metadata),
                               _config(thread, ns, parent) if parent else None, pending)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        self._check()
        cfg = (config or {}).get("configurable", {})
        if "thread_id" in cfg:
            threads = [str(cfg["thread_id"])]
        else:
            pattern = re.sub(r"([\\*?\[\]])", r"\\\1", self._prefix) + "*"
            threads = set()
            async for key in self._client.scan_iter(match=pattern):
                if isinstance(key, bytes):
                    key = key.decode()
                threads.add(_decode(key[len(self._prefix):]))
        cutoff = get_checkpoint_id(before) if before else None
        refs = []
        for thread in threads:
            for field in await self._client.hkeys(self._key(thread)):
                if isinstance(field, bytes):
                    field = field.decode()
                if not field.startswith("cp:"):
                    continue
                _, encoded, cid = field.split(":", 2)
                ns = _decode(encoded)
                if cfg.get("checkpoint_ns", ns) != ns or cfg.get("checkpoint_id", cid) != cid:
                    continue
                if not cutoff or cid < cutoff:
                    refs.append((cid, thread, ns))
        for cid, thread, ns in sorted(refs, reverse=True):
            if limit is not None and limit <= 0:
                break
            item = await self.aget_tuple(_config(thread, ns, cid))
            if item and all(item.metadata.get(k) == v for k, v in (filter or {}).items()):
                yield item
                if limit is not None:
                    limit -= 1

    async def adelete_thread(self, thread_id):
        await self._client.delete(self._key(thread_id))
