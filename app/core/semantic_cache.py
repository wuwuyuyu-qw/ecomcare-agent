"""Process-local L2 for public, stateless FAQ/policy hits only.

No raw queries, user or order context, tool data or generated answers belong here.
"""
import math
import re
import time
from collections import OrderedDict
from copy import deepcopy

from app.config import settings
from app.core import cache

Namespace = tuple[int, str, str, int, str]
_PUBLIC_FIELDS = {"id", "score", "question", "answer", "section_path", "content_type", "category", "rerank_score"}
_PRIVATE = re.compile(
    r"(?i)我的订单|我的账户|我的物流|订单号|单号|用户编号|手机号|身份证|银行卡|"
    r"user_id|order_id|tracking_no|<PHONE_|<IDCARD_|<BANKCARD_|@|\d{4,}"
)


def public_query(text: str) -> bool:
    return not _PRIVATE.search(text)


def unit_vector(vector):
    if not vector:
        return ()
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        return ()
    return tuple(x / norm for x in vector)


def cosine(left, right):
    if not left or len(left) != len(right):
        return 0.0
    return math.sumprod(left, right)


class SemanticCache:
    """Global LRU bound across namespaces. Keys are unit vectors, not query strings."""
    def __init__(self, *, max_entries=None, ttl_seconds=None, threshold=None, clock=time.monotonic):
        self.max_entries = max_entries or settings.semantic_cache_max_entries
        self.ttl = ttl_seconds or settings.semantic_cache_ttl_seconds
        self.threshold = threshold or settings.semantic_cache_threshold
        self.clock = clock
        self._lru = OrderedDict()
        self._buckets = {}

    def clear(self):
        self._lru.clear()
        self._buckets.clear()

    def _remove(self, namespace, vector):
        self._lru.pop((namespace, vector))
        bucket = self._buckets[namespace]
        del bucket[vector]
        if not bucket:
            del self._buckets[namespace]

    def get(self, namespace: Namespace, vector):
        query = unit_vector(vector)
        if not query:
            return None
        now = self.clock()
        best, score = None, self.threshold
        for candidate, (expires, hits) in list(self._buckets.get(namespace, {}).items()):
            if expires <= now:
                self._remove(namespace, candidate)
                continue
            similarity = cosine(query, candidate)
            if similarity >= score:
                best, score = (candidate, hits), similarity
        if best is None:
            return None
        candidate, hits = best
        self._lru.move_to_end((namespace, candidate))
        cache.metrics.rag_semantic_hits += 1
        return deepcopy(hits)

    def put(self, namespace: Namespace, vector, hits):
        key = unit_vector(vector)
        if not key or not hits or any(
            set(hit) - _PUBLIC_FIELDS or any(isinstance(v, (list, dict)) or
                (isinstance(v, str) and not public_query(v)) for k, v in hit.items())
            for hit in hits
        ):
            return
        self._buckets.setdefault(namespace, {})[key] = (self.clock() + self.ttl, deepcopy(hits))
        self._lru[namespace, key] = None
        self._lru.move_to_end((namespace, key))
        while len(self._lru) > self.max_entries:
            self._remove(*next(iter(self._lru)))


public_cache = SemanticCache()
