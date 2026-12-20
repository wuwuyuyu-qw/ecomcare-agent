"""Rank only already-authorized tools. Routing is never an execution grant."""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from app.core import memory
from app.core.semantic_cache import cosine, unit_vector
from app.tools.registry import ToolSpec, permission_for


@dataclass
class ToolRoutingResult:
    selected: list[ToolSpec]
    original_schema_tokens: int
    selected_schema_tokens: int


@dataclass
class ToolRouterMetrics:
    routes: int = 0
    saved_schema_tokens: int = 0

    def snapshot(self):
        return vars(self).copy()


tool_router_metrics = ToolRouterMetrics()


def _terms(text):
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.casefold()):
        if word.isascii():
            yield word
        else:
            yield from word
            yield from (word[i:i+2] for i in range(len(word)-1))


def _tokens(spec):
    schema = {"name": spec.name, "description": spec.description, "parameters": spec.json_schema}
    return memory.chars_to_tokens(len(json.dumps(schema, ensure_ascii=False, separators=(",", ":"))))


def select_tools(query: str, specs: list[ToolSpec], *, top_k: int,
                 always_include: set[str] | None = None, query_vector: list[float] | None = None,
                 spec_vectors: dict[str, list[float]] | None = None) -> ToolRoutingResult:
    if top_k < 1:
        raise ValueError("positive top_k required")
    pool = [s for s in specs if s.name != "submit_refund" and s.permission in ("read", "write")
            and permission_for(s.name, source=s.source, mcp_server=s.mcp_server) == s.permission]
    core = always_include or set()
    docs = {}
    for spec in pool:
        params = " ".join(spec.json_schema.get("properties", {}))
        docs[spec.name] = Counter(_terms(f"{spec.name} {spec.description} {params}"))
    n = len(docs)
    df = Counter(word for doc in docs.values() for word in doc)
    avg = sum(doc.total() for doc in docs.values()) / max(n, 1) or 1
    words = sorted(set(_terms(query)))
    vector = unit_vector(query_vector)

    def rank(spec):
        doc = docs[spec.name]
        k = 1.2 * (.25 + .75 * doc.total() / avg)
        bm25 = sum(math.log1p((n - df[t] + .5) / (df[t] + .5)) * doc[t] * 2.2 / (doc[t] + k)
                   for t in words if t in doc)
        similarity = cosine(vector, unit_vector((spec_vectors or {}).get(spec.name)))
        return (spec.name in core, bm25 / (bm25 + 4) + .5 * similarity)

    selected = sorted(pool, key=rank, reverse=True)[:top_k]
    costs = {s.name: _tokens(s) for s in pool}
    original = sum(costs.values())
    kept = sum(costs[s.name] for s in selected)
    tool_router_metrics.routes += 1
    tool_router_metrics.saved_schema_tokens += original - kept
    return ToolRoutingResult(selected, original, kept)
