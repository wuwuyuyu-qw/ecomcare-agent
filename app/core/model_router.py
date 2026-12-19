"""Route provider calls without storing prompts, endpoint URLs or credentials."""
import httpx
from openai import APIError

from app.config import settings
from app.core.execution import trace_span
from app.core.resilience import get_breaker


class RouterMetrics:
    def __init__(self):
        self._counts = dict(small_hit=0, escalated=0, fallback=0, rerank_degraded=0)

    def record(self, event):
        self._counts[event] += 1

    def snapshot(self):
        return self._counts.copy()


router_metrics = RouterMetrics()


async def protected_call(name, fn):
    if settings.circuit_breaker_enabled:
        return await get_breaker(name).call(fn)
    return await fn()


async def invoke_with_fallback(primary_name, primary_fn, fallback_name=None, fallback_fn=None):
    try:
        return await protected_call(primary_name, primary_fn)
    except (OSError, RuntimeError, APIError, httpx.HTTPError):
        if not fallback_name or fallback_fn is None:
            raise
    router_metrics.record("fallback")
    async with trace_span("chat_fallback", {"fallback": 1}):
        return await protected_call(fallback_name, fallback_fn)


async def route_intent(classifier, large_model):
    try:
        small = await protected_call("intent_small", lambda: classifier(settings.intent_small_model))
    except Exception:
        small = None
    if small and small.confidence >= settings.intent_conf_threshold:
        router_metrics.record("small_hit")
        return {**small.model_dump(), "model": settings.intent_small_model, "routed_tier": "small"}
    router_metrics.record("escalated")
    large = await protected_call("intent_large", lambda: classifier(large_model))
    return {**large.model_dump(), "model": large_model, "routed_tier": "large_escalated"}
