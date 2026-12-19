"""Per-worker asyncio circuit breakers. State transitions never suspend."""
import asyncio
import time
from enum import StrEnum

from app.config import settings


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    def __init__(self, name, failure_threshold, recovery_timeout_seconds, half_open_max_calls,
                 clock=time.monotonic):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls
        self.clock = clock
        self.state = CircuitState.CLOSED
        self.opened_at = None
        self.failures = self._generation = self._probes = self._successes = 0

    async def call(self, fn, *args, **kwargs):
        if self.state == CircuitState.OPEN:
            if self.clock() - self.opened_at < self.recovery_timeout_seconds:
                raise CircuitOpenError(self.name)
            self.state = CircuitState.HALF_OPEN
            self._probes = self._successes = 0
        probing = self.state == CircuitState.HALF_OPEN
        if probing:
            if self._probes >= self.half_open_max_calls:
                raise CircuitOpenError(self.name)
            self._probes += 1
        generation = self._generation
        try:
            result = await fn(*args, **kwargs)
        except asyncio.CancelledError:
            if probing and generation == self._generation:
                self._probes -= 1
            raise
        except Exception:
            if generation == self._generation:
                self.failures += 1
                if probing or self.failures >= self.failure_threshold:
                    self.state = CircuitState.OPEN
                    self.opened_at = self.clock()
                    self._generation += 1
            raise
        if generation == self._generation:
            if probing:
                self._successes += 1
            if not probing or self._successes == self.half_open_max_calls:
                self.state = CircuitState.CLOSED
                self.failures = 0
                self.opened_at = None
        return result


_breakers: dict[str, CircuitBreaker] = {}
SERVICE_NAMES = ("chat_primary", "chat_fallback", "intent_small", "intent_large", "rerank")


def get_breaker(name):
    if name not in _breakers:
        _breakers[name] = CircuitBreaker(name, settings.cb_failure_threshold,
                                         settings.cb_recovery_timeout_seconds,
                                         settings.cb_half_open_max_calls)
    return _breakers[name]


def breaker_snapshots():
    return {name: {"state": cb.state.value, "failures": cb.failures}
            for name, cb in _breakers.items() if name in SERVICE_NAMES}


def reset_breakers_for_test():
    _breakers.clear()
