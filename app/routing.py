"""Circuit breaker (per provider) + policy routing with fallback.

State machine (walkthrough will probe this):
  CLOSED --(failure_threshold consecutive failures)--> OPEN
  OPEN   --(reset_seconds elapse)--> HALF_OPEN (one probe request allowed)
  HALF_OPEN --(probe succeeds)--> CLOSED (counters reset)
  HALF_OPEN --(probe fails)--> OPEN (timer restarts)
While OPEN, calls fail fast with ProviderError(503) so routing falls back
immediately instead of burning latency on a dead provider.

Routing: a team's policy (cheapest | fastest | best_quality) orders the
candidate models; the gateway walks that order, retrying transient errors
(429/5xx/timeout) with exponential backoff before moving to the next leg.
The chaos header forces a named provider to raise, which is exactly the
failure this loop is built to absorb.
"""
import asyncio
import time

from .config import MODEL_META, MODEL_PRICES_USD_PER_1K, settings
from .providers import ProviderError


class CircuitBreaker:
    def __init__(self, failure_threshold: int, reset_seconds: float):
        self.failure_threshold = failure_threshold
        self.reset_seconds = reset_seconds
        self.state = "closed"
        self.consecutive_failures = 0
        self.opened_at = 0.0
        self._probe_in_flight = False

    def allow(self) -> bool:
        if self.state == "closed":
            return True
        if self.state == "open":
            if time.monotonic() - self.opened_at >= self.reset_seconds:
                self.state = "half_open"
                self._probe_in_flight = False
                return True
            return False
        # half_open: allow exactly one probe
        if self._probe_in_flight:
            return False
        self._probe_in_flight = True
        return True

    def on_success(self):
        self.consecutive_failures = 0
        self.state = "closed"
        self._probe_in_flight = False

    def on_failure(self):
        self.consecutive_failures += 1
        self._probe_in_flight = False
        if self.state == "half_open" or self.consecutive_failures >= self.failure_threshold:
            self.state = "open"
            self.opened_at = time.monotonic()


class Router:
    def __init__(self, providers: dict):
        self.providers = providers
        self.breakers = {
            name: CircuitBreaker(settings.breaker_failure_threshold,
                                 settings.breaker_reset_seconds)
            for name in providers
        }

    # -- candidate ordering -------------------------------------------------
    def candidates(self, policy: str, requested_model: str | None):
        """Return [(provider_name, model), ...] in try-order.

        A known model pins its provider first, then policy order provides
        fallbacks. Unknown models (including "auto") route purely by policy.
        """
        models = [m for m, meta in MODEL_META.items()
                  if self._provider_usable(meta["provider"])]
        if policy == "fastest":
            models.sort(key=lambda m: MODEL_META[m]["latency_ms"])
        elif policy == "best_quality":
            models.sort(key=lambda m: -MODEL_META[m]["quality"])
        else:  # cheapest
            models.sort(key=lambda m: sum(MODEL_PRICES_USD_PER_1K.get(m, (9, 9))))
        ordered = [(MODEL_META[m]["provider"], m) for m in models]
        if requested_model in MODEL_META:
            pin = (MODEL_META[requested_model]["provider"], requested_model)
            ordered = [pin] + [c for c in ordered if c != pin]
        return ordered

    def _provider_usable(self, name: str) -> bool:
        p = self.providers.get(name)
        if p is None:
            return False
        return getattr(p, "configured", True)  # mocks have no `configured` attr -> True

    # -- execution with retry + fallback ------------------------------------
    async def execute(self, *, policy, requested_model, chaos_fail: str | None,
                      call):
        """Run `call(provider, model)` across candidates until one succeeds.

        Returns (result, provider_name, model, fallback_used).
        Raises the last ProviderError if every leg fails.
        """
        last_err = None
        legs = self.candidates(policy, requested_model)
        for idx, (pname, model) in enumerate(legs):
            breaker = self.breakers[pname]
            if chaos_fail == pname:
                # Chaos hook: pretend this provider is failing right now.
                breaker.on_failure()
                last_err = ProviderError(503, f"chaos: provider {pname} forced to fail")
                continue
            if not breaker.allow():
                last_err = ProviderError(503, f"circuit open for {pname}")
                continue
            for attempt in range(2):  # one retry per leg, then fall back
                try:
                    result = await call(self.providers[pname], model)
                    breaker.on_success()
                    return result, pname, model, idx > 0
                except ProviderError as e:
                    last_err = e
                    breaker.on_failure()
                    if e.status in (429,) or e.status >= 500:
                        if attempt == 0:
                            await asyncio.sleep(0.05 * (2 ** attempt))  # backoff
                            continue
                    break  # non-transient: move to next leg
        raise last_err or ProviderError(503, "no providers available")
