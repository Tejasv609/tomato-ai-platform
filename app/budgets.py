"""Budgets, rate limits and INR accounting (M3).

Accounting source of truth = the provider's own usage fields, priced with
the per-model table in config and converted at USD_INR_RATE. Budgets are
checked BEFORE the provider call (a team at/over budget gets a clear 429
and no provider spend happens); RPM is a per-key sliding window.
"""
import time
from collections import defaultdict, deque

from sqlalchemy import func

from . import store
from .config import MODEL_PRICES_USD_PER_1K, settings


def cost_inr(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    pin, pout = MODEL_PRICES_USD_PER_1K.get(model, (0.001, 0.002))
    usd = (prompt_tokens / 1000.0) * pin + (completion_tokens / 1000.0) * pout
    return round(usd * settings.usd_inr_rate, 6)


class RateLimiter:
    """Per-key sliding-window RPM. In-memory by default; Redis when
    REDIS_URL is set (shared across gateway replicas)."""

    def __init__(self):
        self._windows: dict[str, deque] = defaultdict(deque)
        self._redis = None
        if settings.redis_url:
            try:
                import redis as redis_lib
                self._redis = redis_lib.Redis.from_url(settings.redis_url,
                                                       decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None

    def allow(self, api_key: str, rpm: int) -> bool:
        now = time.time()
        if self._redis is not None:
            key = f"rpm:{api_key}"
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(key, 0, now - 60)
            pipe.zadd(key, {str(now): now})
            pipe.zcard(key)
            pipe.expire(key, 120)
            count = pipe.execute()[2]
            return count <= rpm
        w = self._windows[api_key]
        while w and w[0] <= now - 60:
            w.popleft()
        if len(w) >= rpm:
            return False
        w.append(now)
        return True


def team_spend_inr(team_id: str) -> float:
    # Hot-path read: in-memory counters (seeded from DB on first touch,
    # incremented on every record_usage). The DB remains the ledger of
    # record; counters are a read-through cache so budget checks never
    # scan the usage table per request.
    if team_id not in _spend_cache:
        s = store.session()
        try:
            v = s.query(func.coalesce(func.sum(store.Usage.cost_inr), 0.0)).filter(
                store.Usage.team_id == team_id).scalar()
            t = s.query(func.coalesce(
                func.sum(store.Usage.prompt_tokens + store.Usage.completion_tokens), 0
            )).filter(store.Usage.team_id == team_id).scalar()
            _spend_cache[team_id] = float(v or 0.0)
            _token_cache[team_id] = int(t or 0)
        finally:
            s.close()
    return _spend_cache[team_id]


_spend_cache: dict[str, float] = {}
_token_cache: dict[str, int] = {}


def team_tokens(team_id: str) -> int:
    if team_id not in _token_cache:
        team_spend_inr(team_id)  # seeds both counters
    return _token_cache[team_id]


def budget_exceeded(team: store.Team) -> str | None:
    if team_spend_inr(team.id) >= team.budget_inr:
        return f"team INR budget exhausted (limit ₹{team.budget_inr})"
    if team_tokens(team.id) >= team.token_budget:
        return f"team token budget exhausted (limit {team.token_budget})"
    return None


def record_usage(team_id, api_key, provider, model, usage, cache_hit=False):
    pt = int((usage or {}).get("prompt_tokens", 0))
    ct = int((usage or {}).get("completion_tokens", 0))
    c = 0.0 if cache_hit else cost_inr(model, pt, ct)
    s = store.session()
    try:
        s.add(store.Usage(team_id=team_id, api_key=api_key, provider=provider,
                          model=model, prompt_tokens=pt, completion_tokens=ct,
                          cost_inr=c, cache_hit=cache_hit))
        s.commit()
    finally:
        s.close()
    if team_id in _spend_cache:
        _spend_cache[team_id] += c
        _token_cache[team_id] += pt + ct
    return c
