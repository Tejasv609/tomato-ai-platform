"""Async trace pipeline (M7): gateway -> queue -> worker -> trace store.

The hot path only enqueues (an in-memory append, or a Redis Streams XADD
when REDIS_URL is set) — it never waits on the trace DB. A background
worker (app/worker.py as its own service in Compose; an asyncio task in
single-process runs) drains the queue into the traces table.
"""
import asyncio
import json
import time
import uuid

from . import store
from .config import settings

STREAM_KEY = "tomato:traces"


class TraceQueue:
    def __init__(self):
        self._mem: asyncio.Queue = asyncio.Queue()
        self._redis = None
        if settings.redis_url:
            try:
                import redis as redis_lib
                self._redis = redis_lib.Redis.from_url(settings.redis_url,
                                                       decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None

    @property
    def uses_redis(self) -> bool:
        return self._redis is not None

    async def emit(self, event: dict):
        event.setdefault("id", uuid.uuid4().hex)
        event.setdefault("created_at", time.time())
        if self._redis is not None:
            self._redis.xadd(STREAM_KEY, {"data": json.dumps(event)})
        else:
            self._mem.put_nowait(event)

    async def drain_once(self, max_items: int = 100) -> int:
        """Move queued events into the trace store. Returns count written."""
        events = []
        if self._redis is not None:
            rows = self._redis.xread({STREAM_KEY: "0"}, count=max_items)
            for _, entries in rows or []:
                for entry_id, fields in entries:
                    events.append(json.loads(fields["data"]))
                    self._redis.xdel(STREAM_KEY, entry_id)
        else:
            while not self._mem.empty() and len(events) < max_items:
                events.append(self._mem.get_nowait())
        if events:
            s = store.session()
            try:
                for e in events:
                    s.merge(store.Trace(**{k: e.get(k) for k in (
                        "id", "team_id", "route", "provider", "model",
                        "prompt_tokens", "completion_tokens", "cost_inr",
                        "latency_ms", "cache_hit", "fallback_used", "status",
                        "redacted_preview", "created_at")}))
                s.commit()
            finally:
                s.close()
        return len(events)

    async def run_worker(self, interval: float = 0.5):
        while True:
            try:
                await self.drain_once()
            except Exception:
                pass  # worker must never take the gateway down with it
            await asyncio.sleep(interval)
