"""Semantic cache (M4) with pluggable vector backends.

Wrong-answer safeguards (the walkthrough probes this):
1. Per-team isolation: every lookup is scoped by team_id — in-process
   dict key, or `WHERE team_id = :team_id` in pgvector SQL. A lookup
   never scans another team's vectors.
2. Only near-deterministic requests are cacheable: temperature must be
   <= CACHE_MAX_TEMPERATURE (default 0.3) or the caller opts in with the
   X-Tomato-Cache: allow header. Tool-call and streaming requests are
   never cached (tool results are stateful; streams are interactive).
   Requests under an active A/B test also bypass the cache (app/ab.py).
3. High similarity bar (default cosine >= 0.92) + TTL expiry, enforced
   in both backends (SQL: `created_at > :cutoff`).
4. Cache hits are traced (cache_hit=true) so wrong serves are auditable.

Backends:
- InProcessBackend: per-team lists in gateway memory. Default for
  SQLite/local runs; semantics identical to pgvector.
- PgVectorBackend: Postgres + pgvector. The extension and table are
  created lazily (idempotent DDL) on first use; cosine distance via the
  `<=>` operator, similarity = 1 - distance. The embedding column is
  dimension-less `vector` with a stored `dim`, because the local
  hashing embedding is 256-dim while OpenAI's is 1536-dim — the lookup
  filters on dim so mixed-dimension rows never compare. Trade-off: no
  ivfflat/hnsw index until one embedding dimension is pinned (an index
  needs a fixed dimension); at gateway cache scale the team-scoped
  scan is fine, and the DDL comment says how to add the index.
Selection: CACHE_BACKEND=auto (default) picks pgvector iff
DATABASE_URL is Postgres; any pgvector failure (extension missing,
connection error) falls back cleanly to in-process and records why in
`backend_name` — the cache must never take the gateway down.

Embeddings: OpenAI embeddings when a key exists, else a local hashing
embedding (bag-of-words -> 256-dim signed hash vector). The hashing
fallback keeps the cache fully functional offline and in tests.
"""
import asyncio
import hashlib
import json
import math
import re
import time

import httpx

from .config import settings

_DIM = 256


def hashing_embedding(text: str) -> list[float]:
    vec = [0.0] * _DIM
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % _DIM] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


async def embed(text: str) -> list[float]:
    if settings.openai_api_key:
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.post(
                    f"{settings.openai_base_url}/embeddings",
                    json={"model": "text-embedding-3-small", "input": text[:8000]},
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"})
                if r.status_code == 200:
                    return r.json()["data"][0]["embedding"]
        except Exception:
            pass  # fall through to local embedding
    return hashing_embedding(text)


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


# --------------------------------------------------------------------------
# pgvector SQL (pure builders so tests can assert on them without a DB)
# --------------------------------------------------------------------------
def vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in vec) + "]"


def build_schema_sql() -> list[str]:
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        """CREATE TABLE IF NOT EXISTS semantic_cache (
               id BIGSERIAL PRIMARY KEY,
               team_id TEXT NOT NULL,
               dim INT NOT NULL,
               embedding vector NOT NULL,
               response JSONB NOT NULL,
               created_at DOUBLE PRECISION NOT NULL
           )""",
        "CREATE INDEX IF NOT EXISTS semantic_cache_team_idx "
        "ON semantic_cache (team_id, created_at)",
        # Once one embedding dimension is pinned, add e.g.:
        # CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)
        # after ALTER TABLE ... ALTER COLUMN embedding TYPE vector(256).
    ]


def build_lookup_sql() -> str:
    return (
        "SELECT response, 1 - (embedding <=> CAST(:vec AS vector)) AS similarity "
        "FROM semantic_cache "
        "WHERE team_id = :team_id AND dim = :dim AND created_at > :cutoff "
        "ORDER BY embedding <=> CAST(:vec AS vector) LIMIT 1"
    )


def build_insert_sql() -> str:
    return (
        "INSERT INTO semantic_cache (team_id, dim, embedding, response, created_at) "
        "VALUES (:team_id, :dim, CAST(:vec AS vector), CAST(:response AS JSONB), :created_at)"
    )


def select_backend_name(database_url: str, mode: str) -> str:
    """Pure selection logic: which backend to *try* first."""
    mode = (mode or "auto").lower()
    if mode == "memory":
        return "memory"
    if mode == "pgvector":
        return "pgvector"
    return "pgvector" if database_url.startswith(("postgres://", "postgresql://",
                                                  "postgresql+")) else "memory"


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class InProcessBackend:
    name = "memory"

    def __init__(self):
        self._entries: dict[str, list[dict]] = {}

    def lookup(self, team_id: str, vec: list[float], cutoff: float):
        best, best_score = None, 0.0
        for e in self._entries.get(team_id, []):
            if e["created_at"] <= cutoff:
                continue
            score = _cosine(vec, e["vector"])
            if score > best_score:
                best, best_score = e, score
        if best is None:
            return None, 0.0
        return best["response"], best_score

    def store(self, team_id: str, vec: list[float], response: dict, created_at: float):
        self._entries.setdefault(team_id, []).append(
            {"vector": vec, "response": response, "created_at": created_at})


class PgVectorBackend:
    """Sync SQLAlchemy calls; SemanticCache runs them via asyncio.to_thread.
    `engine` is injectable so tests can drive it with a fake."""

    name = "pgvector"

    def __init__(self, engine):
        self._engine = engine
        self._ready = False

    def ensure_schema(self):
        from sqlalchemy import text
        with self._engine.begin() as conn:
            for stmt in build_schema_sql():
                conn.execute(text(stmt))
        self._ready = True

    def lookup(self, team_id: str, vec: list[float], cutoff: float):
        from sqlalchemy import text
        if not self._ready:
            self.ensure_schema()
        with self._engine.connect() as conn:
            row = conn.execute(text(build_lookup_sql()), {
                "team_id": team_id, "dim": len(vec),
                "vec": vector_literal(vec), "cutoff": cutoff,
            }).fetchone()
        if row is None:
            return None, 0.0
        response, similarity = row[0], float(row[1])
        if isinstance(response, str):
            response = json.loads(response)
        return response, similarity

    def store(self, team_id: str, vec: list[float], response: dict, created_at: float):
        from sqlalchemy import text
        if not self._ready:
            self.ensure_schema()
        with self._engine.begin() as conn:
            conn.execute(text(build_insert_sql()), {
                "team_id": team_id, "dim": len(vec), "vec": vector_literal(vec),
                "response": json.dumps(response), "created_at": created_at,
            })


# --------------------------------------------------------------------------
class SemanticCache:
    def __init__(self, backend=None):
        self._backend = backend  # explicit injection (tests)
        self._fallback_reason = ""
        self.hits = 0
        self.misses = 0

    @property
    def backend_name(self) -> str:
        if self._backend is not None:
            return self._backend.name
        name = select_backend_name(settings.database_url, settings.cache_backend)
        if self._fallback_reason:
            return f"memory (pgvector unavailable: {self._fallback_reason})"
        return name

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        want = select_backend_name(settings.database_url, settings.cache_backend)
        if want == "pgvector":
            try:
                from . import store
                if store._engine is None:
                    store.init_db()
                backend = PgVectorBackend(store._engine)
                backend.ensure_schema()  # probe: extension + DDL
                self._backend = backend
                return backend
            except Exception as e:
                self._fallback_reason = str(e)[:120]
        self._backend = InProcessBackend()
        return self._backend

    @staticmethod
    def cacheable(*, temperature, tools, stream, opt_in: bool) -> bool:
        if tools or stream:
            return False
        if opt_in:
            return True
        return temperature is not None and temperature <= settings.cache_max_temperature

    async def lookup(self, team_id: str, prompt_text: str):
        vec = await embed(prompt_text)
        cutoff = time.time() - settings.cache_ttl_seconds
        try:
            response, score = await asyncio.to_thread(
                self._get_backend().lookup, team_id, vec, cutoff)
        except Exception:
            # A broken cache backend degrades to a miss, never an error.
            self._backend = InProcessBackend()
            self._fallback_reason = "runtime failure, switched to memory"
            response, score = None, 0.0
        if response is not None and score >= settings.cache_threshold:
            self.hits += 1
            return response
        self.misses += 1
        return None

    async def store(self, team_id: str, prompt_text: str, response: dict):
        vec = await embed(prompt_text)
        try:
            await asyncio.to_thread(self._get_backend().store, team_id, vec,
                                    response, time.time())
        except Exception:
            self._backend = InProcessBackend()
            self._fallback_reason = "runtime failure, switched to memory"

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0
