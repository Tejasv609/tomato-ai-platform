# Tomato AI Platform — the LLM gateway 40 teams ship on

An OpenAI-compatible LLM gateway with policy routing, fallbacks and a
circuit breaker, per-team budgets and rate limits, a semantic cache
(in-process or pgvector), guardrails (PII redaction incl. Hindi/
Devanagari, blocked topics, JSON-schema repair), shadow traffic for
safe model evaluation, A/B routing, a versioned prompt registry with
evals, async tracing with a dashboard, and a refund-resolution
reference agent that runs entirely through the gateway.

Built for AccioJob India AI Open, Round 2 (Scale). Python + FastAPI.

## Architecture

```mermaid
flowchart LR
    subgraph clients [40 product teams]
        A[Team apps]
        AG[Refund agent]
    end
    subgraph gw [Gateway service - data plane]
        AUTH[Auth + RPM + budget]
        GR[Guardrails: redact, topics]
        CACHE[Semantic cache]
        ROUTE[Policy routing + breaker]
        AUTH --> GR --> CACHE --> ROUTE
    end
    subgraph providers [LLM providers]
        OAI[OpenAI]
        GROQ[Groq]
        GEM[Gemini]
        MOCK[Mock x2 - offline/tests]
    end
    subgraph control [Control plane]
        DB[(Postgres / SQLite: teams, keys, usage, prompts, traces, orders)]
        DASH[Dashboard + admin UI]
        EVAL[Eval runner]
    end
    subgraph async [Async pipeline]
        Q[Trace queue: Redis Streams / in-memory]
        W[Trace worker]
    end
    A -->|Bearer key| AUTH
    AG -->|through gateway only| AUTH
    ROUTE --> OAI & GROQ & GEM & MOCK
    ROUTE -. usage accounting .-> DB
    ROUTE -. trace event, non-blocking .-> Q --> W --> DB
    DASH --> DB
    EVAL --> ROUTE
```

Services (Docker Compose): `gateway` (data plane + control-plane API +
dashboard), `trace-worker`, `eval-runner` (on-demand profile), `postgres`
(pgvector image), `redis`. Locally everything also runs as one process:
`uvicorn app.main:app` with SQLite + in-memory fallbacks.

## The hot path, and where it ends

`POST /v1/chat/completions` does exactly this, in order (`app/main.py`):
authenticate the team key → per-key RPM check → per-team budget check →
blocked-topics check → PII redaction → prompt-registry render (if
`prompt_ref` given) → semantic-cache lookup → policy routing with
retry/fallback/circuit-breaker → provider call → JSON-schema validation
with one repair retry → usage accounting → **enqueue trace event** →
respond.

The hot path ends at the enqueue. Trace persistence, dashboard
aggregation and eval runs are all off-path: the trace worker drains the
queue into the store, and budget reads use in-memory counters seeded from
the ledger so no request ever scans the usage table. Shadow traffic
(G3) is also off-path: after the primary result is known, a sampled
candidate-model call is scheduled with `asyncio.create_task` and the
response never awaits it.

## Circuit breaker

Per provider (`app/routing.py`):

```
CLOSED --(N consecutive failures)--> OPEN
OPEN   --(reset window elapses)--> HALF_OPEN (exactly one probe)
HALF_OPEN --(probe succeeds)--> CLOSED (counters reset)
HALF_OPEN --(probe fails)--> OPEN (timer restarts)
```

While OPEN, calls fail fast with 503 so routing falls back immediately
instead of burning latency. Transient errors (429/5xx/timeout) get one
retry with exponential backoff per leg before falling to the next
provider. The chaos header (`X-Tomato-Chaos: fail-provider=<name>`)
forces a leg to fail; requests still succeed via the next leg — covered
by tests, including mid-stream (a stream commits to a leg only after its
first chunk arrives).

## Semantic cache: how wrong answers are prevented

- **Per-team isolation** — vectors are stored per `team_id`; lookups never
  scan another team's entries.
- **Only near-deterministic requests are cacheable** — temperature ≤ 0.3
  (configurable) or explicit `X-Tomato-Cache: allow`. Tool-call and
  streaming requests are never cached (tool results are stateful).
- **High bar + TTL** — cosine ≥ 0.92 (configurable), entries expire.
- **Auditability** — hits are traced with `cache_hit=true`, and the
  hit-rate is on the dashboard.

Embeddings use OpenAI when a key exists, else a local hashing embedding,
so the cache works fully offline.

Backends (`app/cache.py`): in-process vectors by default; on a Postgres
`DATABASE_URL` the cache switches to **pgvector** (`CACHE_BACKEND=auto`):
extension + table are created lazily, lookups run
`WHERE team_id = :team_id AND dim = :dim AND created_at > :cutoff
ORDER BY embedding <=> :vec` (cosine), so team scoping and TTL are
enforced in SQL. The embedding column is dimension-less with a stored
`dim` because hashing embeddings are 256-dim and OpenAI's are
1536-dim; add an hnsw index once one dimension is pinned (DDL comment
in `build_schema_sql`). Any pgvector failure falls back cleanly to the
in-process backend and says why in `/api/metrics` (`cache_backend`).

## Shadow traffic (G3) and A/B routing

**Shadow:** per-team config (`POST /api/shadow/config` with a candidate
model + sample rate). Sampled live requests fire a candidate-model call
off the hot path with the same redacted messages; results land in
`shadow_results` with latency, cost, exact-match and a token-F1 judge
stub. Shadow spend is accounted separately and **never counts against
team budgets**. Report: `GET /api/shadow/report` (JSON, or
`?format=markdown`), the dashboard shadow section, or
`python -m app.shadow_report`. Skipped for cache hits, streams and
tool-call responses.

**A/B:** per-team weighted split (`POST /api/ab/config`: model A/B +
`weight_a`) for unpinned `model="auto"` non-streaming requests.
Assignment is deterministic bucketing on team + prompt; an active
experiment bypasses the semantic cache so arms never serve each
other's answers. Per-arm latency/cost/error metrics:
`GET /api/ab/report` and the dashboard.

## What breaks first at 10x traffic

1. **Single-process state** — breakers and (without Redis) RPM windows
   are per-replica; cache vectors now move to pgvector on Postgres,
   and RPM/trace Redis paths exist. Breakers move to Redis next;
   shadow sampling is per-replica, which is fine statistically.
2. **SQLite write contention** — solved locally with WAL + in-memory
   spend counters (p50 went 2.8 s → 0.10 s at 50 concurrent streams);
   Postgres in Compose removes the ceiling.
3. **Provider rate limits** — fallback spreads load, but at 10x the
   gateway needs per-provider concurrency caps and queueing with
   deadlines, not just retries.
4. **Trace volume** — the queue absorbs bursts; the store needs
   partitioning/retention (ClickHouse) before traces dominate spend.

## Load test (G2) — measured locally

`python loadtest.py --concurrency 50 --requests 200`, mock provider with
0 ms artificial delay (so latency ≈ gateway overhead; in-process ASGI
transport, excludes network):

- 50 concurrent streams, 200 requests: **p50 103.7 ms, p95 142.7 ms**,
  318 req/s (event-loop queueing dominates at this concurrency).
- Single stream: **p50 3.9 ms, p95 5.1 ms** — the gateway's own overhead
  per request is ~5 ms; the 50-way number is queueing, not per-request cost.

## Run it

```bash
cp .env.example .env        # add OPENAI_API_KEY / GROQ_API_KEY for real providers
pip install -r requirements.txt
ENABLE_EVAL_HOOKS=1 uvicorn app.main:app --port 8000   # local, SQLite
# or: docker compose up --build                        # Postgres + Redis + worker

python -m app.seed_demo     # demo prompt versions + eval dataset
python -m pytest tests/ -q  # 38 tests, fully offline
python verify_live.py http://localhost:8000   # AccioJob-style live checks
python loadtest.py          # G2 numbers
python -m app.shadow_report # G3 comparison report (markdown)
python -m app.eval_runner --prompt support-reply --dataset support-golden
python -m app.mcp_server    # bonus MCP server (stdio)
```

Try it:

```bash
KEY=$(curl -s -X POST localhost:8000/api/eval/team -d '{"rpm":600}' \
  -H 'content-type: application/json' | python -c "import sys,json;print(json.load(sys.stdin)['api_key'])")
curl -X POST localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -d '{"model":"auto","messages":[{"role":"user","content":"refund for ORD-1001, call 9876543210"}]}'
curl -X POST localhost:8000/api/agent/refund -H "Authorization: Bearer $KEY" \
  -d '{"order_id":"ORD-1001","reason":"earbuds stopped working"}'
open http://localhost:8000/dashboard
```

### Test hooks (enabled with `ENABLE_EVAL_HOOKS=1`)

- `POST /api/eval/team` with optional `{"rpm","budget_inr","blocked_topics"}` → `{"api_key"}`
- `GET /api/eval/providers` → `{"providers": [...]}`
- Unknown models (e.g. `"model": "auto"`) route by team policy.
- `X-Tomato-Chaos: fail-provider=<name>` forces that provider to fail for
  the request; the gateway must still answer via fallback.

## Requirement → implementation map

| Req | Where | See it |
|---|---|---|
| M1 Gateway, streaming, tools, per-team keys | `app/main.py`, `app/providers.py` | `POST /v1/chat/completions`, tests `test_streaming_sse`, `test_tool_calls_passthrough` |
| M2 Routing, fallback, breaker, chaos | `app/routing.py` | `test_chaos_fallback_succeeds`, `test_circuit_breaker_opens_and_recovers` |
| M3 Budgets, RPM, INR accounting | `app/budgets.py`, `app/config.py` (price table) | `test_budget_429`, `test_rpm_429` |
| M4 Semantic cache | `app/cache.py` | `test_semantic_cache_hit_and_isolation`, dashboard hit-rate |
| M5 Guardrails | `app/guardrails.py` | `test_pii_redaction`, `test_blocked_topic`, `test_schema_repair_retry` |
| M6 Prompt registry + evals | `app/prompts.py`, `app/eval_runner.py` | `test_prompt_promote_without_deploy`, `test_eval_runner_compares` |
| M7 Async traces + dashboard | `app/traces.py`, `app/worker.py`, `app/dashboard.py` | `/dashboard`, `/api/metrics` |
| M8 Refund agent | `app/agent.py` | `POST /api/agent/refund`, `test_refund_agent_end_to_end` |
| G1 Admin UI | dashboard admin section + `/admin/teams` | `/dashboard` |
| G2 Load test | `loadtest.py` | numbers above |
| G3 Shadow traffic | `app/shadow.py`, `app/shadow_report.py` | `/api/shadow/report`, dashboard shadow section, `test_shadow_runs_off_path_and_reports` |
| Bonus MCP | `app/mcp_server.py` | tools: `team_spend`, `top_spending_team`, `recent_traces` |
| Bonus Hindi PII | `app/guardrails.py` (Devanagari digits, Hindi/Hinglish labels) | `test_hindi_*`, `test_hinglish_labels` |
| Bonus A/B routing | `app/ab.py` | `/api/ab/report`, `test_ab_split_and_metrics` |
| Deploy | `render.yaml`, `DEPLOY.md`, `verify_live.py` | free-tier Render blueprint + live verification |

## Tests

38 pytest tests, all offline (mock providers): auth, OpenAI response
shape, `model=auto` routing, SSE streaming, tool-call passthrough
(incl. `tool_choice`), chaos fallback, breaker open/half-open/close,
budget 429, RPM 429, PII redaction (phone/email/Aadhaar/PAN + Hindi
Devanagari digits, Hindi/Hinglish labelled fields, no false redaction
of ordinary Hindi, incl. trace previews), blocked topics, schema
repair retry, cache hit + team isolation, pgvector SQL/backend
selection/fallback (fakes, no live Postgres), shadow sampling/report/
budget-isolation, A/B split/metrics/cache-bypass, eval-hook contract,
prompt promote-without-deploy, eval comparison, refund agent
(eligible + ineligible orders), dashboard render. `verify_live.py`
repeats the contract checks against a running server (18 checks).

## Honest gaps

- **Real providers verified live**: Groq (`openai/gpt-oss-20b`) and
  Gemini (`gemini-3.5-flash-lite`) answer in production; model names
  were validated against the providers' current catalogues (the
  original `llama-3.x` / `gemini-2.0-flash` names are retired).
  `verify_live.py` passes 18/18 against the live URL. The OpenAI
  adapter follows the same wire format but is unconfigured on the
  deployment (no key); unconfigured providers degrade to mocks.
- **Docker Compose is config-validated, not boot-tested** (no Docker
  daemon in the build environment): YAML parses, the pgvector init
  script and healthchecks are wired, and the pgvector backend is
  unit-tested with fakes; a `docker compose up` on a machine with
  Docker is still the final proof.
- **Shadow judge is a stub**: token-overlap F1 measures surface
  agreement offline; it is not an LLM judge. The pipeline (sampling,
  storage, report) is judge-agnostic.
- **Shadow/A/B scope**: shadow skips streams, cache hits and
  tool-call responses; A/B covers unpinned non-streaming requests.
  Both are deliberate v1 scopes, documented in code.
- **pgvector index**: the cache table ships without an ANN index
  (dimension-less column; see the cache section) — right for this
  scale, revisit when one embedding dimension is pinned.

## Test logins / test access

No login is needed to evaluate the live deployment. With
`ENABLE_EVAL_HOOKS=1` (set on the live link):

- `POST /api/eval/team` with optional `{"rpm", "budget_inr", "blocked_topics"}`
  returns `{"api_key"}` — use it as `Authorization: Bearer <api_key>`.
- `GET /api/eval/providers` lists configured providers.
- Dashboard: `/dashboard` (no auth). API docs: `/docs`.

## Feature status

| Requirement | Status |
|---|---|
| M1 Gateway: streaming, tool calls, ≥2 providers, per-team keys | Done — Groq + Gemini live, OpenAI optional, 2 mocks |
| M2 Routing policies, fallback, retries, circuit breaker, chaos header | Done |
| M3 Per-team token/₹ budgets, per-key RPM, 429s | Done |
| M4 Semantic cache: threshold, TTL, per-team isolation, hit rate | Done (in-process / pgvector) |
| M5 Guardrails: PII redaction, blocked topics, JSON-schema repair | Done |
| M6 Prompt registry + evals, promote without deploy | Done |
| M7 Async tracing + dashboard (p50/p95, errors, spend by team) | Done |
| M8 Refund agent through the gateway on mock orders | Done |
| G1 Admin UI / G2 load test / G3 shadow traffic | Done |
| Bonus: MCP server, A/B routing, Hindi PII | Done |

## AI usage log

Built with AI coding assistance (Muse) under my direction: I specified
the architecture and requirement mapping, reviewed the generated code
module by module, and verified behaviour with the test suite
(`tests/`, 38 tests) and `verify_live.py` (18 end-to-end checks run
against the live deployment). Provider model names and timeouts were
validated against the real Groq/Gemini APIs. I can explain every module:
hot path, circuit breaker, cache safeguards and 10x failure modes are
documented above and in ARCHITECTURE.md.
