# Tomato AI Platform — Architecture

## System diagram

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
        GROQ[Groq]
        GEM[Gemini]
        OAI[OpenAI optional]
        MOCK[Mock x2 - offline tests]
    end
    subgraph control [Control plane]
        REG[Prompt registry + evals]
        DASH[Dashboard]
        MCP[MCP server]
    end
    subgraph data [Data]
        DB[(SQLite / Postgres+pgvector)]
        Q[Async trace queue]
    end
    A --> AUTH
    AG --> AUTH
    ROUTE --> GROQ
    ROUTE --> GEM
    ROUTE --> OAI
    ROUTE --> MOCK
    gw --> Q --> DB
    REG --> DB
    DASH --> DB
    MCP --> DB
```

## Request lifecycle (hot path)

1. **Auth + limits** — per-team API key, per-key RPM window, per-team
   token/₹ budget check. Violations return OpenAI-shaped 429s before any
   provider spend.
2. **Guardrails in** — PII redaction (phone, email, Aadhaar, PAN, plus
   Hindi/Devanagari digits) and blocked-topic policy run before the
   provider call and before anything is logged.
3. **Semantic cache** — embedding similarity lookup scoped per team, with
   configurable threshold and TTL. A hit short-circuits the provider.
4. **Routing** — policy (cheapest / fastest / best quality) picks the
   model; retries with backoff, automatic fallback on 429/5xx/timeout,
   and a circuit breaker per provider. The `X-Tomato-Chaos:
   fail-provider=<name>` header forces a provider failure so fallback
   is testable end-to-end.
5. **Guardrails out** — JSON-schema validation of structured output with
   one automatic repair retry.
6. **Accounting + tracing (async)** — usage is charged against the team
   budget from provider-reported token counts; the trace is queued and
   written off the hot path, feeding the dashboard (p50/p95 latency,
   error rate, spend by team).

The hot path ends at the provider response; tracing, eval runs, shadow
comparisons and dashboard aggregation are all asynchronous.

## Data model

| Table | Purpose |
|---|---|
| `teams` | Per-team API keys, RPM limit, token/₹ budgets, blocked topics, routing policy |
| `usage_events` | Per-request token counts and ₹ cost, charged to the team |
| `traces` | Async request traces (redacted previews only) for dashboard/metrics |
| `cache_entries` | Semantic cache: embedding, response, team scope, TTL expiry |
| `prompts` / `prompt_versions` | Versioned prompt registry with variables; promote without deploy |
| `eval_datasets` / `eval_runs` | Eval cases and runs comparing prompt v1 vs v2 across 2 models (accuracy, latency, cost) |
| `shadow_comparisons` | Shadow-traffic candidate vs primary responses |
| `ab_assignments` / `ab_metrics` | A/B routing splits and online metrics |
| `orders` | Mock orders DB for the refund reference agent |

SQLite for single-process deploys; Postgres + pgvector when
`DATABASE_URL` is set (Docker Compose brings up gateway, trace worker,
eval runner, Postgres and Redis).

## Trade-offs

- **One OpenAI-compatible adapter for all providers.** Groq, Gemini and
  OpenAI all expose OpenAI-shaped endpoints, so routing/fallback logic
  is written once; provider quirks (retired model names, slow models)
  are handled in config, not code paths.
- **Mocks as first-class providers.** Two deterministic mocks make the
  whole platform testable offline and give chaos/fallback tests a
  second leg to land on; in production the same code path serves real
  providers.
- **Cache correctness over hit rate.** High similarity threshold,
  per-team isolation, TTL, and never caching tool-call or
  schema-constrained responses — a wrong cached answer is worse than a
  miss.
- **Budgets enforced pre-flight, settled post-flight.** The check runs
  before spend using the team's remaining budget; the charge uses
  provider-reported usage so accounting matches provider counts.
- **Single-process fallback.** The deployed instance runs one process
  with SQLite so it fits a free tier; the Compose topology splits
  worker/eval/Postgres/Redis for scale. What breaks first at 10x is
  covered in README.md.
