# Walkthrough prep — Tomato AI Platform

The brief names four walkthrough probes. Answers below are specific to
this codebase; file/function references included.

## 1. "Where does the hot path end?"

At the trace enqueue in `chat_completions` (`app/main.py`). The request
thread does: auth → RPM → budget (in-memory counters, no table scans) →
blocked topics → redaction → cache lookup → routing → provider → schema
validation → usage write → `trace_queue.emit(...)` → respond. Everything
expensive or failure-prone after that — trace persistence
(`app/worker.py` draining Redis Streams / the in-memory queue), dashboard
aggregation (`app/dashboard.py`), eval runs (`app/eval_runner.py`) — is
off-path. If the trace store dies, requests still succeed; traces queue
up. The one synchronous write on-path is the usage row, because budget
enforcement must be correct for the *next* request; even that reads
through in-memory counters (`app/budgets.py`) so reads never scan.

Demo: kill the trace worker in Compose, keep chatting, restart it —
traces appear. The load test shows the cost of getting this wrong:
before WAL + counters, 50 concurrent streams ran p50 ≈ 2.8 s; after,
p50 ≈ 0.10 s, single-stream overhead p95 ≈ 5 ms.

Shadow traffic sits on the same side of that line: `ShadowManager`
(`app/shadow.py`) schedules the candidate call with
`asyncio.create_task` after the primary result is known, and the
response returns without awaiting it. A shadow failure is recorded as
a `status=error` comparison row — it can never fail or slow the user
request. The one thing shadow shares with the hot path is the
already-redacted message list, so it adds no PII exposure. A/B
assignment is a hash lookup on the hot path (microseconds), but its
metric write happens after the response path's accounting, like the
usage row.

## 2. "How does the circuit breaker open and close?"

`CircuitBreaker` in `app/routing.py`. Closed: failures increment a
consecutive-failure counter (success resets it). At the threshold
(default 3) it opens and records `opened_at`. Open: `allow()` returns
False, so `Router.execute` skips the leg instantly and falls back — no
latency burned on a dead provider. After `BREAKER_RESET_SECONDS`
(default 30 s) the next `allow()` flips it to half-open and admits
exactly one probe (`_probe_in_flight` blocks concurrent probes). Probe
success → closed, counters reset. Probe failure → open again, timer
restarts. The chaos header drives the same path: `fail-provider=mock`
calls `breaker.on_failure()` and the request lands on `mock2` — see
`test_chaos_fallback_succeeds` and
`test_circuit_breaker_opens_and_recovers`.

Streaming nuance worth mentioning: a stream commits to a leg only after
its first chunk arrives (`_stream_response` in `app/main.py`), so a
provider dying at connect time still falls back; a provider dying
mid-stream cannot be transparently resumed — the client gets the partial
stream, which is the honest behaviour.

## 3. "How do you stop the cache from serving a wrong answer?"

Four layers (`app/cache.py`, policy in the module docstring):

1. **Isolation** — entries keyed by `team_id`; lookups never scan other
   teams (test: same prompt, second team does not hit).
2. **Cacheability gate** — only temperature ≤ 0.3 (or explicit
   `X-Tomato-Cache: allow`); tool-call and streaming requests are never
   cached because tool results are stateful and streams are interactive.
3. **Threshold + TTL** — cosine ≥ 0.92 default, entries expire; the
   hashing-embedding fallback is deterministic so behaviour is identical
   offline and in tests.
4. **Audit** — hits are traced (`cache_hit=true`) and the hit-rate is a
   dashboard metric, so a wrong serve is discoverable and the threshold
   is tunable per deployment.

Residual risk to name honestly: semantic similarity is not semantic
equivalence ("refund window for earbuds" vs "refund window for
keyboards" can score high). The mitigations are the high threshold, the
deterministic-request gate, and TTL — plus per-team isolation bounds the
blast radius to the team that asked the original question.

On Postgres the same guarantees are enforced in SQL, not convention:
the pgvector lookup is `WHERE team_id = :team_id AND dim = :dim AND
created_at > :cutoff ORDER BY embedding <=> :vec LIMIT 1`
(`build_lookup_sql` in `app/cache.py`), so cross-team reads are
impossible at the query level and TTL is a predicate, not a cleanup
job. The `dim` filter exists because hashing embeddings (256) and
OpenAI embeddings (1536) must never be compared. If pgvector is
unavailable the backend falls back to in-process with identical
semantics and reports why in `/api/metrics`. One more guard: while a
team has an active A/B test, its requests bypass the cache entirely,
so arm B can never be served arm A's cached answer.

## 4. "What breaks first at 10x traffic?"

In order:

1. **Per-replica state** — breakers and (without Redis) RPM windows
   live in process memory; cache vectors now live in pgvector on
   Postgres, and Redis paths exist for RPM and traces. Breakers move
   to Redis next. Until then, replicas would disagree about breaker
   state — survivable, not correct. Shadow sampling is per-replica
   too, which is statistically fine (each replica samples its own
   traffic at the configured rate) but means shadow load scales with
   replica count — at 10x, cap shadow with a global token bucket so
   evaluation traffic can never crowd out primary provider quota.
2. **Database write throughput** — every request writes usage + trace.
   SQLite needed WAL + counters locally; Postgres in Compose handles
   this tier, but traces eventually want partitioning or ClickHouse.
3. **Provider quotas** — fallback spreads load across providers, but at
   10x the binding constraint is provider RPM/TPM. Next step:
   per-provider concurrency caps + a deadline-aware queue in front of
   routing, so overload sheds with clear 429s instead of cascading
   retries.
4. **Retry amplification** — retries are capped (one per leg) and the
   breaker fails fast, but under a partial outage, 40 teams retrying
   into the surviving provider is exactly how a brownout becomes an
   outage; jittered backoff and per-team retry budgets are the fix.

## Likely follow-ups

- **"Why is accounting trustworthy?"** — cost is computed from the
  provider's own `usage` fields × the price table × `USD_INR_RATE`
  (`budgets.cost_inr`); cache hits record ₹0. Budget checks happen
  before the provider call, so an exhausted team never spends.
- **"How do prompts ship without a deploy?"** — `prompts.active_version`
  is a pointer; `POST /api/prompts/{name}/promote` flips it and the next
  request renders the new template (`app/prompts.py`,
  `test_prompt_promote_without_deploy`). Evals compare versions × models
  on accuracy/latency/cost before promotion.
- **"Show me PII never reaching a provider."** — redaction runs on a
  deep copy before routing, and traces store only the redacted preview;
  `test_pii_redaction` asserts raw values appear in neither the provider
  echo nor trace previews.
- **"What if both providers are down?"** — every leg fails → 502
  `provider_error` with the last error; breakers keep subsequent calls
  fast-failing until probes succeed.
- **"How do you evaluate a new model safely?"** — shadow traffic (G3):
  configure a candidate + sample rate per team
  (`POST /api/shadow/config`); sampled requests mirror to the
  candidate off-path, and `/api/shadow/report` compares latency, cost,
  error rate, exact-match and a token-F1 judge stub. Shadow spend is
  stored on the comparison row only — never in the usage ledger — so
  evaluation cannot burn a team's budget (asserted in
  `test_shadow_spend_never_touches_team_budget`). The judge is
  honestly a stub; swapping in an LLM judge changes one function.
- **"Does PII redaction work in Hindi?"** — yes: detection runs on a
  length-preserving copy with Devanagari digits (०-९) normalised to
  ASCII, so `+९१ ९८७६५४३२१०` and `१२३४ ५६७८ ९०१२` redact like their
  ASCII forms. Hindi-labelled fields (फोन/मोबाइल/आधार/पैन/ईमेल/
  खाता) and Hinglish ("mera mobile number hai …") redact only when a
  PII-shaped value follows, so "मेरा फोन अच्छा है" passes untouched —
  both directions are tested.
- **"How would you roll a model out gradually?"** — A/B routing:
  weighted split with deterministic bucketing (same team + prompt →
  same arm), per-arm latency/cost/error on `/api/ab/report`, cache
  bypassed during the experiment so arms stay clean, pinned models
  always win over the experiment.
