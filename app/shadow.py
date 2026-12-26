"""G3 shadow traffic: evaluate a candidate model on live traffic without
touching the user response.

Contract (the walkthrough probes this):
- OFF the hot path: the shadow call is scheduled with
  asyncio.create_task AFTER the primary result is known; the response
  never awaits it, and a shadow failure can never fail a request.
- NO budget impact: shadow spend is recorded on the ShadowResult row
  only — never in the Usage ledger — so budgets/RPM accounting for the
  team are exactly as if shadow did not exist. Shadow cost is still
  visible in the report, accounted separately and labelled as such.
- Same redacted messages as the primary (guardrails already ran), so
  shadow traffic gets no extra PII exposure.
- Skipped for cache hits (no live primary to compare), streaming
  requests, and tool-call responses (no text to compare) in this build.

Comparison: latency, cost, error rate, normalised exact-match, and a
deterministic judge stub (token-overlap F1 between primary and shadow
text). The stub is honest about being a stub: it measures surface
agreement offline; a real LLM judge can replace judge_score() without
changing the pipeline.
"""
import asyncio
import random
import re
import time

from . import budgets, store
from .config import MODEL_META
from .providers import ProviderError


def should_sample(sample_rate: float, value: float | None = None) -> bool:
    """Pure sampling decision (value injectable for tests)."""
    if sample_rate <= 0:
        return False
    if sample_rate >= 1:
        return True
    v = random.random() if value is None else value
    return v < sample_rate


def _normalise_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def exact_match(a: str | None, b: str | None) -> bool:
    return _normalise_text(a) == _normalise_text(b)


def judge_score(primary: str | None, shadow: str | None) -> float:
    """Judge stub: token-overlap F1 (0..1). Deterministic and offline."""
    pa = set(re.findall(r"[a-z0-9]+", _normalise_text(primary)))
    pb = set(re.findall(r"[a-z0-9]+", _normalise_text(shadow)))
    if not pa and not pb:
        return 1.0
    if not pa or not pb:
        return 0.0
    overlap = len(pa & pb)
    precision = overlap / len(pb)
    recall = overlap / len(pa)
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)


def get_config(team_id: str) -> dict | None:
    s = store.session()
    try:
        row = s.get(store.ShadowConfig, team_id)
        if row is None:
            return None
        return {"team_id": row.team_id, "candidate_model": row.candidate_model,
                "candidate_provider": MODEL_META.get(row.candidate_model, {}).get("provider"),
                "sample_rate": row.sample_rate, "enabled": bool(row.enabled)}
    finally:
        s.close()


def set_config(team_id: str, candidate_model: str, sample_rate: float,
               enabled: bool = True) -> dict:
    if candidate_model not in MODEL_META:
        raise ValueError(f"unknown candidate model: {candidate_model}")
    sample_rate = min(1.0, max(0.0, float(sample_rate)))
    s = store.session()
    try:
        row = s.get(store.ShadowConfig, team_id)
        if row is None:
            row = store.ShadowConfig(team_id=team_id)
            s.add(row)
        row.candidate_model = candidate_model
        row.sample_rate = sample_rate
        row.enabled = bool(enabled)
        row.updated_at = time.time()
        s.commit()
        return get_config(team_id)
    finally:
        s.close()


class ShadowManager:
    """Schedules and tracks fire-and-forget shadow calls."""

    def __init__(self, providers: dict):
        self.providers = providers
        self._tasks: set[asyncio.Task] = set()
        self.scheduled = 0

    def maybe_schedule(self, *, team_id: str, safe_messages: list,
                       primary_provider: str, primary_model: str,
                       primary_result: dict, primary_latency_ms: float,
                       preview: str = "") -> bool:
        """Schedule a shadow call if the team's config samples this
        request in. Returns True if scheduled. Never raises."""
        try:
            cfg = get_config(team_id)
            if not cfg or not cfg["enabled"]:
                return False
            if cfg["candidate_model"] == primary_model:
                return False  # shadowing the same model compares nothing
            if not should_sample(cfg["sample_rate"]):
                return False
            task = asyncio.get_running_loop().create_task(self._run(
                team_id=team_id, safe_messages=safe_messages,
                primary_provider=primary_provider, primary_model=primary_model,
                primary_result=primary_result,
                primary_latency_ms=primary_latency_ms,
                candidate_model=cfg["candidate_model"], preview=preview))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            self.scheduled += 1
            return True
        except Exception:
            return False  # shadow must never break the request path

    async def _run(self, *, team_id, safe_messages, primary_provider,
                   primary_model, primary_result, primary_latency_ms,
                   candidate_model, preview):
        pname = MODEL_META[candidate_model]["provider"]
        provider = self.providers.get(pname)
        usage = primary_result.get("usage") or {}
        p_tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        p_cost = budgets.cost_inr(primary_model, int(usage.get("prompt_tokens", 0)),
                                  int(usage.get("completion_tokens", 0)))
        started = time.monotonic()
        status, error, s_cost, s_tokens, em, js = "ok", "", 0.0, 0, False, 0.0
        try:
            if provider is None or not getattr(provider, "configured", True):
                raise ProviderError(503, f"shadow provider {pname} not configured")
            result = await provider.complete(messages=safe_messages,
                                             model=candidate_model)
            s_usage = result.get("usage") or {}
            s_tokens = int(s_usage.get("prompt_tokens", 0)) + int(s_usage.get("completion_tokens", 0))
            s_cost = budgets.cost_inr(candidate_model,
                                      int(s_usage.get("prompt_tokens", 0)),
                                      int(s_usage.get("completion_tokens", 0)))
            em = exact_match(primary_result.get("content"), result.get("content"))
            js = judge_score(primary_result.get("content"), result.get("content"))
        except Exception as e:  # ProviderError or anything else: record, never raise
            status, error = "error", str(getattr(e, "message", e))[:300]
        latency = (time.monotonic() - started) * 1000
        s = store.session()
        try:
            s.add(store.ShadowResult(
                team_id=team_id, primary_provider=primary_provider,
                primary_model=primary_model, shadow_provider=pname,
                shadow_model=candidate_model,
                primary_latency_ms=round(primary_latency_ms, 2),
                shadow_latency_ms=round(latency, 2),
                primary_cost_inr=p_cost, shadow_cost_inr=s_cost,
                primary_tokens=p_tokens, shadow_tokens=s_tokens,
                exact_match=em, judge_score=js, status=status, error=error,
                primary_preview=(preview or "")[:200]))
            s.commit()
        finally:
            s.close()

    async def drain(self):
        """Await all in-flight shadow calls (tests / graceful shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


def _aggregate(rows) -> dict:
    n = len(rows)
    ok = [r for r in rows if r.status == "ok"]
    def avg(vals):
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    return {
        "comparisons": n,
        "shadow_errors": n - len(ok),
        "shadow_error_rate": round((n - len(ok)) / n, 4) if n else 0.0,
        "exact_match_rate": round(sum(1 for r in ok if r.exact_match) / len(ok), 4) if ok else 0.0,
        "avg_judge_score": avg([r.judge_score for r in ok]),
        "avg_primary_latency_ms": avg([r.primary_latency_ms for r in rows]),
        "avg_shadow_latency_ms": avg([r.shadow_latency_ms for r in rows]),
        "avg_primary_cost_inr": avg([r.primary_cost_inr for r in rows]),
        "avg_shadow_cost_inr": avg([r.shadow_cost_inr for r in rows]),
        "total_shadow_cost_inr": round(sum(r.shadow_cost_inr for r in rows), 6),
        "primary_models": sorted({r.primary_model for r in rows if r.primary_model}),
        "shadow_models": sorted({r.shadow_model for r in rows if r.shadow_model}),
    }


def report(team_id: str | None = None) -> dict:
    s = store.session()
    try:
        q = s.query(store.ShadowResult)
        if team_id:
            q = q.filter(store.ShadowResult.team_id == team_id)
        rows = q.order_by(store.ShadowResult.created_at.desc()).limit(1000).all()
        teams = {t.id: t.name for t in s.query(store.Team).all()}
        by_team = {}
        for r in rows:
            by_team.setdefault(r.team_id, []).append(r)
        return {
            "scope": team_id or "all teams",
            "totals": _aggregate(rows),
            "by_team": [
                {"team_id": tid, "team": teams.get(tid, tid), **_aggregate(rs)}
                for tid, rs in sorted(by_team.items())],
            "recent": [
                {"team": teams.get(r.team_id, r.team_id),
                 "primary": f"{r.primary_provider}/{r.primary_model}",
                 "shadow": f"{r.shadow_provider}/{r.shadow_model}",
                 "primary_latency_ms": r.primary_latency_ms,
                 "shadow_latency_ms": r.shadow_latency_ms,
                 "primary_cost_inr": r.primary_cost_inr,
                 "shadow_cost_inr": r.shadow_cost_inr,
                 "exact_match": r.exact_match, "judge_score": r.judge_score,
                 "status": r.status, "preview": (r.primary_preview or "")[:80]}
                for r in rows[:20]],
            "note": ("Shadow spend is accounted separately (shadow_results) and "
                     "never counts against team budgets. judge_score is a "
                     "deterministic token-F1 stub, not an LLM judge."),
        }
    finally:
        s.close()


def report_markdown(rep: dict) -> str:
    t = rep["totals"]
    lines = [
        "# Shadow traffic report",
        "",
        f"Scope: {rep['scope']} · comparisons: {t['comparisons']} · "
        f"shadow error rate: {t['shadow_error_rate']}",
        "",
        "| Metric | Primary | Shadow |",
        "|---|---|---|",
        f"| Models | {', '.join(t['primary_models']) or '-'} | {', '.join(t['shadow_models']) or '-'} |",
        f"| Avg latency (ms) | {t['avg_primary_latency_ms']} | {t['avg_shadow_latency_ms']} |",
        f"| Avg cost (₹/req) | {t['avg_primary_cost_inr']} | {t['avg_shadow_cost_inr']} |",
        "",
        f"- Exact-match rate: {t['exact_match_rate']}",
        f"- Avg judge score (token-F1 stub): {t['avg_judge_score']}",
        f"- Total shadow spend (separate accounting, not in team budgets): "
        f"₹{t['total_shadow_cost_inr']}",
        "",
        f"_{rep['note']}_",
    ]
    return "\n".join(lines)
