"""Observability dashboard + minimal admin UI (M7 dashboard, G1).

Server-rendered HTML (no JS build step): p50/p95 latency, error rate,
spend by team, cache hit rate, recent traces, and an admin section for
teams/keys/budgets/policies.
"""
import statistics

from sqlalchemy import func

from . import ab as ab_mod
from . import shadow as shadow_mod
from . import store


def _pct(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(q * len(values)))
    return round(values[idx], 2)


def metrics(cache) -> dict:
    s = store.session()
    try:
        traces = s.query(store.Trace).order_by(store.Trace.created_at.desc()).limit(500).all()
        latencies = [t.latency_ms for t in traces if t.status == "ok"]
        errors = sum(1 for t in traces if t.status not in ("ok",))
        spend_rows = (s.query(store.Usage.team_id,
                              func.coalesce(func.sum(store.Usage.cost_inr), 0.0))
                      .group_by(store.Usage.team_id).all())
        teams = {t.id: t.name for t in s.query(store.Team).all()}
        return {
            "requests": len(traces),
            "p50_latency_ms": _pct(latencies, 0.50),
            "p95_latency_ms": _pct(latencies, 0.95),
            "error_rate": round(errors / len(traces), 4) if traces else 0.0,
            "cache_hit_rate": cache.hit_rate,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "cache_backend": cache.backend_name,
            "shadow": shadow_mod.report()["totals"],
            "ab": ab_mod.report()["arms"],
            "spend_by_team": [
                {"team_id": tid, "team": teams.get(tid, tid), "spend_inr": round(float(v), 4)}
                for tid, v in spend_rows
            ],
            "recent_traces": [
                {"id": t.id[:8], "team": teams.get(t.team_id, t.team_id),
                 "provider": t.provider, "model": t.model,
                 "tokens": (t.prompt_tokens or 0) + (t.completion_tokens or 0),
                 "cost_inr": t.cost_inr, "latency_ms": round(t.latency_ms or 0, 1),
                 "cache_hit": t.cache_hit, "fallback": t.fallback_used,
                 "status": t.status, "preview": (t.redacted_preview or "")[:80]}
                for t in traces[:25]
            ],
        }
    finally:
        s.close()


def render_dashboard(cache) -> str:
    m = metrics(cache)
    spend_rows = "".join(
        f"<tr><td>{r['team']}</td><td>₹{r['spend_inr']}</td></tr>" for r in m["spend_by_team"])
    trace_rows = "".join(
        f"<tr><td>{t['id']}</td><td>{t['team']}</td><td>{t['provider']}/{t['model']}</td>"
        f"<td>{t['tokens']}</td><td>₹{t['cost_inr']}</td><td>{t['latency_ms']}</td>"
        f"<td>{'hit' if t['cache_hit'] else '-'}</td><td>{'yes' if t['fallback'] else '-'}</td>"
        f"<td>{t['status']}</td><td>{t['preview']}</td></tr>"
        for t in m["recent_traces"])
    s = store.session()
    try:
        teams = s.query(store.Team).all()
        team_rows = "".join(
            f"<tr><td>{t.name}</td><td>{t.id}</td><td>{t.policy}</td>"
            f"<td>₹{t.budget_inr}</td><td>{', '.join(t.blocked_topics or [])}</td></tr>"
            for t in teams)
    finally:
        s.close()
    return f"""<!DOCTYPE html><html><head><title>Tomato AI Platform</title>
<style>body{{font-family:system-ui;margin:2rem}}table{{border-collapse:collapse;margin:1rem 0}}
td,th{{border:1px solid #ccc;padding:4px 8px;font-size:14px}}.cards{{display:flex;gap:1rem}}
.card{{border:1px solid #ccc;border-radius:8px;padding:1rem;min-width:150px}}</style></head>
<body><h1>Tomato AI Platform — gateway dashboard</h1>
<div class="cards">
<div class="card"><b>Requests</b><br>{m['requests']}</div>
<div class="card"><b>p50 latency</b><br>{m['p50_latency_ms']} ms</div>
<div class="card"><b>p95 latency</b><br>{m['p95_latency_ms']} ms</div>
<div class="card"><b>Error rate</b><br>{m['error_rate']}</div>
<div class="card"><b>Cache hit rate</b><br>{m['cache_hit_rate']} ({m['cache_hits']} hits)</div>
<div class="card"><b>Cache backend</b><br>{m['cache_backend']}</div>
<div class="card"><b>Shadow comparisons</b><br>{m['shadow']['comparisons']} (exact-match {m['shadow']['exact_match_rate']})</div>
</div>
<h2>Shadow traffic (G3) — primary vs candidate</h2>
<table><tr><th></th><th>Primary</th><th>Shadow</th></tr>
<tr><td>Models</td><td>{', '.join(m['shadow']['primary_models']) or '-'}</td><td>{', '.join(m['shadow']['shadow_models']) or '-'}</td></tr>
<tr><td>Avg latency (ms)</td><td>{m['shadow']['avg_primary_latency_ms']}</td><td>{m['shadow']['avg_shadow_latency_ms']}</td></tr>
<tr><td>Avg cost (₹/req)</td><td>{m['shadow']['avg_primary_cost_inr']}</td><td>{m['shadow']['avg_shadow_cost_inr']}</td></tr>
<tr><td>Error rate</td><td>-</td><td>{m['shadow']['shadow_error_rate']}</td></tr></table>
<p>Exact-match rate {m['shadow']['exact_match_rate']} · avg judge score (token-F1 stub) {m['shadow']['avg_judge_score']} · total shadow spend ₹{m['shadow']['total_shadow_cost_inr']} (accounted separately, never in team budgets). Full report: <code>/api/shadow/report</code></p>
<h2>A/B routing</h2>
<table><tr><th>Arm</th><th>Models</th><th>Requests</th><th>Avg latency (ms)</th><th>Avg cost (₹)</th><th>Error rate</th></tr>
<tr><td>A</td><td>{', '.join(m['ab']['A']['models']) or '-'}</td><td>{m['ab']['A']['requests']}</td><td>{m['ab']['A']['avg_latency_ms']}</td><td>{m['ab']['A']['avg_cost_inr']}</td><td>{m['ab']['A']['error_rate']}</td></tr>
<tr><td>B</td><td>{', '.join(m['ab']['B']['models']) or '-'}</td><td>{m['ab']['B']['requests']}</td><td>{m['ab']['B']['avg_latency_ms']}</td><td>{m['ab']['B']['avg_cost_inr']}</td><td>{m['ab']['B']['error_rate']}</td></tr></table>
<h2>Spend by team</h2><table><tr><th>Team</th><th>Spend</th></tr>{spend_rows}</table>
<h2>Admin — teams, budgets, policies</h2>
<table><tr><th>Name</th><th>ID</th><th>Policy</th><th>Budget</th><th>Blocked topics</th></tr>{team_rows}</table>
<form method="post" action="/admin/teams">
<input name="name" placeholder="Team name" required>
<select name="policy"><option>cheapest</option><option>fastest</option><option>best_quality</option></select>
<input name="budget_inr" placeholder="Budget ₹" value="100000">
<input name="rpm" placeholder="RPM" value="600">
<button type="submit">Create team + key</button></form>
<h2>Recent traces</h2>
<table><tr><th>ID</th><th>Team</th><th>Provider/Model</th><th>Tokens</th><th>Cost</th>
<th>Latency ms</th><th>Cache</th><th>Fallback</th><th>Status</th><th>Redacted preview</th></tr>
{trace_rows}</table>
</body></html>"""
