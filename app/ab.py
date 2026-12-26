"""A/B routing bonus: weighted split between two models per team, with
online per-arm metrics (latency / cost / error rate).

Assignment is deterministic bucketing: md5(team_id + redacted prompt)
-> [0,1); arm A when bucket < weight_a. The same prompt from the same
team always lands on the same arm, which keeps experiments readable
and cache behaviour sane. While an A/B test is enabled for a team the
semantic cache is bypassed for that team's requests, so one arm can
never serve the other arm's cached answer. A/B applies to
model="auto" (unpinned) non-streaming requests; a pinned model always
wins over the experiment.
"""
import hashlib
import time

from . import store
from .config import MODEL_META


def bucket_value(team_id: str, bucket_key: str) -> float:
    h = hashlib.md5(f"{team_id}:{bucket_key}".encode()).hexdigest()
    return (int(h, 16) % 10000) / 10000.0


def choose_arm(team_id: str, bucket_key: str, weight_a: float) -> str:
    return "A" if bucket_value(team_id, bucket_key) < weight_a else "B"


def get_config(team_id: str) -> dict | None:
    s = store.session()
    try:
        row = s.get(store.AbConfig, team_id)
        if row is None:
            return None
        return {"team_id": row.team_id, "model_a": row.model_a,
                "model_b": row.model_b, "weight_a": row.weight_a,
                "enabled": bool(row.enabled)}
    finally:
        s.close()


def set_config(team_id: str, model_a: str, model_b: str, weight_a: float,
               enabled: bool = True) -> dict:
    for m in (model_a, model_b):
        if m not in MODEL_META:
            raise ValueError(f"unknown model: {m}")
    weight_a = min(1.0, max(0.0, float(weight_a)))
    s = store.session()
    try:
        row = s.get(store.AbConfig, team_id)
        if row is None:
            row = store.AbConfig(team_id=team_id)
            s.add(row)
        row.model_a, row.model_b = model_a, model_b
        row.weight_a = weight_a
        row.enabled = bool(enabled)
        row.updated_at = time.time()
        s.commit()
        return get_config(team_id)
    finally:
        s.close()


def decide(team_id: str, bucket_key: str) -> tuple[str, str] | None:
    """Return (arm, model) if an enabled A/B test covers this team."""
    cfg = get_config(team_id)
    if not cfg or not cfg["enabled"]:
        return None
    arm = choose_arm(team_id, bucket_key, cfg["weight_a"])
    return arm, cfg["model_a"] if arm == "A" else cfg["model_b"]


def record_event(team_id: str, arm: str, model: str, latency_ms: float,
                 cost_inr: float, error: bool = False):
    s = store.session()
    try:
        s.add(store.AbEvent(team_id=team_id, arm=arm, model=model,
                            latency_ms=round(latency_ms, 2),
                            cost_inr=cost_inr, error=bool(error)))
        s.commit()
    finally:
        s.close()


def report(team_id: str | None = None) -> dict:
    s = store.session()
    try:
        q = s.query(store.AbEvent)
        if team_id:
            q = q.filter(store.AbEvent.team_id == team_id)
        rows = q.order_by(store.AbEvent.created_at.desc()).limit(5000).all()
        arms = {}
        for arm in ("A", "B"):
            rs = [r for r in rows if r.arm == arm]
            n = len(rs)
            arms[arm] = {
                "requests": n,
                "models": sorted({r.model for r in rs if r.model}),
                "avg_latency_ms": round(sum(r.latency_ms for r in rs) / n, 2) if n else 0.0,
                "avg_cost_inr": round(sum(r.cost_inr for r in rs) / n, 6) if n else 0.0,
                "error_rate": round(sum(1 for r in rs if r.error) / n, 4) if n else 0.0,
            }
        return {"scope": team_id or "all teams", "arms": arms,
                "total_requests": len(rows)}
    finally:
        s.close()
