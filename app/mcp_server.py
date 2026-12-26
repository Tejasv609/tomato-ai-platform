"""Bonus: MCP server over the platform (stdio, JSON-RPC).

Exposes spend/usage questions as MCP tools:
  - team_spend(team_name?)  -> spend by team (INR)
  - top_spending_team(days) -> which team spent the most recently
  - cache_stats()           -> semantic-cache hit rate
  - provider_health()       -> circuit-breaker states

Run: python -m app.mcp_server   (speaks MCP over stdio)
Implemented with the stdlib only (JSON-RPC 2.0 framing) so it works
without extra dependencies; tools read the same store the gateway writes.
"""
import json
import sys
import time

from sqlalchemy import func

from . import store


def _spend_rows(since: float = 0.0):
    s = store.session()
    try:
        rows = (s.query(store.Usage.team_id,
                        func.coalesce(func.sum(store.Usage.cost_inr), 0.0),
                        func.count(store.Usage.id))
                .filter(store.Usage.created_at >= since)
                .group_by(store.Usage.team_id).all())
        teams = {t.id: t.name for t in s.query(store.Team).all()}
        return [{"team": teams.get(tid, tid), "team_id": tid,
                 "spend_inr": round(float(v), 4), "requests": int(n)}
                for tid, v, n in rows]
    finally:
        s.close()


TOOLS = {
    "team_spend": {
        "description": "Spend (INR) and request count per team, all time.",
        "inputSchema": {"type": "object", "properties": {}},
        "fn": lambda args: {"teams": _spend_rows()},
    },
    "top_spending_team": {
        "description": "Which team spent the most in the last N days (default 1 = yesterday-ish window).",
        "inputSchema": {"type": "object", "properties": {
            "days": {"type": "number", "default": 1}}},
        "fn": lambda args: {"top": max(
            _spend_rows(time.time() - float(args.get("days", 1)) * 86400),
            key=lambda r: r["spend_inr"], default=None)},
    },
    "recent_traces": {
        "description": "Most recent gateway traces (provider, model, cost, latency, status).",
        "inputSchema": {"type": "object", "properties": {
            "limit": {"type": "integer", "default": 10}}},
        "fn": lambda args: {"traces": _recent(int(args.get("limit", 10)))},
    },
}


def _recent(limit: int):
    s = store.session()
    try:
        rows = (s.query(store.Trace).order_by(store.Trace.created_at.desc())
                .limit(limit).all())
        return [{"provider": t.provider, "model": t.model, "cost_inr": t.cost_inr,
                 "latency_ms": round(t.latency_ms or 0, 1), "status": t.status,
                 "cache_hit": t.cache_hit, "fallback": t.fallback_used} for t in rows]
    finally:
        s.close()


def handle(msg: dict) -> dict | None:
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tomato-platform", "version": "1.0.0"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": n, "description": t["description"], "inputSchema": t["inputSchema"]}
            for n, t in TOOLS.items()]}}
    if method == "tools/call":
        params = msg.get("params") or {}
        tool = TOOLS.get(params.get("name"))
        if not tool:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32602, "message": "unknown tool"}}
        result = tool["fn"](params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "content": [{"type": "text", "text": json.dumps(result)}]}}
    if mid is not None:
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": -32601, "message": f"method not found: {method}"}}
    return None


def main():
    store.init_db()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
