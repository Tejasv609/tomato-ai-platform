"""Gateway contract + behaviour tests. Offline: mock providers only."""
import json
import os
import sys
import time

os.environ["ENABLE_EVAL_HOOKS"] = "1"
os.environ["DATABASE_URL"] = "sqlite:///./test_tomato.db"
os.environ["BREAKER_RESET_SECONDS"] = "0.3"
os.environ["BREAKER_FAILURE_THRESHOLD"] = "2"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import pytest
import pytest_asyncio

from app.main import create_app


@pytest_asyncio.fixture
async def client():
    if os.path.exists("test_tomato.db"):
        os.remove("test_tomato.db")
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        c.app = app
        yield c


async def make_team(client, **kw):
    r = await client.post("/api/eval/team", json=kw)
    assert r.status_code == 200
    return r.json()["api_key"]


def auth(key):
    return {"Authorization": f"Bearer {key}"}


async def chat(client, key, **kw):
    body = {"model": "auto",
            "messages": [{"role": "user", "content": "hello tomato"}]}
    body.update(kw)
    return await client.post("/v1/chat/completions", json=body, headers=auth(key))


# --- auth -------------------------------------------------------------------
@pytest.mark.asyncio
async def test_auth_required(client):
    r = await client.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert r.status_code == 401
    r = await chat(client, "sk-tomato-bogus")
    assert r.status_code == 401


@pytest.mark.asyncio
async def test_basic_completion_shape(client):
    key = await make_team(client)
    r = await chat(client, key)
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"]
    assert data["usage"]["prompt_tokens"] > 0


@pytest.mark.asyncio
async def test_model_auto_routes(client):
    key = await make_team(client)
    r = await chat(client, key, model="auto")
    assert r.status_code == 200
    assert r.json()["model"].startswith("tomato-mock")


# --- streaming ---------------------------------------------------------------
@pytest.mark.asyncio
async def test_streaming_sse(client):
    key = await make_team(client)
    async with client.stream("POST", "/v1/chat/completions",
                             json={"model": "auto", "stream": True,
                                   "messages": [{"role": "user", "content": "stream please"}]},
                             headers=auth(key)) as r:
        assert r.status_code == 200
        body = "".join([chunk async for chunk in r.aiter_text()])
    assert "chat.completion.chunk" in body
    assert body.strip().endswith("[DONE]")


# --- tool calls --------------------------------------------------------------
@pytest.mark.asyncio
async def test_tool_calls_passthrough(client):
    key = await make_team(client)
    tools = [{"type": "function", "function": {
        "name": "lookup_order", "description": "x",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]
    r = await chat(client, key, tools=tools,
                   messages=[{"role": "user", "content": "refund for ORD-1001 please"}])
    assert r.status_code == 200
    msg = r.json()["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "lookup_order"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"])["order_id"] == "ORD-1001"


# --- chaos + fallback + breaker ----------------------------------------------
@pytest.mark.asyncio
async def test_chaos_fallback_succeeds(client):
    key = await make_team(client)
    r = await client.post("/v1/chat/completions",
                          json={"model": "tomato-mock-1",
                                "messages": [{"role": "user", "content": "hi"}]},
                          headers={**auth(key), "X-Tomato-Chaos": "fail-provider=mock"})
    assert r.status_code == 200
    assert r.json()["model"] == "tomato-mock-2"  # fell back to the second leg


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_recovers(client):
    key = await make_team(client)
    breaker = client.app.state.router.breakers["mock"]
    # Two chaos hits trip the breaker (threshold=2 in test env).
    for _ in range(2):
        await client.post("/v1/chat/completions",
                          json={"model": "tomato-mock-1",
                                "messages": [{"role": "user", "content": "hi"}]},
                          headers={**auth(key), "X-Tomato-Chaos": "fail-provider=mock"})
    assert breaker.state == "open"
    # After reset window, a clean request half-opens and closes it.
    time.sleep(0.35)
    r = await chat(client, key, model="tomato-mock-1")
    assert r.status_code == 200
    assert breaker.state == "closed"


# --- budgets + RPM -------------------------------------------------------------
@pytest.mark.asyncio
async def test_budget_429(client):
    key = await make_team(client, budget_inr=0.0000001)
    r = await chat(client, key)  # first call may pass if spend starts at 0
    r2 = await chat(client, key)
    assert r2.status_code == 429
    assert r2.json()["error"]["code"] == "budget_exceeded"


@pytest.mark.asyncio
async def test_rpm_429(client):
    key = await make_team(client, rpm=2)
    codes = [(await chat(client, key)).status_code for _ in range(3)]
    assert codes[:2] == [200, 200]
    assert codes[2] == 429


# --- guardrails ----------------------------------------------------------------
@pytest.mark.asyncio
async def test_pii_redaction(client):
    key = await make_team(client)
    pii = ("Call me on +91 9876543210 or mail me at tejasv.test@example.com. "
           "Aadhaar 1234 5678 9012, PAN ABCDE1234F")
    r = await chat(client, key, messages=[{"role": "user", "content": pii}])
    assert r.status_code == 200
    content = r.json()["choices"][0]["message"]["content"]
    for raw in ("9876543210", "tejasv.test@example.com", "1234 5678 9012", "ABCDE1234F"):
        assert raw not in content  # provider never saw raw PII (mock echoes input)
    assert "[REDACTED:PHONE]" in content and "[REDACTED:PAN]" in content
    # Traces store only the redacted preview.
    await client.app.state.trace_queue.drain_once()
    m = (await client.get("/api/metrics")).json()
    previews = " ".join(t["preview"] for t in m["recent_traces"])
    assert "9876543210" not in previews and "ABCDE1234F" not in previews


@pytest.mark.asyncio
async def test_blocked_topic(client):
    key = await make_team(client, blocked_topics=["competitor pricing"])
    r = await chat(client, key, messages=[
        {"role": "user", "content": "Tell me about competitor pricing"}])
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "policy_violation"


SCHEMA = {"type": "json_schema", "json_schema": {"name": "ans", "schema": {
    "type": "object", "properties": {"answer": {"type": "string"},
                                      "confidence": {"type": "number"}},
    "required": ["answer", "confidence"], "additionalProperties": False}}}


@pytest.mark.asyncio
async def test_schema_repair_retry(client):
    key = await make_team(client)
    client.app.state.providers["mock"].fail_schema_once = True
    r = await chat(client, key, model="tomato-mock-1", response_format=SCHEMA,
                   messages=[{"role": "user", "content": "answer in json"}])
    assert r.status_code == 200
    parsed = json.loads(r.json()["choices"][0]["message"]["content"])
    assert isinstance(parsed["answer"], str)  # repaired output is schema-valid


# --- semantic cache --------------------------------------------------------------
@pytest.mark.asyncio
async def test_semantic_cache_hit_and_isolation(client):
    key_a = await make_team(client)
    key_b = await make_team(client)
    msg = [{"role": "user", "content": "what is the refund window for earbuds"}]
    r1 = await chat(client, key_a, temperature=0, messages=msg)
    assert r1.status_code == 200
    hits_before = client.app.state.cache.hits
    r2 = await chat(client, key_a, temperature=0, messages=msg)
    assert r2.status_code == 200
    assert client.app.state.cache.hits == hits_before + 1  # served from cache
    # Same prompt, different team: must NOT hit team A's entry.
    r3 = await chat(client, key_b, temperature=0, messages=msg)
    assert r3.status_code == 200
    assert client.app.state.cache.hits == hits_before + 1


# --- eval hooks contract -----------------------------------------------------------
@pytest.mark.asyncio
async def test_eval_hooks_contract(client):
    r = await client.get("/api/eval/providers")
    assert r.status_code == 200
    assert "mock" in r.json()["providers"]
    r = await client.post("/api/eval/team", json={"rpm": 5})
    assert r.status_code == 200 and r.json()["api_key"].startswith("sk-tomato-")


# --- prompt registry -----------------------------------------------------------------
@pytest.mark.asyncio
async def test_prompt_promote_without_deploy(client):
    await client.post("/api/prompts", json={"name": "greet", "template": "Hello {{name}} v1"})
    await client.post("/api/prompts", json={"name": "greet", "template": "Hello {{name}} v2"})
    r = await client.post("/api/prompts/greet/render", json={"variables": {"name": "Tomato"}})
    assert r.json()["rendered"] == "Hello Tomato v1"
    await client.post("/api/prompts/greet/promote", json={"version": 2})
    r = await client.post("/api/prompts/greet/render", json={"variables": {"name": "Tomato"}})
    assert r.json()["rendered"] == "Hello Tomato v2"  # live immediately, no restart


@pytest.mark.asyncio
async def test_eval_runner_compares(client):
    await client.post("/api/prompts", json={"name": "support", "template": "Answer: {{input}}"})
    await client.post("/api/prompts", json={"name": "support", "template": "Reply briefly: {{input}}"})
    await client.post("/api/evals/datasets", json={"name": "golden", "items": [
        {"input": "refund window?", "expected_contains": ["Answer"]},
        {"input": "delivery time?", "expected_contains": ["Answer"]}]})
    r = await client.post("/api/evals/run", json={
        "prompt": "support", "versions": [1, 2],
        "models": ["tomato-mock-1", "tomato-mock-2"], "dataset": "golden"})
    assert r.status_code == 200
    cells = r.json()["cells"]
    assert len(cells) == 4
    assert all("accuracy" in c and "total_cost_inr" in c for c in cells)


# --- reference agent ------------------------------------------------------------------
@pytest.mark.asyncio
async def test_refund_agent_end_to_end(client):
    key = await make_team(client)
    r = await client.post("/api/agent/refund",
                          json={"order_id": "ORD-1001", "reason": "earbuds stopped working"},
                          headers=auth(key))
    assert r.status_code == 200
    data = r.json()
    tools_used = [t["tool"] for t in data["transcript"] if "tool" in t]
    assert tools_used == ["lookup_order", "check_refund_eligibility", "issue_refund"]
    assert "refund" in data["final_answer"].lower()
    # Traces for the agent's gateway calls are visible.
    m = (await client.get("/api/metrics")).json()
    assert m["requests"] >= 3


@pytest.mark.asyncio
async def test_refund_agent_ineligible_order(client):
    key = await make_team(client)
    r = await client.post("/api/agent/refund",
                          json={"order_id": "ORD-1002", "reason": "changed my mind"},
                          headers=auth(key))
    assert r.status_code == 200
    tools_used = [t["tool"] for t in r.json()["transcript"] if "tool" in t]
    assert "issue_refund" not in tools_used  # 45 days > 30-day window


# --- dashboard ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dashboard_renders(client):
    key = await make_team(client)
    await chat(client, key)
    r = await client.get("/dashboard")
    assert r.status_code == 200
    assert "p95 latency" in r.text and "Spend by team" in r.text
