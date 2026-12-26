"""Tests for the gap-closing features: G3 shadow traffic, Hindi PII,
pgvector cache backend (fakes, no live Postgres), A/B routing."""
import os
import sys

os.environ["ENABLE_EVAL_HOOKS"] = "1"
os.environ["DATABASE_URL"] = "sqlite:///./test_tomato.db"
os.environ["BREAKER_RESET_SECONDS"] = "0.3"
os.environ["BREAKER_FAILURE_THRESHOLD"] = "2"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import pytest
import pytest_asyncio

from app import ab as ab_mod
from app import guardrails, shadow as shadow_mod
from app.cache import (
    InProcessBackend,
    PgVectorBackend,
    SemanticCache,
    build_insert_sql,
    build_lookup_sql,
    build_schema_sql,
    select_backend_name,
    vector_literal,
)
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


# --- Hindi PII -----------------------------------------------------------------
def test_hindi_devanagari_digit_phone_and_aadhaar():
    out = guardrails.redact_text("मुझे +९१ ९८७६५४३२१० पर कॉल करो")
    assert "९८७६५४३२१०" not in out and "[REDACTED:PHONE]" in out
    out = guardrails.redact_text("आधार १२३४ ५६७८ ९०१२ है")
    assert "१२३४" not in out and "[REDACTED:AADHAAR]" in out


def test_hindi_labelled_fields():
    cases = [
        ("मेरा मोबाइल नंबर 9876543210 है", "[REDACTED:PHONE]"),
        ("फोन: ९८७६५४३२१०", "[REDACTED:PHONE]"),
        ("मेरा आधार नंबर 1234 5678 9012 है", "[REDACTED:AADHAAR]"),
        ("पैन नंबर ABCDE1234F है", "[REDACTED:PAN]"),
        ("ईमेल test.user@example.com है", "[REDACTED:EMAIL]"),
        ("खाता संख्या 123456789012", "[REDACTED:ACCOUNT]"),
    ]
    for text, marker in cases:
        out = guardrails.redact_text(text)
        assert marker in out, (text, out)


def test_hinglish_labels():
    out = guardrails.redact_text("mera mobile number hai 9876543210, call karo")
    assert "9876543210" not in out and "[REDACTED:PHONE]" in out
    out = guardrails.redact_text("mera number 9123456789 hai")
    assert "9123456789" not in out
    out = guardrails.redact_text("aadhaar number: 1234-5678-9012")
    assert "1234-5678-9012" not in out
    out = guardrails.redact_text("pan number is ABCDE1234F")
    assert "ABCDE1234F" not in out


def test_hindi_no_false_redaction():
    for text in [
        "मुझे दिल्ली जाना है, मेरा फोन अच्छा है",
        "आज मौसम बहुत अच्छा है, हम पार्क जाएंगे",
        "मेरा मोबाइल पुराना हो गया है, नया लेना है",
        "आधार कार्ड घर पर भूल गया",
        "मुझे 3 बजे मीटिंग में जाना है",
    ]:
        assert guardrails.redact_text(text) == text, text


@pytest.mark.asyncio
async def test_hindi_pii_never_reaches_provider_or_traces(client):
    key = await make_team(client)
    msg = "मेरा मोबाइल नंबर ९८७६५४३२१० है, आधार १२३४ ५६७८ ९०१२"
    r = await chat(client, key, messages=[{"role": "user", "content": msg}])
    assert r.status_code == 200
    content = r.json()["choices"][0]["message"]["content"]
    assert "९८७६५४३२१०" not in content and "१२३४" not in content
    assert "[REDACTED:PHONE]" in content and "[REDACTED:AADHAAR]" in content
    await client.app.state.trace_queue.drain_once()
    m = (await client.get("/api/metrics")).json()
    previews = " ".join(t["preview"] for t in m["recent_traces"])
    assert "९८७६५४३२१०" not in previews and "१२३४" not in previews


# --- Shadow traffic --------------------------------------------------------------
def test_shadow_sampling_and_judge_units():
    assert shadow_mod.should_sample(0.0, 0.0) is False
    assert shadow_mod.should_sample(1.0, 0.999) is True
    assert shadow_mod.should_sample(0.5, 0.4) is True
    assert shadow_mod.should_sample(0.5, 0.6) is False
    assert shadow_mod.exact_match("Hello  world", "hello world") is True
    assert shadow_mod.judge_score("refund issued today", "refund issued today") == 1.0
    assert shadow_mod.judge_score("refund issued", "completely different words") == 0.0


@pytest.mark.asyncio
async def test_shadow_runs_off_path_and_reports(client):
    key = await make_team(client)
    r = await client.post("/api/shadow/config",
                          json={"candidate_model": "tomato-mock-2", "sample_rate": 1.0},
                          headers=auth(key))
    assert r.status_code == 200 and r.json()["candidate_provider"] == "mock2"
    # Primary is mock-1 (cheapest policy); response must be the primary's.
    r = await chat(client, key, messages=[{"role": "user", "content": "shadow probe"}])
    assert r.status_code == 200
    assert r.json()["model"] == "tomato-mock-1"
    assert "[mock]" in r.json()["choices"][0]["message"]["content"]
    await client.app.state.shadow.drain()
    rep = (await client.get("/api/shadow/report")).json()
    t = rep["totals"]
    assert t["comparisons"] == 1
    assert t["shadow_models"] == ["tomato-mock-2"]
    assert t["shadow_error_rate"] == 0.0
    assert 0.0 < t["avg_judge_score"] <= 1.0
    assert t["total_shadow_cost_inr"] > 0
    md = (await client.get("/api/shadow/report?format=markdown")).text
    assert "Shadow traffic report" in md and "separate accounting" in md


@pytest.mark.asyncio
async def test_shadow_spend_never_touches_team_budget(client):
    key = await make_team(client, budget_inr=0.0000001)
    await client.post("/api/shadow/config",
                      json={"candidate_model": "tomato-mock-2", "sample_rate": 1.0},
                      headers=auth(key))
    # First primary call passes (spend starts at 0); shadow runs too.
    r1 = await chat(client, key)
    assert r1.status_code == 200
    await client.app.state.shadow.drain()
    # Team spend must equal primary-only spend: compare Usage ledger sum
    # against primary cost from the shadow row.
    from app import budgets, store
    s = store.session()
    try:
        team_id = s.query(store.Team).first().id
        primary_cost = s.query(store.ShadowResult).first().primary_cost_inr
    finally:
        s.close()
    assert abs(budgets.team_spend_inr(team_id) - primary_cost) < 1e-9


@pytest.mark.asyncio
async def test_shadow_disabled_and_zero_rate(client):
    key = await make_team(client)
    await client.post("/api/shadow/config",
                      json={"candidate_model": "tomato-mock-2", "sample_rate": 0.0},
                      headers=auth(key))
    await chat(client, key)
    await client.app.state.shadow.drain()
    rep = (await client.get("/api/shadow/report")).json()
    assert rep["totals"]["comparisons"] == 0


@pytest.mark.asyncio
async def test_shadow_config_validation(client):
    key = await make_team(client)
    r = await client.post("/api/shadow/config",
                          json={"candidate_model": "nope", "sample_rate": 0.5},
                          headers=auth(key))
    assert r.status_code == 400
    r = await client.post("/api/shadow/config",
                          json={"candidate_model": "tomato-mock-2"})
    assert r.status_code == 401


# --- pgvector backend --------------------------------------------------------------
class FakeResult:
    def __init__(self, row=None):
        self._row = row

    def fetchone(self):
        return self._row


class FakeConn:
    def __init__(self, engine):
        self.engine = engine

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, stmt, params=None):
        sql = str(stmt)
        self.engine.statements.append((sql, params or {}))
        if "SELECT response" in sql:
            return FakeResult(self.engine.lookup_row)
        return FakeResult()


class FakeEngine:
    def __init__(self, lookup_row=None):
        self.statements = []
        self.lookup_row = lookup_row

    def begin(self):
        return FakeConn(self)

    def connect(self):
        return FakeConn(self)


def test_pgvector_sql_is_team_scoped_and_ttl_filtered():
    sql = build_lookup_sql()
    assert "team_id = :team_id" in sql
    assert "created_at > :cutoff" in sql
    assert "dim = :dim" in sql
    assert "<=>" in sql  # cosine distance operator
    schema = " ".join(build_schema_sql())
    assert "CREATE EXTENSION IF NOT EXISTS vector" in schema
    assert "semantic_cache" in schema
    assert "CAST(:vec AS vector)" in build_insert_sql()
    assert vector_literal([0.5, -1.0]) == "[0.5,-1.0]"


def test_backend_selection_logic():
    assert select_backend_name("sqlite:///./x.db", "auto") == "memory"
    assert select_backend_name("postgresql://u:p@h/db", "auto") == "pgvector"
    assert select_backend_name("postgresql://u:p@h/db", "memory") == "memory"
    assert select_backend_name("sqlite:///./x.db", "pgvector") == "pgvector"


def test_pgvector_backend_with_fake_engine():
    fake = FakeEngine(lookup_row=({"id": "x", "choices": []}, 0.97))
    backend = PgVectorBackend(fake)
    backend.ensure_schema()
    assert any("CREATE EXTENSION" in s for s, _ in fake.statements)
    response, score = backend.lookup("team_1", [0.1, 0.2], cutoff=1000.0)
    assert score == 0.97 and response["id"] == "x"
    sql, params = fake.statements[-1]
    assert params["team_id"] == "team_1" and params["dim"] == 2
    assert params["cutoff"] == 1000.0 and params["vec"] == "[0.1,0.2]"
    backend.store("team_1", [0.1, 0.2], {"id": "y"}, created_at=2000.0)
    sql, params = fake.statements[-1]
    assert "INSERT INTO semantic_cache" in sql and params["team_id"] == "team_1"


@pytest.mark.asyncio
async def test_cache_falls_back_when_pgvector_probe_fails():
    class BrokenEngine:
        def begin(self):
            raise RuntimeError("connection refused")

        def connect(self):
            raise RuntimeError("connection refused")

    cache = SemanticCache(backend=None)
    # Force the pgvector path against a broken engine via direct backend.
    cache._backend = PgVectorBackend(BrokenEngine())
    hit = await cache.lookup("team_1", "hello world")
    assert hit is None  # degrades to a miss, never raises
    assert isinstance(cache._backend, InProcessBackend)
    await cache.store("team_1", "hello world", {"id": "z"})
    hit = await cache.lookup("team_1", "hello world")
    assert hit == {"id": "z"}  # in-process fallback is fully functional


@pytest.mark.asyncio
async def test_cache_backend_name_reports_memory_on_sqlite(client):
    assert client.app.state.cache.backend_name == "memory"
    m = (await client.get("/api/metrics")).json()
    assert m["cache_backend"] == "memory"


# --- A/B routing ---------------------------------------------------------------------
def test_ab_bucketing_is_deterministic():
    a1 = ab_mod.choose_arm("team_1", "prompt x", 0.5)
    a2 = ab_mod.choose_arm("team_1", "prompt x", 0.5)
    assert a1 == a2
    assert ab_mod.choose_arm("team_1", "anything", 1.0) == "A"
    assert ab_mod.choose_arm("team_1", "anything", 0.0) == "B"


@pytest.mark.asyncio
async def test_ab_split_and_metrics(client):
    key = await make_team(client)
    r = await client.post("/api/ab/config",
                          json={"model_a": "tomato-mock-1", "model_b": "tomato-mock-2",
                                "weight_a": 1.0},
                          headers=auth(key))
    assert r.status_code == 200
    # weight_a=1.0 -> every auto request lands on arm A / mock-1.
    r = await chat(client, key)
    assert r.json()["model"] == "tomato-mock-1"
    rep = (await client.get("/api/ab/report")).json()
    assert rep["arms"]["A"]["requests"] == 1
    assert rep["arms"]["A"]["error_rate"] == 0.0
    assert rep["arms"]["A"]["avg_cost_inr"] > 0
    # A pinned model beats the experiment.
    r = await chat(client, key, model="tomato-mock-2")
    assert r.json()["model"] == "tomato-mock-2"
    rep = (await client.get("/api/ab/report")).json()
    assert rep["total_requests"] == 1  # pinned request not counted


@pytest.mark.asyncio
async def test_ab_bypasses_cache(client):
    key = await make_team(client)
    msg = [{"role": "user", "content": "cache bypass probe"}]
    await chat(client, key, temperature=0, messages=msg)  # populates cache
    hits = client.app.state.cache.hits
    await client.post("/api/ab/config",
                      json={"model_a": "tomato-mock-1", "model_b": "tomato-mock-2",
                            "weight_a": 0.5},
                      headers=auth(key))
    await chat(client, key, temperature=0, messages=msg)
    assert client.app.state.cache.hits == hits  # experiment never serves cache


@pytest.mark.asyncio
async def test_tool_choice_passthrough(client):
    key = await make_team(client)
    tools = [{"type": "function", "function": {
        "name": "lookup_order", "description": "x",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}]
    r = await chat(client, key, tools=tools,
                   tool_choice={"type": "function", "function": {"name": "lookup_order"}},
                   messages=[{"role": "user", "content": "status of ORD-1001"}])
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "lookup_order"
