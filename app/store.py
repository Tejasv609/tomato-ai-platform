"""Control-plane storage (teams, keys, usage, prompts, traces, orders).

SQLAlchemy over DATABASE_URL: SQLite by default (zero-setup local runs and
tests), Postgres in Docker Compose. The gateway's hot path reads team/key
rows through short sessions; nothing here blocks on the trace pipeline.
"""
import secrets
import time

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

Base = declarative_base()


class Team(Base):
    __tablename__ = "teams"
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    policy = Column(String, default="cheapest")  # cheapest | fastest | best_quality
    budget_inr = Column(Float, default=100000.0)
    token_budget = Column(Integer, default=10_000_000)
    blocked_topics = Column(JSON, default=list)
    created_at = Column(Float, default=time.time)


class ApiKey(Base):
    __tablename__ = "api_keys"
    key = Column(String, primary_key=True)
    team_id = Column(String, nullable=False, index=True)
    rpm = Column(Integer, default=600)
    created_at = Column(Float, default=time.time)


class Usage(Base):
    """One row per completed (or cache-served) request: the accounting ledger."""
    __tablename__ = "usage"
    id = Column(Integer, primary_key=True, autoincrement=True)
    team_id = Column(String, index=True)
    api_key = Column(String, index=True)
    provider = Column(String)
    model = Column(String)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    cost_inr = Column(Float, default=0.0)
    cache_hit = Column(Boolean, default=False)
    created_at = Column(Float, default=time.time)


class Trace(Base):
    __tablename__ = "traces"
    id = Column(String, primary_key=True)
    team_id = Column(String, index=True)
    route = Column(String)
    provider = Column(String)
    model = Column(String)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    cost_inr = Column(Float, default=0.0)
    latency_ms = Column(Float, default=0.0)
    cache_hit = Column(Boolean, default=False)
    fallback_used = Column(Boolean, default=False)
    status = Column(String)  # ok | error | blocked | budget_exceeded | rate_limited
    redacted_preview = Column(Text, default="")
    created_at = Column(Float, default=time.time)


class Prompt(Base):
    __tablename__ = "prompts"
    name = Column(String, primary_key=True)
    active_version = Column(Integer, default=1)


class PromptVersion(Base):
    __tablename__ = "prompt_versions"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, index=True)
    version = Column(Integer)
    template = Column(Text)
    created_at = Column(Float, default=time.time)


class EvalDataset(Base):
    __tablename__ = "eval_datasets"
    name = Column(String, primary_key=True)
    items = Column(JSON, default=list)  # [{input, expected_contains, variables?}]


class ShadowConfig(Base):
    """G3 shadow traffic: per-team candidate model + sample rate."""
    __tablename__ = "shadow_configs"
    team_id = Column(String, primary_key=True)
    candidate_model = Column(String, nullable=False)
    sample_rate = Column(Float, default=0.1)  # 0..1
    enabled = Column(Boolean, default=True)
    updated_at = Column(Float, default=time.time)


class ShadowResult(Base):
    """One primary-vs-shadow comparison. Shadow spend is recorded HERE,
    never in the Usage ledger, so it cannot affect team budgets."""
    __tablename__ = "shadow_results"
    id = Column(Integer, primary_key=True, autoincrement=True)
    team_id = Column(String, index=True)
    primary_provider = Column(String)
    primary_model = Column(String)
    shadow_provider = Column(String)
    shadow_model = Column(String)
    primary_latency_ms = Column(Float, default=0.0)
    shadow_latency_ms = Column(Float, default=0.0)
    primary_cost_inr = Column(Float, default=0.0)
    shadow_cost_inr = Column(Float, default=0.0)
    primary_tokens = Column(Integer, default=0)
    shadow_tokens = Column(Integer, default=0)
    exact_match = Column(Boolean, default=False)
    judge_score = Column(Float, default=0.0)  # token-F1 stub, 0..1
    status = Column(String, default="ok")  # ok | error
    error = Column(Text, default="")
    primary_preview = Column(Text, default="")  # redacted prompt preview
    created_at = Column(Float, default=time.time)


class AbConfig(Base):
    """A/B routing bonus: weighted split between two models per team."""
    __tablename__ = "ab_configs"
    team_id = Column(String, primary_key=True)
    model_a = Column(String, nullable=False)
    model_b = Column(String, nullable=False)
    weight_a = Column(Float, default=0.5)  # fraction of traffic to arm A
    enabled = Column(Boolean, default=True)
    updated_at = Column(Float, default=time.time)


class AbEvent(Base):
    """One A/B arm observation (online metrics source)."""
    __tablename__ = "ab_events"
    id = Column(Integer, primary_key=True, autoincrement=True)
    team_id = Column(String, index=True)
    arm = Column(String)  # A | B
    model = Column(String)
    latency_ms = Column(Float, default=0.0)
    cost_inr = Column(Float, default=0.0)
    error = Column(Boolean, default=False)
    created_at = Column(Float, default=time.time)


class Order(Base):
    """Mock orders DB for the refund reference agent."""
    __tablename__ = "orders"
    id = Column(String, primary_key=True)
    customer = Column(String)
    item = Column(String)
    amount_inr = Column(Float)
    status = Column(String)  # delivered | shipped | refunded
    delivered_days_ago = Column(Integer)
    refund_window_days = Column(Integer, default=30)


_engine = None
_Session = None


def init_db(url: str | None = None):
    global _engine, _Session
    url = url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    if url.startswith("sqlite"):
        # WAL + busy timeout: concurrent gateway writers must not serialize
        # on the database file (load test showed ~2.8s p50 without this).
        from sqlalchemy import event

        @event.listens_for(_engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _rec):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.close()
    _Session = sessionmaker(bind=_engine, expire_on_commit=False)
    Base.metadata.create_all(_engine)
    _seed()
    return _engine


def session():
    if _Session is None:
        init_db()
    return _Session()


def _seed():
    s = session()
    try:
        if not s.query(Order).first():
            s.add_all([
                Order(id="ORD-1001", customer="Asha Verma", item="Wireless earbuds",
                      amount_inr=2999.0, status="delivered", delivered_days_ago=5,
                      refund_window_days=30),
                Order(id="ORD-1002", customer="Rohan Mehta", item="Mechanical keyboard",
                      amount_inr=7499.0, status="delivered", delivered_days_ago=45,
                      refund_window_days=30),
                Order(id="ORD-1003", customer="Priya Nair", item="USB-C hub",
                      amount_inr=1899.0, status="shipped", delivered_days_ago=0,
                      refund_window_days=30),
                Order(id="ORD-1004", customer="Karan Singh", item="Laptop stand",
                      amount_inr=1299.0, status="delivered", delivered_days_ago=2,
                      refund_window_days=30),
            ])
            s.commit()
    finally:
        s.close()


def new_team_id() -> str:
    return "team_" + secrets.token_hex(4)


def new_api_key() -> str:
    return "sk-tomato-" + secrets.token_urlsafe(24)
