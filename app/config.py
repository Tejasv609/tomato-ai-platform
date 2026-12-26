"""Central configuration. Everything is env-driven with offline-safe defaults."""
import os


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class Settings:
    database_url: str = os.environ.get("DATABASE_URL", "sqlite:///./tomato.db")
    redis_url: str = os.environ.get("REDIS_URL", "")
    enable_eval_hooks: bool = os.environ.get("ENABLE_EVAL_HOOKS", "0") == "1"

    openai_api_key: str = os.environ.get("OPENAI_API_KEY", "")
    openai_base_url: str = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    groq_api_key: str = os.environ.get("GROQ_API_KEY", "")
    groq_base_url: str = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")
    gemini_base_url: str = os.environ.get(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    usd_inr_rate: float = _float("USD_INR_RATE", 84.0)
    cache_threshold: float = _float("CACHE_SIMILARITY_THRESHOLD", 0.92)
    cache_ttl_seconds: int = _int("CACHE_TTL_SECONDS", 3600)
    cache_max_temperature: float = _float("CACHE_MAX_TEMPERATURE", 0.3)
    # auto: pgvector when DATABASE_URL is Postgres, else in-process.
    # memory / pgvector force a backend (pgvector still falls back safely).
    cache_backend: str = os.environ.get("CACHE_BACKEND", "auto").lower()
    breaker_failure_threshold: int = _int("BREAKER_FAILURE_THRESHOLD", 3)
    breaker_reset_seconds: float = _float("BREAKER_RESET_SECONDS", 30.0)
    provider_timeout_seconds: float = _float("PROVIDER_TIMEOUT_SECONDS", 30.0)
    mock_delay_ms: int = _int("MOCK_PROVIDER_DELAY_MS", 0)


settings = Settings()

# Price table: USD per 1K tokens (prompt, completion). INR cost = USD * rate.
# Mock models are priced so accounting paths are exercised offline.
MODEL_PRICES_USD_PER_1K = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4o": (0.0025, 0.01),
    "llama-3.3-70b-versatile": (0.00059, 0.00079),
    "llama-3.1-8b-instant": (0.00005, 0.00008),
    "gemini-2.0-flash": (0.0001, 0.0004),
    "tomato-mock-1": (0.0001, 0.0002),
    "tomato-mock-2": (0.0003, 0.0006),
}

# Routing metadata per model: quality score (0-10, internal ranking) and
# typical latency class. Used by the cheapest/fastest/best-quality policies.
MODEL_META = {
    "gpt-4o-mini": {"provider": "openai", "quality": 8.0, "latency_ms": 600},
    "gpt-4o": {"provider": "openai", "quality": 9.5, "latency_ms": 1200},
    "llama-3.3-70b-versatile": {"provider": "groq", "quality": 8.5, "latency_ms": 350},
    "llama-3.1-8b-instant": {"provider": "groq", "quality": 6.5, "latency_ms": 150},
    "gemini-2.0-flash": {"provider": "gemini", "quality": 8.0, "latency_ms": 500},
    "tomato-mock-1": {"provider": "mock", "quality": 5.0, "latency_ms": 5},
    "tomato-mock-2": {"provider": "mock2", "quality": 6.0, "latency_ms": 8},
}

# Default model per provider (used when policy routing picks a provider).
PROVIDER_DEFAULT_MODEL = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.1-8b-instant",
    "gemini": "gemini-2.0-flash",
    "mock": "tomato-mock-1",
    "mock2": "tomato-mock-2",
}
