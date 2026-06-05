"""
Application settings loaded from environment variables / .env file.

All fields have sensible defaults so the app starts even with a minimal .env.
Required fields (no defaults): GOOGLE_API_KEY, EDGAR_USER_AGENT.
"""

from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",         # silently ignore unknown env vars
        case_sensitive=False,
    )

    # ── PostgreSQL ────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://noor:noor_secret@localhost:5432/noor_db",
        description="Async SQLAlchemy URL (asyncpg driver)",
    )
    database_url_sync: str = Field(
        default="postgresql+psycopg2://noor:noor_secret@localhost:5432/noor_db",
        description="Sync URL for Alembic CLI only",
    )

    # ── Redis ─────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── Celery ───────────────────────────────────────────────
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ── Qdrant ────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "noor_documents"

    # ── LLM (Google Gemini via litellm) ────────────────────────
    # Get key: https://aistudio.google.com/app/apikey
    google_api_key: Optional[str] = None
    litellm_model: str = "gemini/gemini-2.5-flash"
    # Delay between LLM calls — stays safely under 10 RPM free tier
    llm_call_delay_seconds: float = 7.0

    # ── NewsAPI ───────────────────────────────────────────────
    # Leave empty to gracefully skip the news section
    newsapi_key: Optional[str] = None

    # ── SEC EDGAR ─────────────────────────────────────────────
    # Format: "YourName your@email.com"
    # Required by EDGAR: https://www.sec.gov/os/accessing-edgar-data
    edgar_user_agent: str = "Noor Research noor@example.com"

    # ── Embeddings ────────────────────────────────────────────
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── FastAPI ───────────────────────────────────────────────
    frontend_url: str = "http://localhost:3000"

    # ── Rate Limiting ─────────────────────────────────────────
    rate_limit_per_hour: int = 5

    # ── Application ───────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"


# Singleton — import this everywhere
settings = Settings()
