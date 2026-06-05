"""
FastAPI application factory.

Responsibilities:
  - Register routers
  - Configure CORS (allow Next.js frontend origin)
  - Configure slowapi rate limiting
  - Lifespan: initialise Qdrant collection on startup, close Redis on shutdown
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.health import router as health_router
from app.api.research import router as research_router
from app.core.config import settings

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ── Rate limiter (shared with research.py) ────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: initialise Qdrant collection.
    Shutdown: close Redis connection pool.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    logger.info("Noor API starting up…")

    try:
        from app.rag.embedder import get_embedding_dim
        from app.rag.vector_store import create_collection_if_not_exists

        dim = get_embedding_dim()
        await create_collection_if_not_exists(vector_size=dim)
        logger.info("Qdrant collection ready (dim=%d)", dim)
    except Exception as exc:
        # Don't crash on startup if Qdrant is temporarily unavailable
        logger.warning(
            "Qdrant not reachable at startup: %s — "
            "collection will be created on first request.",
            exc,
        )

    yield  # application is running

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Noor API shutting down…")
    try:
        from app.core.redis_client import close_redis
        await close_redis()
    except Exception as exc:
        logger.warning("Redis close error during shutdown: %s", exc)


# ── App factory ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Noor Research API",
    description=(
        "ML-powered investment research platform. "
        "Submit a ticker → get a structured research report "
        "synthesised from SEC filings, news, and earnings transcripts."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── Middleware ─────────────────────────────────────────────────────────────────

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS — allow the Next.js dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(research_router)
