"""
Health check endpoint — reports status of all downstream services.

GET /health → {"status": "ok"|"degraded", "services": {...}}
"""

import logging

import httpx
from fastapi import APIRouter

from app.core.config import settings

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


@router.get("/health", summary="Service health check")
async def health_check() -> dict:
    """
    Checks PostgreSQL, Redis, and Qdrant connectivity.
    Returns 200 with status "ok" or "degraded" (never 5xx — monitoring-friendly).
    """
    status = "ok"
    services: dict[str, str] = {}

    # ── PostgreSQL ────────────────────────────────────────────────────────────
    try:
        from sqlalchemy import text

        from app.core.database import engine

        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        services["postgres"] = "ok"
    except Exception as exc:
        services["postgres"] = f"error: {str(exc)[:80]}"
        status = "degraded"
        logger.warning("Health check: postgres error: %s", exc)

    # ── Redis ─────────────────────────────────────────────────────────────────
    try:
        from app.core.redis_client import get_redis

        redis = await get_redis()
        await redis.ping()
        services["redis"] = "ok"
    except Exception as exc:
        services["redis"] = f"error: {str(exc)[:80]}"
        status = "degraded"
        logger.warning("Health check: redis error: %s", exc)

    # ── Qdrant ────────────────────────────────────────────────────────────────
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{settings.qdrant_url}/healthz")
        services["qdrant"] = "ok" if resp.status_code == 200 else f"http {resp.status_code}"
        if resp.status_code != 200:
            status = "degraded"
    except Exception as exc:
        services["qdrant"] = f"error: {str(exc)[:80]}"
        status = "degraded"
        logger.warning("Health check: qdrant error: %s", exc)

    return {"status": status, "services": services}
