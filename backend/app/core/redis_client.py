"""
Async Redis client using a connection pool.

Usage:
    redis = await get_redis()
    await redis.set("key", "value")
"""

from typing import Optional
import redis.asyncio as aioredis

from app.core.config import settings

_pool: Optional[aioredis.ConnectionPool] = None


def _get_pool() -> aioredis.ConnectionPool:
    """Return a shared connection pool (lazy initialisation)."""
    global _pool
    if _pool is None:
        _pool = aioredis.ConnectionPool.from_url(
            settings.redis_url,
            decode_responses=True,
            max_connections=10,
        )
    return _pool


async def get_redis() -> aioredis.Redis:
    """Return an async Redis client backed by the shared pool."""
    pool = _get_pool()
    return aioredis.Redis(connection_pool=pool)


async def close_redis():
    """Gracefully close the connection pool (call on app shutdown)."""
    global _pool
    if _pool is not None:
        await _pool.disconnect()
        _pool = None
