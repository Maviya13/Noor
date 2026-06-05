"""
Alembic async migration environment.

Uses asyncpg for online mode via run_sync, falls back to
synchronous psycopg2 URL for offline mode.
"""

import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# ── Alembic config ─────────────────────────────────────────────────────────
config = context.config

# Configure Python logging from alembic.ini
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ── Import metadata from models ─────────────────────────────────────────────
# Must import AFTER logging is configured to avoid import-time side-effects
from app.core.database import Base  # noqa: E402
from app.core.config import settings  # noqa: E402
import app.models  # noqa: E402, F401 — registers all models with Base.metadata

target_metadata = Base.metadata


# ── URL helpers ─────────────────────────────────────────────────────────────
def _get_sync_url() -> str:
    """Return the synchronous DB URL for offline mode."""
    return settings.database_url_sync


def _get_async_url() -> str:
    """Return the async DB URL for online mode."""
    return settings.database_url


# ── Offline mode ─────────────────────────────────────────────────────────────
def run_migrations_offline() -> None:
    """
    Emit SQL to stdout without connecting to the DB.
    Useful for generating migration scripts to review.
    """
    url = _get_sync_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


# ── Online mode ──────────────────────────────────────────────────────────────
def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine and run migrations via run_sync."""
    cfg = config.get_section(config.config_ini_section, {})
    cfg["sqlalchemy.url"] = _get_async_url()

    connectable = async_engine_from_config(
        cfg,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in online mode using asyncio."""
    asyncio.run(run_async_migrations())


# ── Entry point ───────────────────────────────────────────────────────────────
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
