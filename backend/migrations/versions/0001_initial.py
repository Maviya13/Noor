"""Initial migration — creates the reports table.

Revision ID: 0001
Revises: —
Create Date: 2026-06-05
"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from alembic import op

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Create the enum type first
    reportstatus = postgresql.ENUM(
        "pending", "running", "completed", "failed",
        name="reportstatus",
    )
    reportstatus.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "reports",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            nullable=False,
            comment="Primary key — also used as the Celery job ID",
        ),
        sa.Column(
            "ticker",
            sa.String(length=10),
            nullable=False,
            comment="Stock ticker symbol (uppercase)",
        ),
        sa.Column(
            "status",
            sa.Enum("pending", "running", "completed", "failed", name="reportstatus"),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "report_data",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            comment="Full structured report (populated on completion)",
        ),
        sa.Column(
            "error_message",
            sa.Text(),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )

    # Index on ticker for fast status lookups
    op.create_index("ix_reports_ticker", "reports", ["ticker"])


def downgrade() -> None:
    op.drop_index("ix_reports_ticker", table_name="reports")
    op.drop_table("reports")
    # Drop enum type
    reportstatus = postgresql.ENUM(name="reportstatus")
    reportstatus.drop(op.get_bind(), checkfirst=True)
