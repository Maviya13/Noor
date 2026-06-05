"""
Report model — tracks research job state and stores the generated report.

Lifecycle:
  pending → running → completed
                   ↘ failed
"""

import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Enum as SAEnum, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class ReportStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Primary key — also used as the Celery job ID",
    )
    ticker: Mapped[str] = mapped_column(
        String(10),
        nullable=False,
        index=True,
        comment="Stock ticker symbol (uppercase, e.g. AAPL)",
    )
    status: Mapped[ReportStatus] = mapped_column(
        SAEnum(ReportStatus, name="reportstatus"),
        nullable=False,
        default=ReportStatus.PENDING,
    )
    report_data: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
        comment="Full structured report as JSON (populated on completion)",
    )
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="Error details if status=failed",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def __repr__(self) -> str:
        return f"<Report id={self.id} ticker={self.ticker} status={self.status}>"
