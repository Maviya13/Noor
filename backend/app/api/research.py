"""
Research API routes.

POST /api/research/{ticker}
  - Rate limited: 5 requests/IP/hour (slowapi)
  - Validates ticker format (1–5 uppercase letters)
  - Creates a Report row in PostgreSQL
  - Enqueues generate_report_task to Celery
  - Returns 202 Accepted with job_id

GET /api/research/{ticker}/status
  - Returns the latest report for the ticker
  - Includes full report_data when status=completed
"""

import logging
import re
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.report import Report, ReportStatus

router = APIRouter(prefix="/api/research", tags=["research"])
limiter = Limiter(key_func=get_remote_address)
logger = logging.getLogger(__name__)

# Ticker validation: 1–5 uppercase letters (NYSE/NASDAQ convention)
_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")


def _validate_ticker(ticker: str) -> str:
    """Normalise and validate a ticker symbol. Raises 400 if invalid."""
    ticker = ticker.upper().strip()
    if not _TICKER_RE.match(ticker):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Invalid ticker symbol '{ticker}'. "
                "Must be 1–5 uppercase letters (e.g. AAPL, MSFT, GOOGL)."
            ),
        )
    return ticker


# ── POST /api/research/{ticker} ───────────────────────────────────────────────

@router.post(
    "/{ticker}",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a research report request",
    responses={
        202: {"description": "Job enqueued — poll /status for results"},
        400: {"description": "Invalid ticker symbol"},
        429: {"description": "Rate limit exceeded (5 requests/IP/hour)"},
    },
)
@limiter.limit(f"{settings.rate_limit_per_hour}/hour")
async def submit_research(
    request: Request,  # required by slowapi
    ticker: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Enqueue an async research report generation job for `ticker`.

    Returns a `job_id` immediately. Poll `GET /api/research/{ticker}/status`
    to retrieve the report when ready (~60–120 seconds).
    """
    ticker = _validate_ticker(ticker)

    # Create the DB record
    report_id = uuid.uuid4()
    report = Report(
        id=report_id,
        ticker=ticker,
        status=ReportStatus.PENDING,
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)

    # Enqueue to Celery
    from workers.tasks import generate_report_task
    generate_report_task.apply_async(
        args=[ticker, str(report_id)],
        queue="research",
        task_id=str(report_id),
    )

    logger.info("Enqueued research job: ticker=%s job_id=%s", ticker, report_id)
    return {
        "job_id": str(report_id),
        "ticker": ticker,
        "status": "pending",
        "poll_url": f"/api/research/{ticker}/status",
        "message": (
            f"Research report for {ticker} is being generated. "
            f"This typically takes 60–120 seconds. "
            f"Poll {'/api/research/' + ticker + '/status'} for updates."
        ),
    }


# ── GET /api/research/{ticker}/status ─────────────────────────────────────────

@router.get(
    "/{ticker}/status",
    summary="Get research report status",
    responses={
        200: {"description": "Status (and report if completed)"},
        400: {"description": "Invalid ticker symbol"},
        404: {"description": "No report found for this ticker"},
    },
)
async def get_research_status(
    ticker: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """
    Return the status of the most recent research report for `ticker`.

    When `status == "completed"`, the full structured report is included
    in the `report` field.
    """
    ticker = _validate_ticker(ticker)

    result = await db.execute(
        select(Report)
        .where(Report.ticker == ticker)
        .order_by(desc(Report.created_at))
        .limit(1)
    )
    report = result.scalar_one_or_none()

    if report is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                f"No research report found for '{ticker}'. "
                f"Submit a POST request to /api/research/{ticker} first."
            ),
        )

    response: dict = {
        "job_id": str(report.id),
        "ticker": report.ticker,
        "status": report.status.value,
        "created_at": report.created_at.isoformat(),
        "updated_at": report.updated_at.isoformat(),
    }

    if report.status == ReportStatus.COMPLETED:
        response["report"] = report.report_data
    elif report.status == ReportStatus.FAILED:
        response["error"] = report.error_message

    return response
