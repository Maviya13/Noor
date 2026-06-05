"""
Celery tasks for Noor.

generate_report_task: the main async research task.

Architecture note:
  Celery workers are synchronous by default. We use asyncio.new_event_loop()
  to run the async NoorAgent from within the synchronous task.
  Each task invocation gets its own event loop (not shared).
"""

import asyncio
import logging

from celery import Task

from workers.celery_app import celery_app

logger = logging.getLogger(__name__)


# ── Async-capable base task ────────────────────────────────────────────────────

class AsyncTask(Task):
    """
    Base task class that provides a dedicated event loop per task instance.
    The loop is created lazily and reused within a worker process lifecycle.
    """
    abstract = True
    _loop: asyncio.AbstractEventLoop | None = None

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
        return self._loop


# ── Report generation task ────────────────────────────────────────────────────

@celery_app.task(
    bind=True,
    base=AsyncTask,
    name="workers.tasks.generate_report_task",
    max_retries=0,  # No automatic retry — the agent handles its own backtracking
)
def generate_report_task(self: AsyncTask, ticker: str, report_id: str) -> dict:
    """
    Celery task that generates an investment research report.

    Steps:
      1. Set report status → RUNNING
      2. Run NoorAgent.run(ticker)
      3. On success: store report_data, set status → COMPLETED
      4. On failure: store error_message, set status → FAILED

    Returns a summary dict (stored in Celery result backend).
    """
    logger.info("Task started: ticker=%s report_id=%s", ticker, report_id)
    return self.loop.run_until_complete(_run_report_async(ticker, report_id))


async def _run_report_async(ticker: str, report_id: str) -> dict:
    """
    Async implementation of the report generation task.
    Runs within the task's event loop.
    """
    from sqlalchemy import select

    from app.agent.react_loop import NoorAgent
    from app.core.database import AsyncSessionLocal
    from app.models.report import Report, ReportStatus

    async with AsyncSessionLocal() as session:
        # ── Fetch the report record ───────────────────────────────────────────
        result = await session.execute(
            select(Report).where(Report.id == report_id)
        )
        report = result.scalar_one_or_none()

        if report is None:
            logger.error("Report %s not found in DB — aborting", report_id)
            return {"status": "error", "error": "Report record not found"}

        # ── Mark as RUNNING ───────────────────────────────────────────────────
        report.status = ReportStatus.RUNNING
        await session.commit()

        # ── Run the agent ─────────────────────────────────────────────────────
        try:
            agent = NoorAgent()
            report_result = await agent.run(ticker)

            report.status = ReportStatus.COMPLETED
            report.report_data = report_result.model_dump(mode="json")
            await session.commit()

            logger.info("Report %s COMPLETED for ticker=%s", report_id, ticker)
            return {"status": "completed", "ticker": ticker}

        except Exception as exc:
            logger.exception("Report %s FAILED for ticker=%s: %s", report_id, ticker, exc)
            report.status = ReportStatus.FAILED
            report.error_message = str(exc)[:1000]
            await session.commit()
            return {"status": "failed", "error": str(exc)[:500]}
