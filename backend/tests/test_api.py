"""
Integration tests for the FastAPI research endpoints.

Uses the ASGI test client — no real DB, Celery, or LLM calls.
Celery task dispatch is mocked to prevent actual job enqueueing.
"""

import uuid

import pytest

from app.models.report import Report, ReportStatus


class TestSubmitResearch:
    @pytest.mark.asyncio
    async def test_valid_ticker_returns_202(self, client, mocker):
        """Valid ticker submission returns 202 Accepted with job_id."""
        mocker.patch(
            "workers.tasks.generate_report_task.apply_async",
        )
        response = await client.post("/api/research/AAPL")
        assert response.status_code == 202
        data = response.json()
        assert "job_id" in data
        assert data["ticker"] == "AAPL"
        assert data["status"] == "pending"

    @pytest.mark.asyncio
    async def test_invalid_ticker_returns_400(self, client):
        """Invalid ticker format returns 400."""
        response = await client.post("/api/research/not-a-ticker")
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_lowercase_ticker_normalised(self, client, mocker):
        """Lowercase ticker is normalised to uppercase."""
        mocker.patch("workers.tasks.generate_report_task.apply_async")
        response = await client.post("/api/research/aapl")
        assert response.status_code == 202
        assert response.json()["ticker"] == "AAPL"

    @pytest.mark.asyncio
    async def test_ticker_too_long_returns_400(self, client):
        """Ticker longer than 5 chars returns 400."""
        response = await client.post("/api/research/TOOLONG")
        assert response.status_code == 400


class TestGetResearchStatus:
    @pytest.mark.asyncio
    async def test_returns_404_when_no_report(self, client):
        """No report found → 404."""
        response = await client.get("/api/research/TSLA/status")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_returns_pending_status(self, client, db_session, mocker):
        """Returns pending status for a recently submitted job."""
        mocker.patch("workers.tasks.generate_report_task.apply_async")

        # Submit first
        submit_resp = await client.post("/api/research/GOOGL")
        assert submit_resp.status_code == 202

        # Check status
        status_resp = await client.get("/api/research/GOOGL/status")
        assert status_resp.status_code == 200
        data = status_resp.json()
        assert data["ticker"] == "GOOGL"
        assert data["status"] in ("pending", "running")

    @pytest.mark.asyncio
    async def test_returns_report_data_when_completed(self, client, db_session, mocker):
        """Returns report data when status is completed."""
        # Manually insert a completed report
        report_id = uuid.uuid4()
        report = Report(
            id=report_id,
            ticker="MSFT",
            status=ReportStatus.COMPLETED,
            report_data={
                "ticker": "MSFT",
                "company_overview": "Microsoft is a software company.",
                "news_summary": [],
                "financial_signals": {
                    "revenue_trend": "growing",
                    "debt_level": "moderate",
                    "profitability": "high margins",
                    "key_metrics": [],
                },
                "risks": ["Competition risk"],
                "data_sources": [],
            },
        )
        db_session.add(report)
        await db_session.commit()

        response = await client.get("/api/research/MSFT/status")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert "report" in data
        assert data["report"]["ticker"] == "MSFT"


class TestHealthCheck:
    @pytest.mark.asyncio
    async def test_health_returns_200(self, client, mocker):
        """Health check always returns 200 (status may be 'degraded' without services)."""
        # Mock service checks to avoid needing running services
        mocker.patch(
            "app.api.health.engine.connect",
            side_effect=Exception("No DB in test"),
        )
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "services" in data
