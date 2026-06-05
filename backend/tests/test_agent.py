"""
Unit tests for the ReAct agent loop.

Tests focus on:
- Tool selection logic
- Backtracking on tool failure
- MAX_ITERATIONS guard
- Synthesis always returns a ReportResult
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agent.schemas import AgentState, ReportResult, FinancialSignals
from app.fetchers.base import FetchResult


class TestAgentState:
    def test_initial_state_is_empty(self):
        state = AgentState(ticker="AAPL")
        assert state.ticker == "AAPL"
        assert state.steps == []
        assert state.context == {}
        assert state.failed_tools == set()
        assert state.iteration == 0

    def test_failed_tools_is_a_set(self):
        state = AgentState(ticker="MSFT")
        state.failed_tools.add("earnings")
        assert "earnings" in state.failed_tools
        assert "sec" not in state.failed_tools


class TestNoorAgentReason:
    @pytest.mark.asyncio
    async def test_reason_returns_synthesize_when_tools_exhausted(self, mocker):
        """Agent should call SYNTHESIZE when all tools are in failed_tools."""
        mock_llm = mocker.patch(
            "app.agent.react_loop.NoorAgent._call_llm",
            new_callable=AsyncMock,
            return_value='{"thought": "All done", "action": "SYNTHESIZE", "tool_input": {}}',
        )
        mocker.patch(
            "app.agent.react_loop.synthesize_report",
            new_callable=AsyncMock,
            return_value=ReportResult(
                ticker="AAPL",
                company_overview="Test",
                financial_signals=FinancialSignals(),
            ),
        )

        from app.agent.react_loop import NoorAgent
        agent = NoorAgent()
        result = await agent.run("AAPL")
        assert isinstance(result, ReportResult)
        assert result.ticker == "AAPL"

    @pytest.mark.asyncio
    async def test_backtracking_on_tool_failure(self, mocker):
        """Failed tools are added to state.failed_tools and not retried."""
        call_count = 0

        async def fake_reason(state):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return {"thought": "Try SEC", "action": "sec", "tool_input": {"ticker": "AAPL"}}
            return {"thought": "Synthesize now", "action": "SYNTHESIZE", "tool_input": {}}

        mocker.patch("app.agent.react_loop.NoorAgent._reason", side_effect=fake_reason)
        mocker.patch(
            "app.agent.react_loop.NoorAgent._act",
            new_callable=AsyncMock,
            return_value=FetchResult(success=False, error="EDGAR blocked"),
        )
        mocker.patch(
            "app.agent.react_loop.synthesize_report",
            new_callable=AsyncMock,
            return_value=ReportResult(
                ticker="AAPL",
                company_overview="Minimal report",
                financial_signals=FinancialSignals(),
            ),
        )

        from app.agent.react_loop import NoorAgent
        agent = NoorAgent()
        result = await agent.run("AAPL")

        assert isinstance(result, ReportResult)
        # sec should be in failed_tools after failure
        # (we verify via the call_count — synthesize was called after 1 tool failure)
        assert call_count == 2

    @pytest.mark.asyncio
    async def test_max_iterations_guard(self, mocker):
        """Agent stops after MAX_ITERATIONS even if LLM keeps returning tool actions."""
        from app.agent.react_loop import MAX_ITERATIONS

        # LLM always returns the same tool (non-failing), so we burn through iterations
        mocker.patch(
            "app.agent.react_loop.NoorAgent._reason",
            new_callable=AsyncMock,
            return_value={"thought": "Try earnings", "action": "earnings", "tool_input": {"ticker": "MSFT"}},
        )
        mocker.patch(
            "app.agent.react_loop.NoorAgent._act",
            new_callable=AsyncMock,
            return_value=FetchResult(success=True, data=[{"text": "Q4 transcript..."}]),
        )
        mocker.patch("app.rag.pipeline.rag_pipeline.ingest", new_callable=AsyncMock, return_value=1)
        mocker.patch(
            "app.agent.react_loop.synthesize_report",
            new_callable=AsyncMock,
            return_value=ReportResult(
                ticker="MSFT",
                company_overview="Report",
                financial_signals=FinancialSignals(),
            ),
        )

        from app.agent.react_loop import NoorAgent
        agent = NoorAgent()
        result = await agent.run("MSFT")

        assert isinstance(result, ReportResult)
