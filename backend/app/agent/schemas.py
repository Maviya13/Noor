"""
Pydantic v2 schemas for the ReAct agent and the structured report output.

These schemas are:
1. Used internally by the agent (AgentState, AgentStep)
2. Returned from the API (ReportResult and its nested types)
3. Serialised to JSONB and stored in the reports table
"""

import enum
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────

class SentimentType(str, enum.Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


# ── Report sub-schemas ────────────────────────────────────────────────────────

class NewsItem(BaseModel):
    """One news article with sentiment."""
    title: str
    description: str = ""
    url: str = ""
    published_at: str = ""
    source: str = ""
    sentiment: SentimentType = SentimentType.NEUTRAL


class FinancialSignals(BaseModel):
    """Key financial signals extracted from filings."""
    revenue_trend: str = ""
    debt_level: str = ""
    profitability: str = ""
    key_metrics: list[str] = Field(default_factory=list)


class DataSource(BaseModel):
    """A data source used to generate the report."""
    name: str
    type: str   # "SEC", "News", "Earnings", "RAG"
    date: str = ""
    url: str = ""


class ReportResult(BaseModel):
    """
    The complete structured research report.
    Serialised to JSONB when stored in the DB.
    """
    ticker: str
    company_overview: str
    news_summary: list[NewsItem] = Field(default_factory=list)
    financial_signals: FinancialSignals = Field(default_factory=FinancialSignals)
    risks: list[str] = Field(default_factory=list)
    data_sources: list[DataSource] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    agent_iterations: int = 0
    tools_used: list[str] = Field(default_factory=list)


# ── Agent state ───────────────────────────────────────────────────────────────

class AgentStep(BaseModel):
    """Record of a single REASON → ACT → OBSERVE cycle."""
    iteration: int
    thought: str
    tool: str
    tool_input: dict[str, Any]
    observation: str
    success: bool


class AgentState(BaseModel):
    """
    Mutable agent state passed through the ReAct loop.

    `context`:      tool_name → list of fetched documents (populated on success)
    `failed_tools`: tools that errored — excluded from future REASON prompts
    """
    ticker: str
    steps: list[AgentStep] = Field(default_factory=list)
    context: dict[str, Any] = Field(default_factory=dict)
    failed_tools: set[str] = Field(default_factory=set)
    iteration: int = 0

    model_config = {"arbitrary_types_allowed": True}
