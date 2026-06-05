"""
Synthesizer — calls the LLM with all gathered context and returns a ReportResult.

Separate from react_loop.py to keep concerns clean:
  react_loop.py: decides WHAT data to gather (tool selection, backtracking)
  synthesizer.py: decides HOW to present the data (LLM synthesis, schema parsing)
"""

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from typing import Any

import litellm

from app.agent.prompts import SYNTHESIZE_PROMPT
from app.agent.schemas import (
    AgentState,
    DataSource,
    FinancialSignals,
    NewsItem,
    ReportResult,
    SentimentType,
)
from app.core.config import settings

logger = logging.getLogger(__name__)

# Per-source context limits to avoid blowing up the LLM context window
_SEC_CHARS_PER_FILING = 8_000
_SEC_MAX_FILINGS = 2
_NEWS_MAX_ARTICLES = 15
_EARNINGS_CHARS = 6_000
_RAG_MAX_CHUNKS = 5
_RAG_CHARS_PER_CHUNK = 500


def _format_context(state: AgentState) -> str:
    """
    Serialise the agent's gathered context into a single prompt-safe string.
    Applies per-source truncation to avoid LLM context overflow.
    """
    parts: list[str] = []

    if "sec" in state.context:
        parts.append("=== SEC FILINGS ===")
        for filing in state.context["sec"][:_SEC_MAX_FILINGS]:
            parts.append(
                f"Filing: {filing.get('filing_type', 'Unknown')} "
                f"({filing.get('date', 'Unknown date')})"
            )
            text = (filing.get("text") or filing.get("content") or "")[:_SEC_CHARS_PER_FILING]
            parts.append(text)

    if "news" in state.context:
        parts.append("\n=== RECENT NEWS ===")
        for article in state.context["news"][:_NEWS_MAX_ARTICLES]:
            sentiment = article.get("sentiment", "neutral").upper()
            title = article.get("title", "")
            source = article.get("source", "")
            desc = (article.get("description") or "")[:200]
            pub = article.get("published_at", "")
            parts.append(f"[{sentiment}] {title} ({source}, {pub})")
            if desc:
                parts.append(f"  {desc}")

    if "earnings" in state.context:
        parts.append("\n=== EARNINGS CALL TRANSCRIPT ===")
        for item in state.context["earnings"][:1]:
            text = (item.get("content") or item.get("text") or "")[:_EARNINGS_CHARS]
            source = item.get("source", "")
            parts.append(f"Source: {source}")
            parts.append(text)

    if "rag" in state.context:
        parts.append("\n=== ADDITIONAL CONTEXT (RAG) ===")
        for chunk in state.context["rag"][:_RAG_MAX_CHUNKS]:
            text = (chunk.get("text") or "")[:_RAG_CHARS_PER_CHUNK]
            parts.append(text)

    if not parts:
        return "No data was successfully gathered for this ticker."

    return "\n\n".join(parts)


def _safe_sentiment(value: str) -> SentimentType:
    try:
        return SentimentType(value.lower())
    except (ValueError, AttributeError):
        return SentimentType.NEUTRAL


def _parse_report(raw: str, state: AgentState) -> ReportResult:
    """
    Parse the LLM's JSON response into a ReportResult.
    Returns a minimal ReportResult on parse failure.
    """
    # Strip markdown fences
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        end = len(lines) - 1 if lines[-1].strip().startswith("```") else len(lines)
        clean = "\n".join(lines[1:end])

    try:
        data: dict[str, Any] = json.loads(clean)
    except json.JSONDecodeError:
        # Regex fallback
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                logger.error("Synthesis JSON parse failed completely. Raw: %s", raw[:400])
                return _fallback_report(state, error="JSON parse failed")
        else:
            return _fallback_report(state, error="No JSON found in synthesis response")

    # ── Build NewsItem list ───────────────────────────────────────────────────
    news_items = [
        NewsItem(
            title=item.get("title", ""),
            description=item.get("description", ""),
            url=item.get("url", ""),
            published_at=item.get("published_at", ""),
            source=item.get("source", ""),
            sentiment=_safe_sentiment(item.get("sentiment", "neutral")),
        )
        for item in data.get("news_summary", [])
    ]

    # ── Build FinancialSignals ────────────────────────────────────────────────
    fin = data.get("financial_signals") or {}
    financial_signals = FinancialSignals(
        revenue_trend=fin.get("revenue_trend", ""),
        debt_level=fin.get("debt_level", ""),
        profitability=fin.get("profitability", ""),
        key_metrics=fin.get("key_metrics", []),
    )

    # ── Build DataSource list ─────────────────────────────────────────────────
    source_map = {
        "sec": "SEC EDGAR",
        "news": "NewsAPI",
        "earnings": "Earnings Transcript",
        "rag": "Qdrant RAG",
    }
    # Start with what the LLM returned
    sources: list[DataSource] = [
        DataSource(
            name=s.get("name", ""),
            type=s.get("type", ""),
            date=s.get("date", ""),
            url=s.get("url", ""),
        )
        for s in data.get("data_sources", [])
    ]
    # Add sources from the agent's actual context (dedup by name)
    existing_names = {s.name for s in sources}
    for tool_name, label in source_map.items():
        if tool_name in state.context and label not in existing_names:
            sources.append(DataSource(
                name=label,
                type=tool_name.upper(),
                date=datetime.utcnow().strftime("%Y-%m-%d"),
            ))

    return ReportResult(
        ticker=state.ticker.upper(),
        company_overview=data.get("company_overview", ""),
        news_summary=news_items,
        financial_signals=financial_signals,
        risks=data.get("risks", []),
        data_sources=sources,
        generated_at=datetime.utcnow(),
        agent_iterations=state.iteration,
        tools_used=list(state.context.keys()),
    )


def _fallback_report(state: AgentState, error: str = "") -> ReportResult:
    """Minimal report when synthesis fails completely."""
    note = (
        f"Report synthesis encountered an issue: {error}. "
        f"Data was gathered from: {', '.join(state.context.keys()) or 'no sources'}. "
        "Please retry the request."
    )
    return ReportResult(
        ticker=state.ticker.upper(),
        company_overview=note,
        financial_signals=FinancialSignals(),
        generated_at=datetime.utcnow(),
        agent_iterations=state.iteration,
        tools_used=list(state.context.keys()),
    )


async def synthesize_report(state: AgentState) -> ReportResult:
    """
    Pass the agent's gathered context to the LLM and return a structured ReportResult.

    Applies the 7-second rate-limit delay before the LLM call.
    """
    if settings.google_api_key:
        os.environ["GEMINI_API_KEY"] = settings.google_api_key

    context_str = _format_context(state)
    prompt = SYNTHESIZE_PROMPT.format(
        ticker=state.ticker.upper(),
        context=context_str,
    )

    await asyncio.sleep(settings.llm_call_delay_seconds)

    try:
        response = await litellm.acompletion(
            model=settings.litellm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=4096,
        )
        raw = response.choices[0].message.content or ""
        return _parse_report(raw, state)

    except Exception as exc:
        logger.exception("[%s] Synthesis LLM call failed: %s", state.ticker, exc)
        return _fallback_report(state, error=str(exc))
