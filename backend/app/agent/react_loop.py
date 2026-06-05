"""
NoorAgent — hand-rolled ReAct (Reason-Act-Observe) loop.

Algorithm:
  for iteration in range(MAX_ITERATIONS):
    1. REASON  → ask LLM: "what tool should I call next?"
    2. ACT     → call the chosen tool
    3. OBSERVE → record success/failure
    4. If failed → add to failed_tools (won't be retried)
    5. If success → store data, ingest into RAG
    6. If LLM says SYNTHESIZE (or max iterations reached) → break
  SYNTHESIZE → call LLM with full context → return ReportResult

Design choices:
- MAX_ITERATIONS = 8 prevents runaway loops (and LLM costs)
- 7-second inter-call delay honours Gemini free-tier 10 RPM limit
- JSON parsing is robust: strips markdown fences, falls back to regex extraction
- Backtracking: failed_tools set is passed to the REASON prompt so the LLM
  never retries a failed tool
"""

import asyncio
import json
import logging
import os
import re
from typing import Any

import litellm

from app.agent.prompts import REASON_PROMPT, SYSTEM_PROMPT
from app.agent.schemas import AgentState, AgentStep, ReportResult
from app.agent.tools import TOOLS
from app.core.config import settings
from app.rag.pipeline import rag_pipeline

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 8


def _strip_fences(raw: str) -> str:
    """Remove markdown code fences (```json ... ```) from an LLM response."""
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        # Drop first and last fence lines
        inner = lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]
        return "\n".join(inner)
    return raw


def _parse_json(raw: str) -> dict[str, Any]:
    """
    Parse JSON from an LLM response.
    Tries direct parse first, then regex extraction as fallback.
    """
    clean = _strip_fences(raw)
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        # Try to extract the first {...} block
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        raise ValueError(f"Could not parse LLM response as JSON:\n{raw[:300]}")


class NoorAgent:
    """
    Hand-rolled ReAct agent for investment research.

    One instance per report job — not shared across requests.
    """

    def __init__(self) -> None:
        self._configure_litellm()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _configure_litellm(self) -> None:
        """Inject Google API key into the environment for litellm."""
        if settings.google_api_key:
            os.environ["GEMINI_API_KEY"] = settings.google_api_key
        # Suppress litellm verbose logging
        litellm.set_verbose = False

    # ── LLM call ──────────────────────────────────────────────────────────────

    async def _call_llm(self, messages: list[dict]) -> str:
        """
        Call the configured LLM with a rate-limit delay.
        Raises on LLM errors (caller decides how to handle).
        """
        await asyncio.sleep(settings.llm_call_delay_seconds)
        response = await litellm.acompletion(
            model=settings.litellm_model,
            messages=messages,
            temperature=0.1,
            max_tokens=2048,
        )
        return response.choices[0].message.content or ""

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _tool_descriptions(self, exclude: set[str] | None = None) -> str:
        exclude = exclude or set()
        return "\n".join(
            f"- {name}: {tool.description}"
            for name, tool in TOOLS.items()
            if name not in exclude
        )

    def _context_summary(self, state: AgentState) -> str:
        if not state.context:
            return "  (none yet)"
        lines = []
        for tool_name, data in state.context.items():
            count = len(data) if isinstance(data, list) else 1
            lines.append(f"  {tool_name}: {count} item(s) fetched")
        return "\n".join(lines)

    # ── REASON ────────────────────────────────────────────────────────────────

    async def _reason(self, state: AgentState) -> dict[str, Any]:
        """
        Ask the LLM which tool to call next (or to SYNTHESIZE).
        Returns parsed JSON dict with keys: thought, action, tool_input.
        """
        available = self._tool_descriptions(exclude=state.failed_tools)
        prompt = REASON_PROMPT.format(
            ticker=state.ticker,
            iteration=state.iteration,
            max_iterations=MAX_ITERATIONS,
            tools_used=", ".join(state.context.keys()) or "none",
            failed_tools=", ".join(state.failed_tools) or "none",
            context_summary=self._context_summary(state),
            available_tools=available or "  (all tools exhausted — proceed to SYNTHESIZE)",
        )
        system = SYSTEM_PROMPT.format(
            tool_descriptions=self._tool_descriptions()
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        raw = await self._call_llm(messages)
        return _parse_json(raw)

    # ── ACT ───────────────────────────────────────────────────────────────────

    async def _act(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ):
        """
        Execute a tool. Returns the FetchResult (or a synthetic failure result).
        Never raises — all exceptions are caught and returned as failure.
        """
        from app.fetchers.base import FetchResult

        tool = TOOLS.get(tool_name)
        if not tool:
            return FetchResult(success=False, error=f"Unknown tool: {tool_name!r}")

        try:
            return await tool.fn(**tool_input)
        except Exception as exc:
            logger.exception("Tool %r raised exception: %s", tool_name, exc)
            return FetchResult(success=False, error=str(exc))

    # ── Main loop ─────────────────────────────────────────────────────────────

    async def run(self, ticker: str) -> ReportResult:
        """
        Execute the full ReAct loop for `ticker` and return a ReportResult.

        Phases:
          1. ReAct loop — gather data (up to MAX_ITERATIONS rounds)
          2. Synthesise  — pass context to LLM, return structured report
        """
        from app.agent.synthesizer import synthesize_report

        state = AgentState(ticker=ticker)
        logger.info("[%s] NoorAgent starting (model=%s)", ticker, settings.litellm_model)

        for i in range(MAX_ITERATIONS):
            state.iteration = i + 1
            logger.info("[%s] Iteration %d/%d", ticker, state.iteration, MAX_ITERATIONS)

            # ── REASON ───────────────────────────────────────────────────────
            try:
                decision = await self._reason(state)
            except Exception as exc:
                logger.error("[%s] REASON step failed: %s — breaking loop", ticker, exc)
                break

            thought = decision.get("thought", "")
            action = (decision.get("action") or "").strip().lower()

            logger.info("[%s] Thought: %s", ticker, thought[:120])
            logger.info("[%s] Action: %s", ticker, action)

            # ── Check for SYNTHESIZE ──────────────────────────────────────────
            if action == "synthesize":
                logger.info("[%s] Agent chose to synthesize at iteration %d", ticker, state.iteration)
                break

            # ── Validate tool ─────────────────────────────────────────────────
            if action not in TOOLS:
                logger.warning("[%s] Unknown action %r — treating as synthesize", ticker, action)
                break

            if action in state.failed_tools:
                logger.warning("[%s] LLM tried to reuse failed tool %r — skipping", ticker, action)
                continue

            # ── ACT ──────────────────────────────────────────────────────────
            raw_input = decision.get("tool_input") or {}
            tool_input = {**raw_input, "ticker": ticker}  # always inject ticker

            result = await self._act(action, tool_input)

            # ── OBSERVE ───────────────────────────────────────────────────────
            success_flag = bool(result.success)
            is_skipped = bool(getattr(result, "skipped", False))

            if success_flag and result.data:
                observation = f"Success: retrieved {len(result.data) if isinstance(result.data, list) else 1} item(s)"
                state.context[action] = result.data

                # Ingest fetched documents into the RAG pipeline
                docs_to_ingest = (
                    result.data if isinstance(result.data, list) else [result.data]
                )
                try:
                    ingested = await rag_pipeline.ingest(ticker, docs_to_ingest)
                    logger.info("[%s] RAG ingested %d chunks from %s", ticker, ingested, action)
                except Exception as exc:
                    logger.warning("[%s] RAG ingest failed (non-fatal): %s", ticker, exc)

            elif is_skipped:
                observation = f"Skipped: {result.error}"
                state.failed_tools.add(action)  # Don't retry skipped-config tools
            else:
                observation = f"Failed: {result.error}"
                state.failed_tools.add(action)  # Backtrack

            step = AgentStep(
                iteration=state.iteration,
                thought=thought,
                tool=action,
                tool_input=tool_input,
                observation=observation,
                success=success_flag,
            )
            state.steps.append(step)
            logger.info("[%s] Observation: %s", ticker, observation)

            # ── Early exit if all tools are done or failed ────────────────────
            remaining = set(TOOLS.keys()) - set(state.context.keys()) - state.failed_tools
            if not remaining:
                logger.info("[%s] All tools exhausted — proceeding to synthesis", ticker)
                break

        # ── SYNTHESIZE ────────────────────────────────────────────────────────
        logger.info(
            "[%s] Synthesising from %d source(s): %s",
            ticker,
            len(state.context),
            list(state.context.keys()),
        )
        return await synthesize_report(state)
