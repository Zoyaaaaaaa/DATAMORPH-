"""Base agent class with LLM integration and optional Gemini support."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings

logger = logging.getLogger(__name__)


class BaseAgent:
    """Base class for all platform agents.

    Provides a Gemini LLM client with a deterministic fallback when no
    API key is configured, so the system can run without external LLM calls.
    """

    def __init__(self, name: str, temperature: float = 0.2) -> None:
        self.name = name
        self.temperature = temperature
        self.llm = self._build_llm(settings.GEMINI_MODEL)
        self.fallback_llm = (
            self._build_llm("gemini-2.5-flash")
            if settings.GEMINI_MODEL != "gemini-2.5-flash"
            else None
        )

    def _build_llm(self, model_name: str) -> Optional[ChatGoogleGenerativeAI]:
        if not settings.GEMINI_API_KEY:
            logger.warning(
                "%s: GEMINI_API_KEY not set; running in deterministic fallback mode.",
                self.name,
            )
            return None
        try:
            return ChatGoogleGenerativeAI(
                model=model_name,
                temperature=self.temperature,
                max_tokens=settings.GEMINI_MAX_TOKENS,
                google_api_key=settings.GEMINI_API_KEY,
                max_retries=0,
                timeout=20,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s: failed to initialise Gemini LLM (%s): %s", self.name, model_name, exc)
            return None

    async def ainvoke_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type,
        fallback: Any,
        state: Any = None,
    ) -> Any:
        """Invoke the LLM with structured output and LangSmith tracing."""
        if self.llm is None:
            self.record_log(state, "LLM not configured; using deterministic fallback.")
            return fallback

        import asyncio
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        candidates = [(settings.GEMINI_MODEL, self.llm)]
        if self.fallback_llm is not None:
            candidates.append(("gemini-2.5-flash", self.fallback_llm))

        last_err = ""
        for model_name, client in candidates:
            try:
                start_time = time.time()

                # Wrap in LangSmith trace
                from langchain_core.tracers.context import tracing_v2_enabled

                with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
                    cb.metadata = {
                        "agent_name": self.name,
                        "schema": schema.__name__,
                        "session_id": state.session_id if state else "unknown",
                        "model": model_name,
                    }
                    cb.tags = [self.name, "structured_output", schema.__name__]

                    structured_llm = client.with_structured_output(schema)
                    result = await asyncio.wait_for(structured_llm.ainvoke(messages), timeout=12.0)

                    # Log latency
                    latency_ms = (time.time() - start_time) * 1000
                    self.record_log(state, f"LLM ({model_name}) succeeded for {schema.__name__} in {latency_ms:.2f}ms")
                    return result

            except Exception as exc:  # noqa: BLE001
                last_err = str(exc).splitlines()[0][:180] if str(exc) else type(exc).__name__
                self.record_log(state, f"LLM ({model_name}) error ({last_err}); trying next option.")

        self.record_log(state, f"All LLM attempts failed ({last_err}); using deterministic fallback.")
        return fallback

    async def ainvoke_text(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback: str = "",
        state: Any = None,
    ) -> str:
        """Invoke the LLM for plain text with LangSmith tracing."""
        if self.llm is None:
            return fallback

        import asyncio
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        candidates = [(settings.GEMINI_MODEL, self.llm)]
        if self.fallback_llm is not None:
            candidates.append(("gemini-2.5-flash", self.fallback_llm))

        last_err = ""
        for model_name, client in candidates:
            try:
                start_time = time.time()

                # Wrap in LangSmith trace
                from langchain_core.tracers.context import tracing_v2_enabled

                with tracing_v2_enabled(project_name=settings.LANGCHAIN_PROJECT) as cb:
                    cb.metadata = {
                        "agent_name": self.name,
                        "session_id": state.session_id if state else "unknown",
                        "model": model_name,
                    }
                    cb.tags = [self.name, "text_output"]

                    result = await asyncio.wait_for(client.ainvoke(messages), timeout=15.0)

                    # Log latency
                    latency_ms = (time.time() - start_time) * 1000
                    self.record_log(state, f"LLM ({model_name}) text call succeeded in {latency_ms:.2f}ms")

                    content = result.content if hasattr(result, "content") else result
                    if isinstance(content, list):
                        parts = [
                            b.get("text", "") if isinstance(b, dict) else str(b)
                            for b in content
                        ]
                        return "\n".join(p for p in parts if p)
                    return str(content)

            except Exception as exc:  # noqa: BLE001
                last_err = str(exc).splitlines()[0][:180] if str(exc) else type(exc).__name__
                self.record_log(state, f"LLM ({model_name}) text error ({last_err}); trying next option.")

        self.record_log(state, f"All LLM text attempts failed ({last_err}); using fallback.")
        return fallback

    def log(self, message: str) -> None:
        logger.info("[%s] %s", self.name, message)

    def record_log(self, state: Any, message: str) -> None:
        entry = f"[{self.name}] {message}"
        logger.info(entry)
        if state is not None and hasattr(state, "execution_logs"):
            state.execution_logs.append(entry)
