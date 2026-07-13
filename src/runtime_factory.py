"""Shared lifecycle-engine builder for SCM's public product surfaces."""
from __future__ import annotations

import os
from typing import Any, Optional


def build_lifecycle_engine(
    *,
    session_id: str,
    profile: str = "chatbot",
    sandbox_mode: bool = False,
    enable_persistence: Optional[bool] = None,
    enable_auto_sleep: Optional[bool] = None,
    sleep_check_interval: Optional[int] = None,
    offline: bool = False,
    schema_min_repetitions: int = 2,
    llm: Optional[Any] = None,
):
    """Build the same lifecycle-capable engine for SDK, CLI, REST, and demo.

    Public entry points should not silently fall back to the legacy sleep stack,
    which lacks schema extraction and a wake-summary surface. With no provider
    configured, the engine intentionally uses the local hash/heuristic path.
    """
    from .chat import engine as engine_mod
    from .chat.engine import ChatEngine
    from .core.encoder import MeaningEncoder
    from .lifecycle.wake_summary import WakeSummaryBuilder
    from .llm import OfflineLLM
    from .sleep.deep_sleep import DeepSleep
    from .sleep.schema_extractor import SchemaExtractor, SchemaExtractorConfig
    from .sleep.sleep_cycle import SleepCycleOrchestrator, build_configured_curiosity_engine

    engine_mod.HME_ENABLED = True

    provider = "" if offline else os.environ.get("LLM_PROVIDER", "").strip().lower()
    if llm is None:
        llm = OfflineLLM()
        if provider in {"ollama", "deepseek", "openai"}:
            try:
                from .llm import LLMExtractor

                llm = LLMExtractor(provider=provider)
            except Exception:
                # SCM remains useful offline when a provider is unavailable or its
                # optional client package/key has not been configured yet.
                llm = OfflineLLM()

    encoder = MeaningEncoder(
        llm=None if getattr(llm, "provider", None) == "offline" else llm,
        embedding_backend="hash" if getattr(llm, "provider", None) == "offline" else None,
    )
    curiosity_engine = build_configured_curiosity_engine(llm=llm)
    deep_sleep = DeepSleep(
        enable_synthesis=False,
        enable_schema_extraction=True,
        schema_extractor=SchemaExtractor(
            config=SchemaExtractorConfig(
                enabled=True,
                min_repetitions=max(2, int(schema_min_repetitions)),
            )
        ),
        enable_paraphrase=True,
        enable_curiosity=curiosity_engine is not None,
        curiosity_engine=curiosity_engine,
    )
    orchestrator = SleepCycleOrchestrator(deep_sleep=deep_sleep)
    persistence = (not sandbox_mode) if enable_persistence is None else bool(enable_persistence)
    engine = ChatEngine(
        llm=llm,
        encoder=encoder,
        sleep_orchestrator=orchestrator,
        session_id=session_id,
        profile=profile,
        sandbox_mode=sandbox_mode,
        enable_persistence=persistence,
        enable_auto_sleep=enable_auto_sleep,
        sleep_check_interval=sleep_check_interval,
    )
    engine._wake_summary_builder = WakeSummaryBuilder(engine=engine)
    return engine
