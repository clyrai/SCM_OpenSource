"""
Python SDK wrapper for SCM runtime.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from src.chat.engine import ChatEngine
from src.core.profiles import list_runtime_profiles, normalize_profile_name


class SCMEngine:
    """
    High-level SDK wrapper around the SCM runtime.

    Example:
        engine = SCMEngine(session_id="demo", profile="chatbot", sandbox=True)
        engine.add_memory("My name is Alice")
        print(engine.search_memory("what is my name?"))
    """

    def __init__(
        self,
        session_id: str = "default",
        profile: str = "chatbot",
        sandbox: bool = False,
        auto_sleep: Optional[bool] = None,
        sleep_check_interval: Optional[int] = None,
        offline: bool = False,
    ) -> None:
        self.session_id = session_id
        self.profile = normalize_profile_name(profile)
        self.sandbox = bool(sandbox)
        self.offline = bool(offline)
        llm = None
        encoder = None
        if self.offline:
            from src.core.encoder import MeaningEncoder
            from src.llm import OfflineLLM

            llm = OfflineLLM()
            encoder = MeaningEncoder(llm=None, embedding_backend="hash")
        self._engine = ChatEngine(
            llm=llm,
            encoder=encoder,
            session_id=self.session_id,
            profile=self.profile,
            sandbox_mode=self.sandbox,
            enable_persistence=not self.sandbox,
            enable_auto_sleep=auto_sleep,
            sleep_check_interval=sleep_check_interval,
        )

    @property
    def engine(self) -> ChatEngine:
        return self._engine

    def add_memory(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        replaces_prior: bool = False,
    ) -> Dict[str, Any]:
        """Store a user fact, event, or observation in SCM memory."""
        from src.integrations.tools import _add_memory_handler

        return _add_memory_handler(
            {
                "text": text,
                "metadata": metadata or {},
                "replaces_prior": replaces_prior,
                "user_id": self.session_id,
            },
            self._engine,
        )

    def search_memory(self, query: str, limit: int = 5) -> Dict[str, Any]:
        """Retrieve memories relevant to a query."""
        from src.integrations.tools import _search_memory_handler

        return _search_memory_handler(
            {
                "query": query,
                "limit": limit,
                "user_id": self.session_id,
            },
            self._engine,
        )

    def sleep(self, mode: str = "deep") -> Dict[str, Any]:
        """Run a sleep cycle: consolidation, schema extraction, forgetting, and curiosity."""
        from src.integrations.tools import _consolidate_handler

        return _consolidate_handler(
            {
                "mode": mode,
                "user_id": self.session_id,
            },
            self._engine,
        )

    def wake_summary(
        self,
        since_hours: Optional[float] = 24.0,
        max_insights: int = 6,
        include_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        """Return what SCM learned during recent idle/sleep time."""
        from src.integrations.tools import _wake_summary_handler

        payload = _wake_summary_handler(
            {
                "since_hours": since_hours if since_hours is not None else 24.0,
                "user_id": self.session_id,
            },
            self._engine,
        )
        if not include_diagnostics:
            payload.pop("diagnostics", None)
        if "insights" in payload:
            payload["insights"] = payload["insights"][:max_insights]
        return payload

    def forget(self, memory_id: str) -> Dict[str, Any]:
        """Suppress a specific memory by id."""
        from src.integrations.tools import _forget_handler

        return _forget_handler(
            {
                "memory_id": memory_id,
                "user_id": self.session_id,
            },
            self._engine,
        )

    def message(self, text: str) -> Tuple[str, Dict[str, Any]]:
        """Conversational helper: ingest a user turn and return an assistant response."""
        return self._engine.chat(text)

    consolidate = sleep

    def memory_report(self) -> Dict[str, Any]:
        return self._engine.get_memory_report()

    def export_memory(
        self,
        include_suppressed: bool = True,
        include_superseded: bool = True,
    ) -> Dict[str, Any]:
        return self._engine.export_memory(
            include_suppressed=include_suppressed,
            include_superseded=include_superseded,
        )

    def import_memory(self, payload: Dict[str, Any], replace_existing: bool = False) -> Dict[str, int]:
        return self._engine.import_memory(payload=payload, replace_existing=replace_existing)

    def reset(self, clear_persistence: bool = False) -> None:
        self._engine.reset_memory(clear_persistence=clear_persistence)

    def close(self) -> bool:
        return self._engine.save_session()


def list_profiles() -> Dict[str, Dict[str, Any]]:
    return list_runtime_profiles()
