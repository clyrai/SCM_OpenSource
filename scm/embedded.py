"""Primary embedded SCM runtime: no server, account, or base URL required."""
from __future__ import annotations

import os
from pathlib import Path
import threading
from typing import Any, Dict, Optional

from src.integrations.mcp_server import UserEnginePool
from src.integrations.postgres_state_store import PostgresStateStore
from src.integrations.tools import get_tool
from src.integrations.user_state_store import UserStateStore


class SCMIdentityError(ValueError):
    """Raised when an embedded operation has no safe user identity."""


class SCM:
    """Embedded, lifecycle-complete memory for Python and agent runtimes.

    `SCM(user_id="alice")` is the single-user path. Multi-user services create
    `SCM(namespace="my-app")` once and bind users with `for_user(...)` or the
    LangChain runtime context.
    """

    def __init__(
        self,
        user_id: Optional[str] = None,
        *,
        namespace: str = "default",
        data_dir: Optional[str | Path] = None,
        auto_sleep: bool = True,
        idle_threshold_seconds: float = 300.0,
        sweep_interval_seconds: float = 30.0,
        encryption_key: Optional[str] = None,
        state_store: Optional[Any] = None,
    ) -> None:
        self.user_id = self._normalize_optional_user(user_id)
        self.namespace = self._normalize_namespace(namespace)
        self._model_adapter: Optional[Any] = None
        self._model_lock = threading.Lock()

        if state_store is None:
            database_url = os.environ.get("SCM_DATABASE_URL", "").strip()
            if database_url:
                state_store = PostgresStateStore(
                    database_url,
                    encryption_key=encryption_key,
                )
            else:
                root = (
                    Path(data_dir).expanduser()
                    if data_dir is not None
                    else Path(
                        os.environ.get("SCM_DATA_DIR", str(Path.home() / ".scm"))
                    ).expanduser()
                )
                state_store = UserStateStore(
                    root=root / "users",
                    enabled=True,
                    encryption_key=encryption_key,
                )

        self._pool = UserEnginePool(
            idle_threshold_sec=float(idle_threshold_seconds),
            sweep_interval_sec=float(sweep_interval_seconds),
            auto_sleep=bool(auto_sleep),
            persistence=True,
            state_store=state_store,
            engine_factory=self._build_engine,
            circadian_config=False,
        )
        self._closed = False
        self._pool.start()

    def _build_engine(self, storage_user_id: str):
        from src.runtime_factory import build_lifecycle_engine

        return build_lifecycle_engine(
            session_id=f"embedded_{storage_user_id}",
            profile="agent",
            sandbox_mode=True,
            enable_persistence=False,
            enable_auto_sleep=False,
            offline=self._model_adapter is None,
            llm=self._model_adapter,
        )

    def _bind_langchain_model(self, model: Any) -> None:
        """Reuse the attached agent model for future memory extraction."""
        if model is None:
            return
        with self._model_lock:
            if (
                self._model_adapter is not None
                and getattr(self._model_adapter, "model", None) is model
            ):
                return
            from .langchain import LangChainModelAdapter

            adapter = LangChainModelAdapter(model)
            self._model_adapter = adapter
            with self._pool._pool_lock:
                engines = list(self._pool._engines.values())
            for engine in engines:
                engine.llm = adapter
                engine.encoder.llm = adapter

    @staticmethod
    def _normalize_optional_user(user_id: Optional[str]) -> Optional[str]:
        if user_id is None:
            return None
        value = str(user_id).strip()
        if not value:
            raise SCMIdentityError("user_id must not be empty")
        if len(value) > 256:
            raise SCMIdentityError("user_id must be 256 characters or fewer")
        return value

    @staticmethod
    def _normalize_namespace(namespace: str) -> str:
        value = str(namespace or "default").strip()
        if not value:
            raise SCMIdentityError("namespace must not be empty")
        if len(value) > 128:
            raise SCMIdentityError("namespace must be 128 characters or fewer")
        return value

    def _resolve_user(self, user_id: Optional[str] = None) -> tuple[str, str]:
        public_user = self._normalize_optional_user(user_id) or self.user_id
        if public_user is None:
            raise SCMIdentityError(
                "user_id is required for an unbound SCM instance; "
                "use SCM(user_id='...') or scm.for_user('...')"
            )
        if self.user_id is not None and user_id is not None and public_user != self.user_id:
            raise SCMIdentityError("cannot override the bound SCM user_id")
        return public_user, f"{self.namespace}::{public_user}"

    @staticmethod
    def _public_result(result: Dict[str, Any], user_id: str) -> Dict[str, Any]:
        payload = dict(result)
        if "user_id" in payload:
            payload["user_id"] = user_id
        return payload

    def _call(
        self,
        tool_name: str,
        args: Dict[str, Any],
        *,
        user_id: Optional[str] = None,
        bump_activity: bool,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        public_user, storage_user = self._resolve_user(user_id)
        tool = get_tool(tool_name)
        if tool is None:
            raise RuntimeError(f"unknown SCM tool: {tool_name}")
        payload = dict(args)
        payload["user_id"] = storage_user
        result = self._pool.call_handler(
            tool_name,
            payload,
            tool.handler,
            bump_activity=bump_activity,
            idempotency_key=idempotency_key,
        )
        return self._public_result(result, public_user)

    def add_memory(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        replaces_prior: bool = False,
        *,
        user_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store a user fact, event, preference, or observation durably."""
        value = str(text or "").strip()
        if not value:
            raise ValueError("text is required")
        return self._call(
            "add_memory",
            {
                "text": value,
                "metadata": metadata or {},
                "replaces_prior": bool(replaces_prior),
            },
            user_id=user_id,
            bump_activity=True,
            idempotency_key=idempotency_key,
        )

    def search_memory(
        self,
        query: str,
        limit: int = 5,
        *,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Recall memories relevant to a natural-language query."""
        value = str(query or "").strip()
        if not value:
            raise ValueError("query is required")
        if not 1 <= int(limit) <= 50:
            raise ValueError("limit must be between 1 and 50")
        result = self._call(
            "search_memory",
            {"query": value, "limit": int(limit)},
            user_id=user_id,
            bump_activity=True,
        )
        public_user, storage_user = self._resolve_user(user_id)
        cached = self._pool.cached_summary(storage_user)
        if cached:
            result["wake_summary_pending"] = cached
            self._pool.clear_cached_summary(storage_user)
        result["user_id"] = public_user
        return result

    def sleep(
        self,
        mode: str = "deep",
        *,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run consolidation, schema extraction, forgetting, and curiosity."""
        if mode not in {"deep", "micro"}:
            raise ValueError("mode must be 'deep' or 'micro'")
        public_user, storage_user = self._resolve_user(user_id)
        self._pool.get_or_create(storage_user, bump_activity=False)
        result = self._public_result(
            self._pool.fire_sleep_now(storage_user, mode=mode),
            public_user,
        )
        result["user_id"] = public_user
        return result

    consolidate = sleep

    def wake_summary(
        self,
        since_hours: float = 24.0,
        *,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return what SCM learned during recent idle or sleep time."""
        return self._call(
            "wake_summary",
            {"since_hours": float(since_hours)},
            user_id=user_id,
            bump_activity=False,
        )

    def forget(
        self,
        memory_id: str,
        *,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Suppress one memory while retaining its audit lineage."""
        value = str(memory_id or "").strip()
        if not value:
            raise ValueError("memory_id is required")
        return self._call(
            "forget",
            {"memory_id": value},
            user_id=user_id,
            bump_activity=False,
        )

    def for_user(self, user_id: str) -> "SCMUser":
        """Bind a multi-user SCM runtime to one application user."""
        if self.user_id is not None:
            raise SCMIdentityError("SCM is already bound to a user")
        return SCMUser(self, self._normalize_optional_user(user_id) or "")

    def export_user(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """Export complete lifecycle and runtime state for backup or migration."""
        public_user, storage_user = self._resolve_user(user_id)
        with self._pool.user_operation(storage_user):
            engine = self._pool.get_or_create(storage_user, bump_activity=False)
            self._pool._refresh_distributed(storage_user, engine)
            return {
                "format": "scm-user-export-v1",
                "namespace": self.namespace,
                "user_id": public_user,
                "memory": engine.export_memory(),
                "runtime": self._pool._runtime_state(storage_user),
            }

    def import_user(
        self,
        payload: Dict[str, Any],
        *,
        user_id: Optional[str] = None,
        replace_existing: bool = True,
    ) -> Dict[str, int]:
        """Import a complete user export and commit it atomically."""
        if not isinstance(payload, dict) or not isinstance(payload.get("memory"), dict):
            raise ValueError("invalid SCM user export")
        _public_user, storage_user = self._resolve_user(user_id)
        with self._pool.user_operation(storage_user):
            engine = self._pool.get_or_create(storage_user, bump_activity=False)
            stats = engine.import_memory(
                payload["memory"],
                replace_existing=bool(replace_existing),
            )
            self._pool._hydrate_runtime_state(storage_user, payload.get("runtime"))
            self._pool.persist_user(storage_user, engine)
            return stats

    def delete_user(self, user_id: Optional[str] = None) -> bool:
        """Permanently remove a user's complete embedded SCM state."""
        _public_user, storage_user = self._resolve_user(user_id)
        return self._pool.delete_user(storage_user)

    def langchain(self, **kwargs: Any):
        """Return LangChain 1.x middleware backed by this embedded runtime."""
        from .langchain import SCMMiddleware

        return SCMMiddleware(memory=self, **kwargs)

    def close(self, timeout: float = 30.0) -> bool:
        if self._closed:
            return True
        self._closed = True
        return self._pool.stop(timeout=timeout)

    def __enter__(self) -> "SCM":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


class SCMUser:
    """A user-bound view over a shared embedded SCM runtime."""

    def __init__(self, memory: SCM, user_id: str) -> None:
        self._memory = memory
        self.user_id = user_id

    def add_memory(self, text: str, **kwargs: Any) -> Dict[str, Any]:
        return self._memory.add_memory(text, user_id=self.user_id, **kwargs)

    def search_memory(self, query: str, limit: int = 5) -> Dict[str, Any]:
        return self._memory.search_memory(query, limit=limit, user_id=self.user_id)

    def sleep(self, mode: str = "deep") -> Dict[str, Any]:
        return self._memory.sleep(mode, user_id=self.user_id)

    consolidate = sleep

    def wake_summary(self, since_hours: float = 24.0) -> Dict[str, Any]:
        return self._memory.wake_summary(since_hours, user_id=self.user_id)

    def forget(self, memory_id: str) -> Dict[str, Any]:
        return self._memory.forget(memory_id, user_id=self.user_id)

    def export_user(self) -> Dict[str, Any]:
        return self._memory.export_user(self.user_id)

    def import_user(self, payload: Dict[str, Any], replace_existing: bool = True) -> Dict[str, int]:
        return self._memory.import_user(
            payload,
            user_id=self.user_id,
            replace_existing=replace_existing,
        )

    def delete_user(self) -> bool:
        return self._memory.delete_user(self.user_id)
