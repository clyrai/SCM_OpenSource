"""
SCM MCP server — exposes the SCM memory layer to any Model Context Protocol
client (Claude Desktop, Cursor, ChatGPT-with-MCP, VS Code Continue, custom
agents).

Designed to behave like human memory:
  - The integrating agent only calls `add_memory` and `search_memory`.
  - SCM detects idle automatically (no message for IDLE_THRESHOLD seconds)
    and fires a sleep cycle in the background.
  - On the next user activity, the cached wake_summary is available via
    the `wake_summary` tool and via a notification on the next add_memory
    response.
  - `sleep` is exposed as a manual override, but the agent doesn't need
    to call it under normal use. `consolidate` remains an accepted alias.

Run as a stdio MCP server (default — works with Claude Desktop / Cursor):

    scm mcp           # via the CLI
    python -m src.integrations.mcp_server

Or as an HTTP MCP server (for clients that prefer HTTP transport):

    SCM_MCP_TRANSPORT=http python -m src.integrations.mcp_server

Environment:
    SCM_DATA_DIR             where to persist user memories (default ~/.scm)
    SCM_IDLE_THRESHOLD_SEC   idle threshold for auto-sleep (default 300)
    SCM_AUTO_SLEEP_DISABLE   set to '1' to disable autonomous sleep
    LLM_PROVIDER             ollama | deepseek | openai (default: heuristic)
    SCM_EMBEDDING_BACKEND    sentence_transformers | ollama | openai_compat
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, Optional

from .task_context import TaskContextState
from .user_state_store import (
    SnapshotError,
    SnapshotKeyError,
    SnapshotWriteError,
    UserStateStore,
)

logger = logging.getLogger("scm.mcp")


class IngestQueueFull(RuntimeError):
    """Raised when a user exceeds the bounded async-ingest queue."""


# ─── Per-user engine pool with auto-sleep ─────────────────────────────────


class UserEnginePool:
    """One ChatEngine per user_id, with automatic idle-driven consolidation.

    This is the central abstraction that makes SCM behave like human
    memory at the API surface: every tool call bumps the user's
    last-activity timestamp; a background sweeper checks every N seconds
    whether any user has been idle past threshold; idle users get a
    deep-sleep cycle automatically; the resulting wake-summary is
    cached for the next time the user returns.
    """

    def __init__(
        self,
        idle_threshold_sec: float = 300.0,
        sweep_interval_sec: float = 30.0,
        auto_sleep: bool = True,
        legacy_idle_mode: Optional[bool] = None,
        persistence: Optional[bool] = None,
        state_store: Optional[UserStateStore] = None,
        max_pending_per_user: Optional[int] = None,
        engine_factory: Optional[Callable[[str], Any]] = None,
        circadian_config: bool = True,
    ):
        self._engines: Dict[str, Any] = {}
        self._last_activity: Dict[str, float] = {}
        self._cached_summaries: Dict[str, Any] = {}
        self._idempotency_keys: Dict[str, list[str]] = {}
        self._task_context: Dict[str, TaskContextState] = {}
        self._pool_lock = threading.RLock()
        self._operation_locks: Dict[str, threading.RLock] = {}
        self._accepting = True
        self._engine_factory = engine_factory
        self._circadian_config = bool(circadian_config)
        self._load_status: Dict[str, str] = {}
        self._idle_threshold = idle_threshold_sec
        self._sweep_interval = sweep_interval_sec
        self._auto_sleep = auto_sleep
        if persistence is None:
            persistence = os.environ.get("SCM_API_PERSISTENCE", "1") != "0"
        if state_store is not None:
            self._state_store = state_store
        elif bool(persistence) and os.environ.get("SCM_DATABASE_URL"):
            from .postgres_state_store import PostgresStateStore

            self._state_store = PostgresStateStore(
                os.environ["SCM_DATABASE_URL"]
            )
        else:
            self._state_store = UserStateStore(enabled=bool(persistence))
        if max_pending_per_user is None:
            max_pending_per_user = int(
                os.environ.get("SCM_MAX_PENDING_PER_USER", "1000")
            )
        if max_pending_per_user < 1:
            raise ValueError("max_pending_per_user must be >= 1")
        self._max_pending_per_user = int(max_pending_per_user)
        # Backwards compat: when a deployment sets SCM_IDLE_THRESHOLD_SEC
        # without ever writing a per-user sleep config, keep the legacy
        # idle-timer behavior. Once the user POSTs a sleep-config, the
        # scheduler transitions automatically to the circadian model.
        if legacy_idle_mode is None:
            legacy_idle_mode = os.environ.get("SCM_LEGACY_IDLE_SLEEP", "1") == "1"
        self._legacy_idle_mode = bool(legacy_idle_mode)
        self._stop_flag = threading.Event()
        self._sweeper: Optional[threading.Thread] = None

        # Per-user async ingest queues (v0.7.2). Adding a memory enqueues
        # the text + metadata; a per-user worker thread drains the queue
        # and calls engine.chat() in the background. The user-facing
        # add_memory call returns in <100ms regardless of LLM speed.
        import queue as _queue
        self._ingest_queues: Dict[str, _queue.Queue] = {}
        self._ingest_workers: Dict[str, threading.Thread] = {}
        # pending counter per user — search_memory can wait for it to drain
        self._pending_lock = threading.Lock()
        self._pending_count: Dict[str, int] = {}
        # Notification: workers signal when they finish a task so
        # `wait_for_pending` can wake immediately instead of polling.
        self._pending_done = threading.Condition(self._pending_lock)

    def _operation_lock_for(self, user_id: str) -> threading.RLock:
        with self._pool_lock:
            return self._operation_locks.setdefault(user_id, threading.RLock())

    @contextmanager
    def user_operation(self, user_id: str) -> Iterator[None]:
        """Serialize mutations and reads for one engine without blocking others."""
        with self._operation_lock_for(user_id):
            with self._state_store.operation(user_id):
                yield

    def _runtime_state(self, user_id: str) -> Dict[str, Any]:
        with self._pool_lock:
            return {
                "last_activity": self._last_activity.get(user_id),
                "cached_wake_summary": self._cached_summaries.get(user_id),
                "idempotency_keys": list(
                    self._idempotency_keys.get(user_id, [])[-2048:]
                ),
            }

    def _hydrate_runtime_state(
        self,
        user_id: str,
        runtime_state: Optional[Dict[str, Any]],
    ) -> None:
        if not isinstance(runtime_state, dict):
            return
        with self._pool_lock:
            last_activity = runtime_state.get("last_activity")
            if isinstance(last_activity, (int, float)):
                self._last_activity[user_id] = float(last_activity)
            summary = runtime_state.get("cached_wake_summary")
            if isinstance(summary, dict):
                self._cached_summaries[user_id] = summary
            else:
                self._cached_summaries.pop(user_id, None)
            keys = runtime_state.get("idempotency_keys") or []
            self._idempotency_keys[user_id] = [
                str(key) for key in keys[-2048:] if key
            ]

    def get_or_create(self, user_id: str, bump_activity: bool = True) -> Any:
        """Return the per-user ChatEngine, building it lazily.

        bump_activity:
            True  — this is real user activity (add_memory, search_memory),
                    so reset the user's idle timer.
            False — this is a system / admin operation (sleep,
                    wake_summary, forget). Don't reset the timer; an
                    operator manually consolidating doesn't mean the user
                    came back.
        """
        user_id = str(user_id or "default")
        # Construct the process-local engine without holding the cross-process
        # state lock. Loading and all mutations still occur under that lock,
        # but independent workers do not serialize expensive cold starts.
        with self._operation_lock_for(user_id):
            with self._pool_lock:
                engine = self._engines.get(user_id)
                prior_status = self._load_status.get(user_id)
            if engine is None and prior_status in {"locked", "corrupt"}:
                raise SnapshotError(
                    f"user state is unavailable: {prior_status}"
                )
            if engine is None:
                engine = self._build_engine(user_id)
                with self._state_store.operation(user_id):
                    load_result = self._state_store.load(user_id, engine)
                with self._pool_lock:
                    self._load_status[user_id] = load_result.status
                if load_result.status == "locked":
                    raise SnapshotKeyError(
                        "user state is encrypted but SCM_ENCRYPTION_KEY is unavailable"
                    )
                if load_result.status == "corrupt":
                    raise SnapshotError(
                        "user state is corrupt and no known-good snapshot is available"
                    )
                self._hydrate_runtime_state(user_id, load_result.runtime_state)
                with self._pool_lock:
                    self._engines[user_id] = engine
                logger.info(
                    "[scm.mcp] created engine for user_key=%s snapshot=%s",
                    self._state_store.user_key(user_id)[:12],
                    load_result.status,
                )
                self._touch(user_id)
            elif bump_activity:
                self._touch(user_id)
            return engine

    def _refresh_distributed(self, user_id: str, engine: Any) -> None:
        if not (
            getattr(self._state_store, "distributed", False)
            or getattr(self._state_store, "refresh_on_operation", False)
        ):
            return
        load_result = self._state_store.load(user_id, engine)
        with self._pool_lock:
            self._load_status[user_id] = load_result.status
        if load_result.status == "locked":
            raise SnapshotKeyError(
                "user state is encrypted but SCM_ENCRYPTION_KEY is unavailable"
            )
        if load_result.status == "corrupt":
            raise SnapshotError(
                "user state is corrupt and no known-good snapshot is available"
            )
        self._hydrate_runtime_state(user_id, load_result.runtime_state)

    def _touch(self, user_id: str) -> None:
        with self._pool_lock:
            self._last_activity[user_id] = time.time()

    def persist_user(self, user_id: str, engine: Optional[Any] = None) -> bool:
        if not self._state_store.enabled:
            return False
        with self.user_operation(user_id):
            if engine is None:
                with self._pool_lock:
                    engine = self._engines.get(user_id)
            if engine is None:
                return False
            self._state_store.save(
                user_id,
                engine,
                runtime_state=self._runtime_state(user_id),
            )
            return True

    def health_snapshot(self) -> Dict[str, Any]:
        with self._pool_lock:
            active_users = len(self._engines)
            load_status = dict(self._load_status)
            accepting = self._accepting
        with self._pending_lock:
            pending = sum(self._pending_count.values())
        degraded = sum(
            1
            for status in load_status.values()
            if status in {"locked", "corrupt", "recovered", "repaired"}
        )
        return {
            "active_users": active_users,
            "pending_ingests": pending,
            "accepting": accepting,
            "persistence": self._state_store.enabled,
            "degraded_snapshots": degraded,
            "status": "degraded" if degraded else "healthy",
        }

    def call_handler(
        self,
        tool_name: str,
        args: Dict[str, Any],
        handler: Callable[[Dict[str, Any], Any], Dict[str, Any]],
        *,
        bump_activity: bool,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run one canonical tool against a race-free per-user engine."""
        user_id = str(args.get("user_id") or "default")
        engine = self.get_or_create(user_id, bump_activity=bump_activity)
        with self.user_operation(user_id):
            self._refresh_distributed(user_id, engine)
            if idempotency_key:
                with self._pool_lock:
                    seen = idempotency_key in self._idempotency_keys.get(user_id, [])
                if seen:
                    return {
                        "ok": True,
                        "user_id": user_id,
                        "duplicate": True,
                        "idempotency_key": idempotency_key,
                    }
            before_memory = engine.export_memory()
            before_runtime = self._runtime_state(user_id)
            try:
                result = handler(args, engine)
                if not result.get("ok"):
                    self._restore_operation(
                        user_id, engine, before_memory, before_runtime
                    )
                    return result
                if idempotency_key:
                    with self._pool_lock:
                        keys = self._idempotency_keys.setdefault(user_id, [])
                        keys.append(idempotency_key)
                        if len(keys) > 2048:
                            del keys[:-2048]
                # Retrieval updates access/rehearsal metadata, so every
                # acknowledged operation commits the lifecycle snapshot.
                self.persist_user(user_id, engine)
                return result
            except Exception:
                self._restore_operation(
                    user_id, engine, before_memory, before_runtime
                )
                raise

    def _restore_operation(
        self,
        user_id: str,
        engine: Any,
        memory: Dict[str, Any],
        runtime: Dict[str, Any],
    ) -> None:
        engine.import_memory(memory, replace_existing=True)
        self._hydrate_runtime_state(user_id, runtime)

    def _release_sleep_lease(self, user_id: str) -> None:
        try:
            self._state_store.release_sleep_lease(user_id)
        except Exception:
            logger.warning(
                "sleep lease release failed for user_key=%s",
                self._state_store.user_key(user_id)[:12],
            )

    # ── Async ingest queue ──────────────────────────────────────────────────

    def enqueue_ingest(
        self,
        user_id: str,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Enqueue a memory for background ingest. Returns a placeholder id.

        The text won't be in LTM until the worker drains the queue (~1-2s
        depending on LLM extractor latency). A subsequent search_memory
        call won't see it unless the caller passes wait_for_pending=true.
        """
        import queue as _queue
        import uuid

        user_id = str(user_id or "default")
        with self._pool_lock:
            if not self._accepting:
                raise RuntimeError("SCM engine pool is shutting down")
            # Lazy-init the per-user queue + worker on first ingest.
            if user_id not in self._ingest_queues:
                q = _queue.Queue(maxsize=self._max_pending_per_user)
                self._ingest_queues[user_id] = q
                worker_name = self._state_store.user_key(user_id)[:12]
                t = threading.Thread(
                    target=self._ingest_worker,
                    args=(user_id, q),
                    name=f"scm-ingest-{worker_name}",
                    daemon=True,
                )
                t.start()
                self._ingest_workers[user_id] = t
            q = self._ingest_queues[user_id]

        # Reserve a placeholder id; real concept id is assigned by SCM.
        placeholder = f"pending_{uuid.uuid4().hex[:12]}"
        with self._pending_lock:
            pending = self._pending_count.get(user_id, 0)
            if pending >= self._max_pending_per_user:
                raise IngestQueueFull(
                    f"pending ingest limit reached ({self._max_pending_per_user})"
                )
            self._pending_count[user_id] = self._pending_count.get(user_id, 0) + 1
        try:
            q.put_nowait({
                "text": text,
                "metadata": metadata or {},
                "placeholder": placeholder,
                "enqueued_at": time.time(),
            })
        except _queue.Full as exc:
            with self._pending_lock:
                self._pending_count[user_id] = max(
                    0, self._pending_count.get(user_id, 1) - 1
                )
                self._pending_done.notify_all()
            raise IngestQueueFull(
                f"pending ingest limit reached ({self._max_pending_per_user})"
            ) from exc
        # Bump activity — async ingest IS user activity.
        self._touch(user_id)
        return placeholder

    def _ingest_worker(self, user_id: str, q) -> None:
        """Per-user background worker that drains the ingest queue."""
        import queue as _queue
        while True:
            try:
                task = q.get(timeout=1.0)
            except _queue.Empty:
                if self._stop_flag.is_set():
                    break
                continue
            if task is None:  # shutdown sentinel
                q.task_done()
                break
            try:
                engine = self.get_or_create(user_id, bump_activity=False)
                with self.user_operation(user_id):
                    self._refresh_distributed(user_id, engine)
                    # The actual ingest — this is what was blocking the API path.
                    engine.chat(task["text"])
                    self.persist_user(user_id, engine)
            except Exception as e:
                logger.warning(
                    "[scm.mcp] async ingest failed for user_key=%s: %s",
                    self._state_store.user_key(user_id)[:12],
                    type(e).__name__,
                )
            finally:
                q.task_done()
                with self._pending_lock:
                    self._pending_count[user_id] = max(
                        0, self._pending_count.get(user_id, 0) - 1
                    )
                    self._pending_done.notify_all()

    def pending_count(self, user_id: str) -> int:
        with self._pending_lock:
            return self._pending_count.get(user_id, 0)

    def wait_for_pending(self, user_id: str, timeout: float = 5.0) -> bool:
        """Block until the user's ingest queue is drained, or timeout.

        Returns True if drained, False if timed out. Tests / callers that
        need a write-then-read consistency guarantee can call this between
        add_memory and search_memory.
        """
        deadline = time.time() + timeout
        with self._pending_lock:
            while self._pending_count.get(user_id, 0) > 0:
                remaining = deadline - time.time()
                if remaining <= 0:
                    return False
                self._pending_done.wait(timeout=remaining)
        return True

    def fire_sleep_now(self, user_id: str, mode: str = "deep") -> Dict[str, Any]:
        """Public method: fire a sleep cycle and cache the wake-summary.

        Used by the manual sleep path so a programmatic sleep produces a
        wake-summary the same way the autonomous sweeper would.
        """
        with self.user_operation(user_id):
            with self._pool_lock:
                engine = self._engines.get(user_id)
            if engine is None:
                return {"ok": False, "error": "no engine for user"}
            self._refresh_distributed(user_id, engine)
            before_memory = engine.export_memory()
            before_runtime = self._runtime_state(user_id)
            if not self._state_store.try_acquire_sleep_lease(
                user_id,
                ttl_seconds=max(30.0, self._idle_threshold),
            ):
                return {"ok": False, "error": "sleep lease is held by another worker"}
            try:
                stats = engine.force_sleep(mode) or {}
            except Exception as e:
                self._restore_operation(
                    user_id, engine, before_memory, before_runtime
                )
                self._release_sleep_lease(user_id)
                return {"ok": False, "error": str(e)}
            # Cache a wake-summary for this user. since=last_activity gives
            # the right window for a manual cycle.
            try:
                from datetime import timedelta
                with self._pool_lock:
                    last_act = self._last_activity.get(user_id, time.time())
                idle_for = max(60.0, time.time() - last_act + 60.0)
                since = datetime.now(timezone.utc) - timedelta(seconds=idle_for)
                summary = engine._wake_summary_builder.build(since=since)
                with self._pool_lock:
                    self._cached_summaries[user_id] = {
                        "narrative": getattr(summary, "narrative", "") or "",
                        "insights": [str(i) for i in (getattr(summary, "insights", []) or [])[:8]],
                        "fired_at": datetime.now(timezone.utc).isoformat(),
                        "trigger": "manual",
                        "mode": mode,
                    }
            except Exception as e:
                logger.warning(
                    "wake-summary build failed for user_key=%s: %s",
                    self._state_store.user_key(user_id)[:12],
                    type(e).__name__,
                )
            if self._circadian_config:
                try:
                    from ..core.sqlite_db import get_memory
                    get_memory().mark_user_slept(
                        user_id,
                        reason="manual",
                        create_if_missing=False,
                    )
                except Exception:
                    pass
            try:
                self.persist_user(user_id, engine)
            except SnapshotWriteError as exc:
                self._restore_operation(
                    user_id, engine, before_memory, before_runtime
                )
                self._release_sleep_lease(user_id)
                return {"ok": False, "error": str(exc)}
            self._release_sleep_lease(user_id)
            return {"ok": True, **stats}

    def _build_engine(self, user_id: str):
        """Build a ChatEngine using env-configured LLM + embedding backends."""
        if self._engine_factory is not None:
            return self._engine_factory(user_id)
        # IMPORTANT: sandbox_mode=True for multi-user safety.
        # The underlying sqlite_db module is a process-global singleton,
        # so persisting from multiple users in one process leaks
        # concepts across users (Tier 6 of the brutal harness caught
        # this). Sandbox mode keeps each engine's graph in-memory only,
        # giving clean per-user isolation. Per-user SQLite persistence
        # is a v0.2 architectural change.
        from src.runtime_factory import build_lifecycle_engine

        return build_lifecycle_engine(
            session_id=f"mcp_{user_id}",
            profile="research",
            sandbox_mode=True,
            enable_persistence=False,
            enable_auto_sleep=False,  # we drive sleep from the sweeper instead
        )

    def cached_summary(self, user_id: str) -> Optional[Any]:
        with self._pool_lock:
            return self._cached_summaries.get(user_id)

    def clear_cached_summary(self, user_id: str) -> None:
        with self._pool_lock:
            self._cached_summaries.pop(user_id, None)
        with self.user_operation(user_id):
            with self._pool_lock:
                engine = self._engines.get(user_id)
            if engine is not None:
                self.persist_user(user_id, engine)

    def delete_user(self, user_id: str) -> bool:
        """Hard-delete one user's in-memory and durable lifecycle state."""
        user_id = str(user_id or "default")
        with self.user_operation(user_id):
            with self._pool_lock:
                self._engines.pop(user_id, None)
                self._last_activity.pop(user_id, None)
                self._cached_summaries.pop(user_id, None)
                self._task_context.pop(user_id, None)
                self._load_status.pop(user_id, None)
                self._idempotency_keys.pop(user_id, None)
            return self._state_store.delete(user_id)

    # ─── Ephemeral task-context state ───────────────────────────────────

    def _task_context_for(self, user_id: str) -> TaskContextState:
        with self._pool_lock:
            state = self._task_context.get(user_id)
            if state is None:
                state = TaskContextState()
                self._task_context[user_id] = state
            return state

    def ingest_task_message(
        self,
        user_id: str,
        text: str,
        previous_assistant: str = "",
    ) -> list[dict]:
        return self._task_context_for(user_id).ingest_user_message(
            text=text,
            previous_assistant=previous_assistant,
        )

    def ingest_task_assistant(self, user_id: str, text: str) -> None:
        self._task_context_for(user_id).ingest_assistant_message(text)

    def task_context_snapshot(self, user_id: str) -> list[dict]:
        return self._task_context_for(user_id).snapshot()

    def clear_task_context(self, user_id: str) -> None:
        self._task_context_for(user_id).clear()

    # ─── Background sweeper ───────────────────────────────────────────────

    def start(self) -> None:
        if self._sweeper is not None:
            return
        if not self._auto_sleep:
            logger.info("[scm.mcp] auto-sleep disabled; sweeper not started")
            return
        self._sweeper = threading.Thread(
            target=self._sweep_loop, name="scm-mcp-sweeper", daemon=True
        )
        self._sweeper.start()
        logger.info(f"[scm.mcp] idle sweeper started (threshold={self._idle_threshold}s)")

    def stop(self, timeout: float = 30.0) -> bool:
        """Stop workers after draining accepted writes and flushing snapshots."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._pool_lock:
            self._accepting = False
            users = list(self._ingest_queues)

        drained = True
        for user_id in users:
            remaining = max(0.0, deadline - time.monotonic())
            if not self.wait_for_pending(user_id, timeout=remaining):
                drained = False

        self._stop_flag.set()
        with self._pool_lock:
            queues = list(self._ingest_queues.values())
            workers = list(self._ingest_workers.values())
            engines = list(self._engines.items())
        # Signal each idle worker to exit. Accepted work is already drained.
        for q in queues:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        if self._sweeper is not None:
            self._sweeper.join(timeout=max(0.0, deadline - time.monotonic()))
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - time.monotonic()))
            if worker.is_alive():
                drained = False

        for user_id, engine in engines:
            # Every acknowledged local operation is already committed while
            # holding the per-user file lock. A final local save would use a
            # process-local engine that may be stale relative to another
            # process and could overwrite its newer snapshot. PostgreSQL
            # workers refresh under the advisory lock before their final save.
            if not getattr(self._state_store, "distributed", False):
                continue
            try:
                with self.user_operation(user_id):
                    self._refresh_distributed(user_id, engine)
                    self.persist_user(user_id, engine)
            except Exception:
                drained = False
        return drained

    def _sweep_loop(self) -> None:
        tick = 0
        while not self._stop_flag.wait(self._sweep_interval):
            tick += 1
            try:
                fired = self._sweep_once()
                # Every 10 ticks, log what state we're in so production
                # operators (and the brutal harness) can verify the
                # sweeper is alive.
                if tick % 10 == 0 or fired:
                    logger.info(
                        f"[scm.mcp] sweep tick={tick} users={len(self._last_activity)} "
                        f"cached={len(self._cached_summaries)} fired_this_tick={fired}"
                    )
            except Exception:
                logger.exception("sweep iteration failed")

    def _sweep_once(self) -> int:
        """v0.7.7+ circadian model: fire sleep when each user's *local time*
        enters their configured nightly window. Falls back to the legacy
        idle-timer model for backwards compat with deployments that set
        `SCM_IDLE_THRESHOLD_SEC` and never wrote a per-user config.

        Returns count of users whose sleep cycle was fired this tick.
        """
        if not self._circadian_config:
            return self._sweep_idle_only()

        from ..core.sqlite_db import get_memory
        from ..lifecycle.circadian import should_fire

        sqlite = get_memory()
        fired = 0
        now = time.time()

        with self._pool_lock:
            user_ids = list(self._last_activity.keys())
        for user_id in user_ids:
            # Already-cached + unconsumed wake summary? Don't re-fire.
            with self._pool_lock:
                if user_id in self._cached_summaries:
                    continue
                last_activity = self._last_activity.get(user_id, now)
            cfg = sqlite.get_user_sleep_config(user_id)
            mode = self._mode_from_cfg(cfg)
            idle_for = max(0.0, now - last_activity)

            if mode == "off":
                continue

            if mode == "idle_only":
                threshold = self._idle_threshold_for_cfg(cfg)
                if idle_for < threshold:
                    continue
                self._fire_sleep_for(user_id, idle_for)
                sqlite.mark_user_slept(
                    user_id,
                    reason="idle",
                    create_if_missing=False,
                )
                fired += 1
                continue

            if mode == "night_only":
                if should_fire(cfg):
                    self._fire_sleep_for(user_id, idle_for=0.0, scheduled=True)
                    sqlite.mark_user_slept(user_id, reason="scheduled")
                    fired += 1
                continue

            if cfg.get("is_default") and self._legacy_idle_mode:
                # Legacy fallback: deployments using SCM_IDLE_THRESHOLD_SEC
                # without ever calling /v1/users/{id}/sleep-config keep
                # their old behavior. Once they POST a config, they
                # transition to the circadian model automatically.
                threshold = self._idle_threshold_for_cfg(cfg)
                if idle_for < threshold:
                    continue
                self._fire_sleep_for(user_id, idle_for)
                fired += 1
                continue

            if should_fire(cfg):
                self._fire_sleep_for(user_id, idle_for=0.0, scheduled=True)
                # Persist last_sleep_at so should_fire() returns False until
                # the next night (its once-per-night guard).
                sqlite.mark_user_slept(user_id, reason="scheduled")
                fired += 1
        return fired

    def _sweep_idle_only(self) -> int:
        fired = 0
        now = time.time()
        with self._pool_lock:
            user_ids = list(self._last_activity)
        for user_id in user_ids:
            with self._pool_lock:
                if user_id in self._cached_summaries:
                    continue
                idle_for = max(
                    0.0,
                    now - self._last_activity.get(user_id, now),
                )
            if idle_for < self._idle_threshold:
                continue
            self._fire_sleep_for(user_id, idle_for)
            fired += 1
        return fired

    def _idle_threshold_for_cfg(self, cfg: Dict[str, Any]) -> float:
        raw = cfg.get("idle_timeout_sec")
        if raw is None:
            return self._idle_threshold
        try:
            v = float(raw)
            if v > 0:
                return v
        except Exception:
            pass
        return self._idle_threshold

    @staticmethod
    def _mode_from_cfg(cfg: Dict[str, Any]) -> str:
        mode = str(cfg.get("auto_sleep_mode") or "auto").strip().lower()
        if mode in {"auto", "night_only", "idle_only", "off"}:
            return mode
        return "auto"

    def _fire_sleep_for(
        self, user_id: str, idle_for: float, scheduled: bool = False,
    ) -> None:
        with self.user_operation(user_id):
            with self._pool_lock:
                engine = self._engines.get(user_id)
            if engine is None:
                return
            self._refresh_distributed(user_id, engine)
            if self._cached_summaries.get(user_id):
                return
            before_memory = engine.export_memory()
            before_runtime = self._runtime_state(user_id)
            if not self._state_store.try_acquire_sleep_lease(
                user_id,
                ttl_seconds=max(30.0, self._sweep_interval * 3),
            ):
                return
            reason = "scheduled (sleep window)" if scheduled else f"idle for {idle_for:.0f}s"
            logger.info(
                "[scm.mcp] firing autonomous deep-sleep for user_key=%s (%s)",
                self._state_store.user_key(user_id)[:12],
                reason,
            )
            try:
                engine.force_sleep("deep")
            except Exception as e:
                self._restore_operation(
                    user_id, engine, before_memory, before_runtime
                )
                self._release_sleep_lease(user_id)
                logger.warning(
                    "deep-sleep failed for user_key=%s: %s",
                    self._state_store.user_key(user_id)[:12],
                    type(e).__name__,
                )
                return

            # Build and cache the wake summary as of now.
            try:
                from datetime import timedelta
                # Scheduled cycles look back 24h (the night just ended);
                # legacy idle cycles look back idle_for + 60s.
                lookback_sec = 86400 if scheduled else (idle_for + 60)
                since = datetime.now(timezone.utc) - timedelta(seconds=lookback_sec)
                summary = engine._wake_summary_builder.build(since=since)
                with self._pool_lock:
                    self._cached_summaries[user_id] = {
                        "narrative": getattr(summary, "narrative", "") or "",
                        "insights": [str(i) for i in (getattr(summary, "insights", []) or [])[:8]],
                        "fired_at": datetime.now(timezone.utc).isoformat(),
                        "idle_seconds": idle_for,
                        "scheduled": scheduled,
                    }
                logger.info(
                    "[scm.mcp] wake-summary cached for user_key=%s",
                    self._state_store.user_key(user_id)[:12],
                )
            except Exception as e:
                logger.warning(
                    "wake-summary build failed for user_key=%s: %s",
                    self._state_store.user_key(user_id)[:12],
                    type(e).__name__,
                )
            try:
                self.persist_user(user_id, engine)
            except Exception:
                self._restore_operation(
                    user_id, engine, before_memory, before_runtime
                )
                logger.exception(
                    "snapshot persistence failed for user_key=%s",
                    self._state_store.user_key(user_id)[:12],
                )
            finally:
                self._release_sleep_lease(user_id)


# ─── MCP server ───────────────────────────────────────────────────────────


def build_mcp_server(pool: UserEnginePool):
    """Construct the MCP Server instance with the five SCM tools registered."""
    from mcp.server import Server
    from mcp.types import Tool, TextContent

    from .tools import TOOLS, get_tool

    server = Server("scm-memory")

    @server.list_tools()
    async def handle_list_tools() -> list:
        return [
            Tool(
                name=t.name,
                description=t.description,
                inputSchema=t.input_schema,
            )
            for t in TOOLS
        ]

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: Dict[str, Any]) -> list:
        tool = get_tool(name)
        if tool is None:
            return [TextContent(type="text", text=json.dumps({
                "ok": False,
                "error": f"unknown tool: {name}",
            }))]

        user_id = arguments.get("user_id") or "default"
        if name in ("sleep", "consolidate"):
            mode = arguments.get("mode") or "deep"
            result = await asyncio.get_event_loop().run_in_executor(
                None, lambda: pool.fire_sleep_now(user_id, mode=mode)
            )
            result["user_id"] = user_id
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        # Run the (potentially blocking) handler in a thread so we don't
        # stall the MCP event loop.
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pool.call_handler(
                name,
                arguments,
                tool.handler,
                bump_activity=name in ("add_memory", "search_memory"),
            ),
        )

        # Auto-surface a cached wake-summary on the next activity after idle.
        if name in ("add_memory", "search_memory"):
            cached = pool.cached_summary(user_id)
            if cached:
                result["wake_summary_pending"] = cached
                pool.clear_cached_summary(user_id)

        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    return server


# ─── Entry points ─────────────────────────────────────────────────────────


def _read_idle_threshold() -> float:
    raw = os.environ.get("SCM_IDLE_THRESHOLD_SEC", "300")
    try:
        return float(raw)
    except ValueError:
        return 300.0


def _read_sweep_interval() -> float:
    raw = os.environ.get("SCM_MCP_SWEEP_INTERVAL_SEC", "30")
    try:
        return float(raw)
    except ValueError:
        return 30.0


async def run_stdio() -> None:
    """Run the MCP server over stdio (default; works with Claude Desktop)."""
    from mcp.server.stdio import stdio_server

    auto_sleep = os.environ.get("SCM_AUTO_SLEEP_DISABLE", "0") != "1"
    pool = UserEnginePool(
        idle_threshold_sec=_read_idle_threshold(),
        sweep_interval_sec=_read_sweep_interval(),
        auto_sleep=auto_sleep,
    )
    pool.start()
    server = build_mcp_server(pool)
    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )
    finally:
        pool.stop()


async def run_http(host: str = "127.0.0.1", port: int = 7831) -> None:
    """Run the MCP server over HTTP (for clients that don't speak stdio)."""
    try:
        from mcp.server.streamable_http import streamable_http_server
    except Exception as e:
        raise RuntimeError(
            "HTTP MCP transport not available in this mcp version: "
            f"{e!s}. Use stdio transport instead."
        )

    auto_sleep = os.environ.get("SCM_AUTO_SLEEP_DISABLE", "0") != "1"
    pool = UserEnginePool(
        idle_threshold_sec=_read_idle_threshold(),
        sweep_interval_sec=_read_sweep_interval(),
        auto_sleep=auto_sleep,
    )
    pool.start()
    server = build_mcp_server(pool)
    try:
        async with streamable_http_server(server, host=host, port=port):
            print(f"SCM MCP server listening on http://{host}:{port}", file=sys.stderr)
            await asyncio.Event().wait()
    finally:
        pool.stop()


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("SCM_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    transport = os.environ.get("SCM_MCP_TRANSPORT", "stdio").lower()
    if transport == "http":
        host = os.environ.get("SCM_MCP_HOST", "127.0.0.1")
        port = int(os.environ.get("SCM_MCP_PORT", "7831"))
        asyncio.run(run_http(host=host, port=port))
    else:
        asyncio.run(run_stdio())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
