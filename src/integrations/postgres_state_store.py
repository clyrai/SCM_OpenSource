"""Distributed lifecycle state store for embedded multi-process runtimes."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from .user_state_store import (
    DEFAULT_MAX_SNAPSHOT_BYTES,
    SnapshotKeyError,
    SnapshotLoadResult,
    SnapshotWriteError,
    UserStateStore,
)


logger = logging.getLogger(__name__)


class PostgresStateStore(UserStateStore):
    """Store complete user snapshots behind PostgreSQL advisory locks."""

    distributed = True

    def __init__(
        self,
        database_url: str,
        *,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        encryption_key: Optional[str] = None,
    ) -> None:
        if not str(database_url or "").strip():
            raise ValueError("database_url is required")
        super().__init__(
            root=Path("."),
            enabled=False,
            max_snapshot_bytes=max_snapshot_bytes,
            encryption_key=encryption_key,
        )
        self.enabled = True
        self.database_url = database_url
        self._schema_lock = threading.Lock()
        self._schema_ready = False
        self._local = threading.local()
        self._ensure_schema()

    @staticmethod
    def _driver():
        try:
            import psycopg2
            from psycopg2.extras import Json
        except ImportError as exc:
            raise ImportError(
                "PostgreSQL storage requires: pip install 'scm-memory[postgres]'"
            ) from exc
        return psycopg2, Json

    def _connect(self):
        psycopg2, _ = self._driver()
        return psycopg2.connect(self.database_url, connect_timeout=10)

    def _ensure_schema(self) -> None:
        with self._schema_lock:
            if self._schema_ready:
                return
            conn = self._connect()
            try:
                with conn.cursor() as cursor:
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS scm_user_states (
                            user_key TEXT PRIMARY KEY,
                            revision BIGINT NOT NULL,
                            envelope JSONB NOT NULL,
                            sleep_lease_until TIMESTAMPTZ,
                            updated_at TIMESTAMPTZ NOT NULL
                        )
                    """)
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS scm_user_state_quarantine (
                            id BIGSERIAL PRIMARY KEY,
                            user_key TEXT NOT NULL,
                            envelope JSONB NOT NULL,
                            reason TEXT NOT NULL,
                            quarantined_at TIMESTAMPTZ NOT NULL
                        )
                    """)
                    cursor.execute("""
                        CREATE TABLE IF NOT EXISTS scm_user_state_history (
                            user_key TEXT NOT NULL,
                            revision BIGINT NOT NULL,
                            envelope JSONB NOT NULL,
                            archived_at TIMESTAMPTZ NOT NULL,
                            PRIMARY KEY (user_key, revision)
                        )
                    """)
                conn.commit()
                self._schema_ready = True
            finally:
                conn.close()

    @staticmethod
    def _advisory_key(user_key: str) -> int:
        return int.from_bytes(
            hashlib.sha256(user_key.encode("ascii")).digest()[:8],
            byteorder="big",
            signed=True,
        )

    @contextmanager
    def operation(self, user_id: str) -> Iterator[None]:
        """Use one re-entrant session advisory lock per user operation."""
        depth = int(getattr(self._local, "depth", 0) or 0)
        if depth:
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth -= 1
            return

        conn = self._connect()
        key = self._advisory_key(self.user_key(user_id))
        try:
            conn.autocommit = True
            with conn.cursor() as cursor:
                cursor.execute("SELECT pg_advisory_lock(%s)", (key,))
            self._local.depth = 1
            self._local.lock_conn = conn
            yield
        finally:
            self._local.depth = 0
            self._local.lock_conn = None
            try:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT pg_advisory_unlock(%s)", (key,))
            finally:
                conn.close()

    def save(
        self,
        user_id: str,
        engine: Any,
        runtime_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        memory = engine.export_memory()
        if not isinstance(memory, dict):
            raise SnapshotWriteError("engine export must be a JSON object")
        state = {"memory": memory, "runtime": runtime_state or {}}
        if len(self._json_bytes(state)) > self.max_snapshot_bytes:
            raise SnapshotWriteError(
                f"snapshot exceeds {self.max_snapshot_bytes} byte safety limit"
            )

        _, Json = self._driver()
        user_key = self.user_key(user_id)
        with self.operation(user_id):
            conn = self._connect()
            try:
                with conn.cursor() as cursor:
                    cursor.execute(
                        "SELECT revision, envelope FROM scm_user_states "
                        "WHERE user_key = %s FOR UPDATE",
                        (user_key,),
                    )
                    row = cursor.fetchone()
                    revision = (int(row[0]) if row else 0) + 1
                    if row:
                        cursor.execute("""
                            INSERT INTO scm_user_state_history
                                (user_key, revision, envelope, archived_at)
                            VALUES (%s, %s, %s, %s)
                            ON CONFLICT (user_key, revision) DO NOTHING
                        """, (
                            user_key,
                            int(row[0]),
                            Json(row[1]),
                            datetime.now(timezone.utc),
                        ))
                    envelope = self._build_envelope(user_id, state, revision)
                    cursor.execute("""
                        INSERT INTO scm_user_states
                            (user_key, revision, envelope, updated_at)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (user_key) DO UPDATE SET
                            revision = EXCLUDED.revision,
                            envelope = EXCLUDED.envelope,
                            updated_at = EXCLUDED.updated_at
                    """, (
                        user_key,
                        revision,
                        Json(envelope),
                        datetime.now(timezone.utc),
                    ))
                    cursor.execute("""
                        DELETE FROM scm_user_state_history
                        WHERE user_key = %s AND revision NOT IN (
                            SELECT revision FROM scm_user_state_history
                            WHERE user_key = %s
                            ORDER BY revision DESC
                            LIMIT 3
                        )
                    """, (user_key, user_key))
                conn.commit()
            except Exception as exc:
                conn.rollback()
                raise SnapshotWriteError(
                    f"failed to commit PostgreSQL snapshot: {type(exc).__name__}"
                ) from exc
            finally:
                conn.close()

    def load(self, user_id: str, engine: Any) -> SnapshotLoadResult:
        _, Json = self._driver()
        user_key = self.user_key(user_id)
        with self.operation(user_id):
            conn = self._connect()
            try:
                with conn.cursor() as cursor:
                    cursor.execute(
                        "SELECT envelope FROM scm_user_states WHERE user_key = %s",
                        (user_key,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        return SnapshotLoadResult(loaded=False, status="missing")
                    envelope = row[0]
                    if isinstance(envelope, str):
                        envelope = json.loads(envelope)
                    try:
                        memory, runtime_state, revision, migrated_from = (
                            self._decode_envelope(user_id, envelope)
                        )
                    except SnapshotKeyError:
                        return SnapshotLoadResult(loaded=False, status="locked")
                    except Exception as exc:
                        cursor.execute("""
                            INSERT INTO scm_user_state_quarantine
                                (user_key, envelope, reason, quarantined_at)
                            VALUES (%s, %s, %s, %s)
                        """, (
                            user_key,
                            Json(envelope),
                            type(exc).__name__,
                            datetime.now(timezone.utc),
                        ))
                        cursor.execute("""
                            SELECT revision, envelope
                            FROM scm_user_state_history
                            WHERE user_key = %s
                            ORDER BY revision DESC
                            LIMIT 1
                        """, (user_key,))
                        fallback = cursor.fetchone()
                        if fallback is not None:
                            prior = fallback[1]
                            if isinstance(prior, str):
                                prior = json.loads(prior)
                            try:
                                memory, runtime_state, revision, migrated_from = (
                                    self._decode_envelope(user_id, prior)
                                )
                                stats = engine.import_memory(
                                    memory, replace_existing=True
                                ) or {}
                                cursor.execute("""
                                    UPDATE scm_user_states
                                    SET revision = %s, envelope = %s, updated_at = %s
                                    WHERE user_key = %s
                                """, (
                                    int(fallback[0]),
                                    Json(prior),
                                    datetime.now(timezone.utc),
                                    user_key,
                                ))
                                conn.commit()
                                repaired = int(
                                    stats.get("lineages_repaired", 0) or 0
                                )
                                if repaired:
                                    self.save(
                                        user_id,
                                        engine,
                                        runtime_state=runtime_state,
                                    )
                                    revision += 1
                                    logger.warning(
                                        "repaired %d recovered lineage root(s) "
                                        "for user_key=%s",
                                        repaired,
                                        user_key[:12],
                                    )
                                return SnapshotLoadResult(
                                    loaded=True,
                                    status="recovered",
                                    stats={
                                        str(key): int(value)
                                        for key, value in stats.items()
                                    },
                                    runtime_state=runtime_state,
                                    revision=revision,
                                    migrated_from=migrated_from,
                                )
                            except SnapshotWriteError:
                                raise
                            except Exception:
                                pass
                        cursor.execute(
                            "DELETE FROM scm_user_states WHERE user_key = %s",
                            (user_key,),
                        )
                        conn.commit()
                        return SnapshotLoadResult(loaded=False, status="corrupt")

                stats = engine.import_memory(memory, replace_existing=True)
                repaired = int((stats or {}).get("lineages_repaired", 0) or 0)
                if repaired:
                    self.save(
                        user_id,
                        engine,
                        runtime_state=runtime_state,
                    )
                    revision += 1
                    logger.warning(
                        "repaired %d lineage root(s) for user_key=%s",
                        repaired,
                        user_key[:12],
                    )
                return SnapshotLoadResult(
                    loaded=True,
                    status="repaired" if repaired else "loaded",
                    stats={
                        str(key): int(value)
                        for key, value in (stats or {}).items()
                    },
                    runtime_state=runtime_state,
                    revision=revision,
                    migrated_from=migrated_from,
                )
            finally:
                conn.close()

    def delete(self, user_id: str) -> bool:
        user_key = self.user_key(user_id)
        with self.operation(user_id):
            conn = self._connect()
            try:
                with conn.cursor() as cursor:
                    cursor.execute(
                        "DELETE FROM scm_user_states WHERE user_key = %s",
                        (user_key,),
                    )
                    deleted = cursor.rowcount > 0
                    cursor.execute(
                        "DELETE FROM scm_user_state_history WHERE user_key = %s",
                        (user_key,),
                    )
                    cursor.execute(
                        "DELETE FROM scm_user_state_quarantine WHERE user_key = %s",
                        (user_key,),
                    )
                conn.commit()
                return deleted
            finally:
                conn.close()

    def try_acquire_sleep_lease(self, user_id: str, ttl_seconds: float) -> bool:
        user_key = self.user_key(user_id)
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute("""
                    UPDATE scm_user_states
                    SET sleep_lease_until = NOW() + (%s * INTERVAL '1 second')
                    WHERE user_key = %s
                      AND (sleep_lease_until IS NULL OR sleep_lease_until <= NOW())
                    RETURNING user_key
                """, (max(1.0, float(ttl_seconds)), user_key))
                acquired = cursor.fetchone() is not None
            conn.commit()
            return acquired
        finally:
            conn.close()

    def release_sleep_lease(self, user_id: str) -> None:
        user_key = self.user_key(user_id)
        conn = self._connect()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "UPDATE scm_user_states SET sleep_lease_until = NULL "
                    "WHERE user_key = %s",
                    (user_key,),
                )
            conn.commit()
        finally:
            conn.close()
