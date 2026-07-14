from __future__ import annotations

import multiprocessing
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from scm import SCM
from src.core.long_term_memory import LongTermMemory
from src.core.models import Concept, ConceptType, MemoryState
from src.integrations.postgres_state_store import PostgresStateStore
from src.integrations.user_state_store import SnapshotWriteError


pytestmark = [pytest.mark.production, pytest.mark.recovery]


class _RawEngine:
    def __init__(self, payload):
        self.payload = payload

    def export_memory(self):
        return self.payload


class _LineageEngine:
    def __init__(self):
        self.long_term_memory = LongTermMemory(persist=False)

    def export_memory(self):
        return self.long_term_memory.export_memory()

    def import_memory(self, payload, replace_existing=True):
        return self.long_term_memory.import_memory(
            payload,
            replace_existing=replace_existing,
            persist_import=False,
        )


def _branched_payload():
    base = datetime(2026, 7, 14, tzinfo=timezone.utc)

    def concept(cid, offset, parent=None, current=True, state=MemoryState.ACTIVE):
        timestamp = base + timedelta(seconds=offset)
        return Concept(
            id=cid,
            type=ConceptType.FACT,
            description=f"PostgreSQL lineage marker {offset}",
            embedding=[1.0, 0.0],
            created_at=timestamp,
            last_accessed=timestamp,
            valid_from=timestamp,
            version_parent=parent,
            version_root="root",
            is_current_version=current,
            state=state,
        ).model_dump(mode="json")

    return {
        "concepts": [
            concept("root", 0, current=False, state=MemoryState.ARCHIVED),
            concept("leaf-a", 1, parent="root"),
            concept("leaf-b", 2, parent="root"),
        ],
        "relations": [],
    }


def _postgres_url() -> str:
    value = os.environ.get("SCM_TEST_POSTGRES_URL", "").strip()
    if not value:
        pytest.skip("SCM_TEST_POSTGRES_URL is not configured")
    return value


def _process_add(database_url: str, namespace: str, text: str) -> None:
    store = PostgresStateStore(database_url)
    memory = SCM(
        user_id="shared-user",
        namespace=namespace,
        auto_sleep=False,
        state_store=store,
    )
    try:
        result = memory.add_memory(text)
        if not result.get("ok"):
            raise RuntimeError(str(result))
    finally:
        memory.close()


def test_postgres_restart_restores_complete_lifecycle_state():
    database_url = _postgres_url()
    namespace = f"pg-restart-{uuid.uuid4().hex}"
    memory = SCM(
        user_id="alice",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    memory.add_memory("PostgreSQL is our main database.")
    memory.add_memory("PostgreSQL remains our main database.")
    assert memory.sleep("deep")["schemas_formed"] >= 1
    memory.close()

    restored = SCM(
        user_id="alice",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    try:
        exported = restored.export_user()
        assert exported["memory"]["runtime"]["event_history"]
        assert exported["memory"]["runtime"]["sleep_history"]
        assert restored.search_memory("main database")["retrieved_count"] >= 1
    finally:
        restored.delete_user()
        restored.close()


def test_postgres_serializes_same_user_writes_across_processes():
    database_url = _postgres_url()
    namespace = f"pg-concurrency-{uuid.uuid4().hex}"
    ctx = multiprocessing.get_context("spawn")
    processes = [
        ctx.Process(
            target=_process_add,
            args=(database_url, namespace, text),
        )
        for text in (
            "Shared user's first marker is amber 110.",
            "Shared user's second marker is cobalt 220.",
        )
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    memory = SCM(
        user_id="shared-user",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    try:
        rendered = str(memory.search_memory("marker")).lower()
        assert "amber 110" in rendered
        assert "cobalt 220" in rendered
    finally:
        memory.delete_user()
        memory.close()


def test_postgres_sleep_lease_is_exclusive():
    database_url = _postgres_url()
    namespace = f"pg-lease-{uuid.uuid4().hex}"
    memory = SCM(
        user_id="alice",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    memory.add_memory("Lease test memory.")
    assert memory.sleep("micro")["ok"] is True
    assert memory.sleep("micro")["ok"] is True
    _public, storage_user = memory._resolve_user()
    first = PostgresStateStore(database_url)
    second = PostgresStateStore(database_url)
    try:
        assert first.try_acquire_sleep_lease(storage_user, 30.0) is True
        assert second.try_acquire_sleep_lease(storage_user, 30.0) is False
        first.release_sleep_lease(storage_user)
        assert second.try_acquire_sleep_lease(storage_user, 30.0) is True
        second.release_sleep_lease(storage_user)
    finally:
        memory.delete_user()
        memory.close()


def test_postgres_corrupt_current_recovers_history_and_keeps_quarantine():
    database_url = _postgres_url()
    namespace = f"pg-recovery-{uuid.uuid4().hex}"
    memory = SCM(
        user_id="alice",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    memory.add_memory("Known-good recovery marker is indigo 730.")
    memory.add_memory("A newer lifecycle mutation exists.")
    _public, storage_user = memory._resolve_user()
    user_key = PostgresStateStore.user_key(storage_user)
    memory.close()

    import psycopg2
    from psycopg2.extras import Json

    conn = psycopg2.connect(database_url)
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "UPDATE scm_user_states SET envelope = %s WHERE user_key = %s",
                (Json({"format_version": 2, "broken": True}), user_key),
            )
        conn.commit()
    finally:
        conn.close()

    restored = SCM(
        user_id="alice",
        namespace=namespace,
        auto_sleep=False,
        state_store=PostgresStateStore(database_url),
    )
    try:
        assert "indigo 730" in str(
            restored.search_memory("recovery marker")
        ).lower()
        conn = psycopg2.connect(database_url)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) FROM scm_user_state_quarantine WHERE user_key = %s",
                    (user_key,),
                )
                assert cursor.fetchone()[0] >= 1
        finally:
            conn.close()
    finally:
        restored.delete_user()
        restored.close()


def test_postgres_branched_snapshot_is_audited_and_repaired_once():
    database_url = _postgres_url()
    user_id = f"pg-lineage-repair-{uuid.uuid4().hex}"
    store = PostgresStateStore(database_url)
    store.save(user_id, _RawEngine(_branched_payload()))

    try:
        engine = _LineageEngine()
        first = store.load(user_id, engine)
        lineage = engine.long_term_memory.get_lineage("root")
        assert first.status == "repaired"
        assert first.revision == 2
        assert first.stats["lineages_repaired"] == 1
        assert lineage["current_id"] == "leaf-b"
        assert sum(item["is_current_version"] for item in lineage["versions"]) == 1

        import psycopg2

        conn = psycopg2.connect(database_url)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT revision FROM scm_user_state_history "
                    "WHERE user_key = %s ORDER BY revision",
                    (store.user_key(user_id),),
                )
                assert [row[0] for row in cursor.fetchall()] == [1]
        finally:
            conn.close()

        restarted = _LineageEngine()
        second = store.load(user_id, restarted)
        assert second.status == "loaded"
        assert second.revision == 2
        assert second.stats["lineages_repaired"] == 0
    finally:
        store.delete(user_id)


def test_postgres_repair_write_failure_rolls_back(monkeypatch):
    database_url = _postgres_url()
    user_id = f"pg-lineage-rollback-{uuid.uuid4().hex}"
    store = PostgresStateStore(database_url)
    store.save(user_id, _RawEngine(_branched_payload()))

    def fail_save(*_args, **_kwargs):
        raise SnapshotWriteError("simulated PostgreSQL repair failure")

    monkeypatch.setattr(store, "save", fail_save)
    try:
        with pytest.raises(SnapshotWriteError, match="repair failure"):
            store.load(user_id, _LineageEngine())

        import psycopg2

        conn = psycopg2.connect(database_url)
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT revision FROM scm_user_states WHERE user_key = %s",
                    (store.user_key(user_id),),
                )
                assert cursor.fetchone()[0] == 1
                cursor.execute(
                    "SELECT COUNT(*) FROM scm_user_state_history WHERE user_key = %s",
                    (store.user_key(user_id),),
                )
                assert cursor.fetchone()[0] == 0
        finally:
            conn.close()
    finally:
        store.delete(user_id)
