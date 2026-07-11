from __future__ import annotations

import multiprocessing
import os
import uuid

import pytest

from scm import SCM
from src.integrations.postgres_state_store import PostgresStateStore


pytestmark = [pytest.mark.production, pytest.mark.recovery]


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
