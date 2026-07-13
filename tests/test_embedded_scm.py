from __future__ import annotations

import inspect

import pytest

from scm import SCM, SCMContext, SCMIdentityError
from src.integrations.user_state_store import (
    SnapshotKeyError,
    SnapshotWriteError,
    UserStateStore,
)


class ToggleFailStore(UserStateStore):
    fail_writes = False

    def save(self, user_id, engine, runtime_state=None):
        if self.fail_writes:
            raise SnapshotWriteError("simulated durable write failure")
        return super().save(user_id, engine, runtime_state)


def test_primary_api_is_url_free_and_exposes_five_tools(tmp_path):
    assert "base_url" not in inspect.signature(SCM).parameters
    memory = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    try:
        for name in ("add_memory", "search_memory", "sleep", "wake_summary", "forget"):
            assert callable(getattr(memory, name))

        added = memory.add_memory("Alice prefers concise technical answers.")
        recalled = memory.search_memory("communication preference")
        slept = memory.sleep("micro")
        assert added["ok"] is True
        assert recalled["retrieved_count"] >= 1
        assert slept["user_id"] == "alice"
    finally:
        memory.close()


def test_multi_user_runtime_is_strictly_isolated(tmp_path):
    memory = SCM(namespace="isolation", data_dir=tmp_path, auto_sleep=False)
    try:
        alice = memory.for_user("alice")
        bob = memory.for_user("bob")
        alice.add_memory("Alice's private recovery phrase is amber 771.")
        bob.add_memory("Bob's private recovery phrase is cobalt 442.")

        alice_blob = str(alice.search_memory("private recovery phrase")).lower()
        bob_blob = str(bob.search_memory("private recovery phrase")).lower()
        assert "amber 771" in alice_blob
        assert "cobalt 442" not in alice_blob
        assert "cobalt 442" in bob_blob
        assert "amber 771" not in bob_blob
    finally:
        memory.close()


def test_unbound_runtime_requires_explicit_identity(tmp_path):
    memory = SCM(data_dir=tmp_path, auto_sleep=False)
    try:
        with pytest.raises(SCMIdentityError):
            memory.add_memory("must not fall into a default shared namespace")
        assert SCMContext(user_id="alice", thread_id="thread-1").user_id == "alice"
    finally:
        memory.close()


def test_idempotent_ingestion_survives_retries(tmp_path):
    memory = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    try:
        first = memory.add_memory(
            "Alice runs every Tuesday.",
            idempotency_key="message-1",
        )
        second = memory.add_memory(
            "Alice runs every Tuesday.",
            idempotency_key="message-1",
        )
        assert first["ok"] is True
        assert second == {
            "ok": True,
            "user_id": "alice",
            "duplicate": True,
            "idempotency_key": "message-1",
        }
    finally:
        memory.close()


def test_ingestion_persists_thread_and_message_provenance(tmp_path):
    memory = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    try:
        memory.add_memory(
            "Alice prefers concise technical answers.",
            metadata={
                "source": "langchain",
                "thread_id": "thread-7",
                "message_id": "message-42",
                "user_id": "mallory",
            },
        )
        exported = memory.export_user()["memory"]
        assert any(
            concept["context_tags"].get("scm_thread_id") == "thread-7"
            and concept["context_tags"].get("scm_message_id") == "message-42"
            for concept in exported["concepts"]
        )
        episode_metadata = exported["runtime"]["working_memory"][0]["context"][
            "ingest_metadata"
        ]
        assert episode_metadata["source"] == "langchain"
        assert "user_id" not in episode_metadata
    finally:
        memory.close()


def test_restart_restores_complete_lifecycle_state_and_wake_summary(tmp_path):
    memory = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    memory.add_memory("PostgreSQL is our main database.")
    memory.add_memory("PostgreSQL remains the main database for our product.")
    slept = memory.sleep("deep")
    before = memory.export_user()
    assert slept["schemas_formed"] >= 1
    assert before["memory"]["runtime"]["sleep_history"]
    assert before["memory"]["runtime"]["event_history"]
    memory.close()

    restored = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    try:
        after = restored.export_user()
        assert after["memory"]["runtime"]["sleep_history"]
        assert after["memory"]["runtime"]["event_history"]
        recalled = restored.search_memory("main database")
        assert recalled["retrieved_count"] >= 1
        assert recalled["wake_summary_pending"]["narrative"]
        assert restored.wake_summary()["schemas_formed"] >= 1
    finally:
        restored.close()


def test_export_import_and_hard_delete_are_complete(tmp_path):
    source = SCM(user_id="alice", namespace="source", data_dir=tmp_path, auto_sleep=False)
    source.add_memory("Alice's archive code is violet 998.")
    exported = source.export_user()
    source.close()

    target = SCM(user_id="alice", namespace="target", data_dir=tmp_path, auto_sleep=False)
    try:
        stats = target.import_user(exported)
        assert stats["concepts_imported"] > 0
        assert "violet 998" in str(target.search_memory("archive code")).lower()
        assert target.delete_user() is True
    finally:
        target.close()

    empty = SCM(user_id="alice", namespace="target", data_dir=tmp_path, auto_sleep=False)
    try:
        assert "violet 998" not in str(empty.search_memory("archive code")).lower()
    finally:
        empty.close()


def test_failed_durable_write_rolls_back_memory_and_idempotency(tmp_path):
    store = ToggleFailStore(root=tmp_path / "users")
    memory = SCM(user_id="alice", auto_sleep=False, state_store=store)
    try:
        store.fail_writes = True
        with pytest.raises(SnapshotWriteError):
            memory.add_memory(
                "This unacknowledged fact must disappear.",
                idempotency_key="retryable-message",
            )
        assert "unacknowledged fact" not in str(
            memory.export_user()
        ).lower()

        store.fail_writes = False
        retried = memory.add_memory(
            "This acknowledged fact must persist.",
            idempotency_key="retryable-message",
        )
        assert retried["ok"] is True
        assert retried.get("duplicate") is not True
    finally:
        memory.close()


def test_missing_encryption_key_fails_closed_without_overwriting_state(tmp_path):
    protected = SCM(
        user_id="alice",
        data_dir=tmp_path,
        encryption_key="high-entropy-test-key",
        auto_sleep=False,
    )
    protected.add_memory("Protected marker is sapphire 811.")
    protected.close()
    state_path = next((tmp_path / "users").glob("*.json"))
    original = state_path.read_bytes()

    locked = SCM(user_id="alice", data_dir=tmp_path, auto_sleep=False)
    try:
        with pytest.raises(SnapshotKeyError):
            locked.add_memory("Must not overwrite encrypted state.")
        with pytest.raises(Exception, match="unavailable: locked"):
            locked.add_memory("A retry must remain blocked.")
        assert state_path.read_bytes() == original
    finally:
        locked.close()
