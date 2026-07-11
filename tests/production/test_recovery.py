from __future__ import annotations

import json
import os

import pytest

from src.integrations.user_state_store import (
    SnapshotWriteError,
    UserStateStore,
)


pytestmark = [pytest.mark.production, pytest.mark.recovery]


class SnapshotEngine:
    def __init__(self, memory=None):
        self.memory = memory or {"concepts": [], "relations": []}

    def export_memory(self):
        return self.memory

    def import_memory(self, payload, replace_existing=True):
        self.memory = payload
        return {"concepts_imported": len(payload.get("concepts", []))}


def test_snapshot_round_trip_is_checksummed_and_versioned(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    source = SnapshotEngine({"concepts": [{"id": "c1", "description": "critical"}]})
    path = store.save("alice", source)
    envelope = json.loads(path.read_text(encoding="utf-8"))

    assert envelope["format_version"] == 2
    assert envelope["revision"] == 1
    assert len(envelope["checksum_sha256"]) == 64
    assert envelope["user_key"] == store.user_key("alice")

    target = SnapshotEngine()
    result = store.load("alice", target)
    assert result.loaded is True
    assert result.status == "loaded"
    assert target.memory == source.memory


def test_v1_snapshot_is_loaded_and_marked_for_migration(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    memory = {"concepts": [{"id": "legacy"}], "relations": []}
    path = store.snapshot_path("alice")
    envelope = {
        "format_version": 1,
        "user_key": store.user_key("alice"),
        "saved_at": "2026-07-11T00:00:00+00:00",
        "checksum_sha256": __import__("hashlib").sha256(
            store._memory_bytes(memory)
        ).hexdigest(),
        "memory": memory,
    }
    path.write_text(json.dumps(envelope), encoding="utf-8")

    target = SnapshotEngine()
    result = store.load("alice", target)

    assert result.loaded is True
    assert result.migrated_from == 1
    assert target.memory == memory


def test_encrypted_snapshot_requires_the_same_key_without_quarantine(tmp_path):
    root = tmp_path / "users"
    protected = UserStateStore(root=root, encryption_key="correct-key")
    path = protected.save("alice", SnapshotEngine({"concepts": [{"id": "secret"}]}))
    envelope = json.loads(path.read_text(encoding="utf-8"))
    assert envelope["encrypted"] is True
    assert "memory" not in envelope

    locked = UserStateStore(root=root)
    result = locked.load("alice", SnapshotEngine())
    assert result.loaded is False
    assert result.status == "locked"
    assert path.exists()

    target = SnapshotEngine()
    result = protected.load("alice", target)
    assert result.loaded is True
    assert target.memory["concepts"][0]["id"] == "secret"


def test_corrupt_snapshot_is_quarantined_instead_of_crashing_startup(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    path = store.snapshot_path("alice")
    path.write_text('{"format_version":1,"broken":', encoding="utf-8")

    result = store.load("alice", SnapshotEngine())
    assert result.loaded is False
    assert result.status == "corrupt"
    assert result.quarantine_path is not None
    assert result.quarantine_path.exists()
    assert not path.exists()


def test_failed_atomic_replace_preserves_last_known_good_snapshot(tmp_path, monkeypatch):
    store = UserStateStore(root=tmp_path / "users")
    path = store.save("alice", SnapshotEngine({"concepts": [{"id": "good"}]}))
    original = path.read_bytes()

    def fail_replace(_source, _target):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(SnapshotWriteError):
        store.save("alice", SnapshotEngine({"concepts": [{"id": "new"}]}))

    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.tmp"))


def test_corrupt_current_snapshot_recovers_prior_known_good_generation(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    store.save("alice", SnapshotEngine({"concepts": [{"id": "known-good"}]}))
    path = store.save("alice", SnapshotEngine({"concepts": [{"id": "newer"}]}))
    backup = store.backup_path("alice")
    assert backup.exists()
    path.write_text('{"format_version":2,"truncated":', encoding="utf-8")

    target = SnapshotEngine()
    result = store.load("alice", target)

    assert result.loaded is True
    assert result.status == "recovered"
    assert target.memory["concepts"][0]["id"] == "known-good"
    assert result.quarantine_path is not None
    assert result.quarantine_path.exists()
    assert path.exists()
    assert backup.exists()


def test_hostile_user_id_cannot_escape_snapshot_root(tmp_path):
    root = tmp_path / "users"
    store = UserStateStore(root=root)
    hostile = "../../outside/../absolute\\windows\x00name"
    path = store.save(hostile, SnapshotEngine({"concepts": []}))

    assert path.parent.resolve() == root.resolve()
    assert path.name == f"{store.user_key(hostile)}.json"
    assert hostile not in str(path)
