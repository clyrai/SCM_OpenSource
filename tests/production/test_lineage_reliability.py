from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json

import pytest
from hypothesis import given, settings, strategies as st

from src.core.long_term_memory import LongTermMemory
from src.core.models import Concept, ConceptType, MemoryState
from src.integrations.tools import _search_memory_handler
from src.integrations.user_state_store import SnapshotWriteError, UserStateStore


pytestmark = [pytest.mark.production, pytest.mark.recovery]
BASE_TIME = datetime(2026, 7, 14, tzinfo=timezone.utc)


def _concept(
    concept_id: str,
    index: int,
    *,
    parent: str | None = None,
    root: str | None = None,
    current: bool = True,
    state: MemoryState = MemoryState.ACTIVE,
) -> Concept:
    timestamp = BASE_TIME + timedelta(seconds=index)
    return Concept(
        id=concept_id,
        type=ConceptType.FACT,
        description=f"The current deployment marker is release-{index}.",
        embedding=[1.0, 0.0, 0.0],
        created_at=timestamp,
        last_accessed=timestamp,
        valid_from=timestamp,
        version_parent=parent,
        version_root=root,
        is_current_version=current,
        state=state,
        context_tags={"source": "test"},
    )


def _branched_payload(*, suppressed_latest: bool = False) -> dict:
    root = _concept(
        "root",
        0,
        root="root",
        current=False,
        state=MemoryState.ARCHIVED,
    )
    first_leaf = _concept("leaf-a", 1, parent="root", root="root")
    second_leaf = _concept(
        "leaf-b",
        2,
        parent="root",
        root="root",
        current=not suppressed_latest,
        state=MemoryState.SUPPRESSED if suppressed_latest else MemoryState.ACTIVE,
    )
    return {
        "schema_version": "scm-memory-export-v1",
        "concepts": [
            concept.model_dump(mode="json")
            for concept in (root, first_leaf, second_leaf)
        ],
        "relations": [],
    }


def _assert_one_current(ltm: LongTermMemory, concept_id: str) -> dict:
    lineage = ltm.get_lineage(concept_id)
    current = [item for item in lineage["versions"] if item["is_current_version"]]
    assert len(current) == 1, lineage
    assert current[0]["id"] == lineage["current_id"]
    return lineage


class _LineageEngine:
    def __init__(self) -> None:
        self.long_term_memory = LongTermMemory(persist=False)

    def export_memory(self) -> dict:
        return self.long_term_memory.export_memory()

    def import_memory(self, payload, replace_existing=True):
        return self.long_term_memory.import_memory(
            payload,
            replace_existing=replace_existing,
            persist_import=False,
        )


class _RawSnapshotEngine:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def export_memory(self) -> dict:
        return self.payload


class _StaleCandidateEngine:
    def __init__(self, ltm: LongTermMemory, candidate: Concept) -> None:
        self.long_term_memory = ltm
        self.session_id = "retrieval-test"
        self._last_hybrid_query = "deployment marker"
        self._last_hybrid_candidates = [candidate]
        self._spreading_activation = None

    def _retrieve_hme(self, _query):
        return "", {}


def test_equal_similarity_updates_form_one_linear_chain():
    ltm = LongTermMemory(persist=False)
    for index in range(120):
        ltm.add_concept(_concept(f"concept-{index:03d}", index), allow_versioning=True)

    lineage = _assert_one_current(ltm, "concept-000")
    assert lineage["version_count"] == 120
    assert lineage["current_id"] == "concept-119"
    assert sum(item["version_parent"] is None for item in lineage["versions"]) == 1
    assert len({item["version_parent"] for item in lineage["versions"][1:]}) == 119


def test_historical_candidate_is_resolved_to_canonical_leaf(monkeypatch):
    ltm = LongTermMemory(persist=False)
    root = ltm.add_concept(_concept("root", 0), allow_versioning=True)
    current = ltm.add_concept(_concept("current", 1), allow_versioning=True)
    monkeypatch.setattr(ltm, "_find_version_candidate", lambda **_kwargs: root)

    successor = ltm.add_concept(_concept("successor", 2), allow_versioning=True)

    assert successor.version_parent == current.id
    lineage = _assert_one_current(ltm, root.id)
    assert lineage["current_id"] == successor.id
    assert lineage["version_count"] == 3


def test_retrieval_resolves_stale_candidate_to_canonical_current():
    ltm = LongTermMemory(persist=False)
    root = ltm.add_concept(_concept("root", 0), allow_versioning=True)
    current = ltm.add_concept(_concept("current", 1), allow_versioning=True)
    engine = _StaleCandidateEngine(ltm, root)

    result = _search_memory_handler(
        {"query": "deployment marker", "user_id": "alice", "limit": 1},
        engine,
    )

    assert result["retrieved_count"] == 1
    memory = result["memories"][0]
    assert memory["id"] == current.id
    assert memory["lineage"]["current_id"] == memory["id"]


@settings(max_examples=12, deadline=None)
@given(st.permutations(("root", "leaf-a", "leaf-b")))
def test_randomized_import_order_has_one_deterministic_current(order):
    source = _branched_payload()
    by_id = {concept["id"]: concept for concept in source["concepts"]}
    payload = json.loads(json.dumps(source))
    payload["concepts"] = [by_id[concept_id] for concept_id in order]
    ltm = LongTermMemory(persist=False)
    stats = ltm.import_memory(payload, persist_import=False)
    lineage = _assert_one_current(ltm, "root")
    assert stats["lineages_repaired"] == 1
    assert lineage["current_id"] == "leaf-b"


def test_suppressed_canonical_memory_stays_suppressed_during_repair():
    ltm = LongTermMemory(persist=False)
    stats = ltm.import_memory(_branched_payload(suppressed_latest=True), persist_import=False)

    lineage = _assert_one_current(ltm, "root")
    canonical = ltm.get_concept(lineage["current_id"])
    assert stats["lineages_repaired"] == 1
    assert canonical is not None
    assert canonical.state == MemoryState.SUPPRESSED
    assert canonical.id not in {concept.id for concept in ltm.get_all_concepts()}


def test_archived_canonical_memory_is_not_resurrected_during_repair():
    payload = _branched_payload()
    payload["concepts"][2]["state"] = MemoryState.ARCHIVED.value
    ltm = LongTermMemory(persist=False)
    stats = ltm.import_memory(payload, persist_import=False)

    lineage = _assert_one_current(ltm, "root")
    canonical = ltm.get_concept(lineage["current_id"])
    assert stats["lineages_repaired"] == 1
    assert canonical is not None
    assert canonical.state == MemoryState.ARCHIVED
    assert canonical.id not in {concept.id for concept in ltm.get_all_concepts()}


def test_same_user_concurrent_updates_cannot_branch_lineage():
    ltm = LongTermMemory(persist=False)
    ltm.add_concept(_concept("root", 0), allow_versioning=True)

    with ThreadPoolExecutor(max_workers=12) as executor:
        list(
            executor.map(
                lambda index: ltm.add_concept(
                    _concept(f"concurrent-{index:03d}", index + 1),
                    allow_versioning=True,
                ),
                range(48),
            )
        )

    lineage = _assert_one_current(ltm, "root")
    assert lineage["version_count"] == 49
    parent_counts: dict[str, int] = {}
    for item in lineage["versions"]:
        parent = item["version_parent"]
        if parent:
            parent_counts[parent] = parent_counts.get(parent, 0) + 1
    assert all(count == 1 for count in parent_counts.values())


def test_local_snapshot_is_backed_up_repaired_once_and_restart_safe(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    path = store.save("alice", _RawSnapshotEngine(_branched_payload()))
    assert path is not None
    original = path.read_bytes()

    first_engine = _LineageEngine()
    first = store.load("alice", first_engine)
    assert first.status == "repaired"
    assert first.revision == 2
    assert first.stats["lineages_repaired"] == 1
    assert store.backup_path("alice").read_bytes() == original
    _assert_one_current(first_engine.long_term_memory, "root")

    second_engine = _LineageEngine()
    second = store.load("alice", second_engine)
    assert second.status == "loaded"
    assert second.revision == 2
    assert second.stats["lineages_repaired"] == 0
    _assert_one_current(second_engine.long_term_memory, "root")


def test_failed_repair_write_preserves_inconsistent_snapshot(tmp_path, monkeypatch):
    store = UserStateStore(root=tmp_path / "users")
    path = store.save("alice", _RawSnapshotEngine(_branched_payload()))
    assert path is not None
    original = path.read_bytes()

    def fail_save(*_args, **_kwargs):
        raise SnapshotWriteError("simulated repair write failure")

    monkeypatch.setattr(store, "save", fail_save)
    with pytest.raises(SnapshotWriteError, match="repair write failure"):
        store.load("alice", _LineageEngine())

    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.corrupt.*"))


def test_branched_backup_recovery_is_repaired_before_restart(tmp_path):
    store = UserStateStore(root=tmp_path / "users")
    store.save("alice", _RawSnapshotEngine(_branched_payload()))
    path = store.save(
        "alice",
        _RawSnapshotEngine({"concepts": [], "relations": []}),
    )
    assert path is not None
    branched_backup = store.backup_path("alice").read_bytes()
    path.write_text('{"format_version":2,"truncated":', encoding="utf-8")

    engine = _LineageEngine()
    recovered = store.load("alice", engine)
    assert recovered.status == "recovered"
    assert recovered.revision == 2
    assert recovered.stats["lineages_repaired"] == 1
    assert store.backup_path("alice").read_bytes() == branched_backup
    _assert_one_current(engine.long_term_memory, "root")

    restarted = _LineageEngine()
    second = store.load("alice", restarted)
    assert second.status == "loaded"
    assert second.stats["lineages_repaired"] == 0
    _assert_one_current(restarted.long_term_memory, "root")
