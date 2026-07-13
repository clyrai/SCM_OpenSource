from __future__ import annotations

import statistics
import time
from collections import Counter

import pytest

from src.core.models import Concept, ConceptType, ImportanceVector, MemoryState
from src.core.time_utils import utc_now
from src.sleep.forgetting_dynamics import ForgettingDynamics
from src.integrations.mcp_server import UserEnginePool
from src.integrations.user_state_store import UserStateStore
from scm import SCM

from .test_concurrency import CountingEngine


pytestmark = [pytest.mark.production, pytest.mark.load]


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile))
    return ordered[index]


def test_async_ingest_acceptance_p99_stays_interactive(tmp_path, monkeypatch):
    pool = UserEnginePool(
        auto_sleep=False,
        state_store=UserStateStore(root=tmp_path / "disabled", enabled=False),
        max_pending_per_user=500,
    )
    monkeypatch.setattr(pool, "_build_engine", lambda _uid: CountingEngine(delay=0.002))

    latencies_ms = []
    for index in range(200):
        started = time.perf_counter()
        pool.enqueue_ingest("latency-user", f"memory-{index}")
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

    assert pool.stop(timeout=15.0) is True
    p99 = _percentile(latencies_ms, 0.99)
    assert p99 < 50.0, {"p50_ms": statistics.median(latencies_ms), "p99_ms": p99}


def test_health_probe_p95_budget(product_client):
    latencies_ms = []
    for _ in range(200):
        started = time.perf_counter()
        response = product_client.get("/v1/health")
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        assert response.status_code == 200
    assert _percentile(latencies_ms, 0.95) < 250.0


def test_warm_embedded_add_and_search_p95_stays_below_300_ms(tmp_path):
    memory = SCM(user_id="performance", data_dir=tmp_path, auto_sleep=False)
    try:
        memory.add_memory("Warm lifecycle memory.")
        memory.search_memory("warm")
        add_ms = []
        search_ms = []
        for index in range(20):
            started = time.perf_counter()
            memory.add_memory(f"Preference {index}: concise answer style {index}.")
            add_ms.append((time.perf_counter() - started) * 1000.0)
            started = time.perf_counter()
            memory.search_memory(f"answer style {index}")
            search_ms.append((time.perf_counter() - started) * 1000.0)
    finally:
        memory.close()

    assert _percentile(add_ms, 0.95) < 300.0
    assert _percentile(search_ms, 0.95) < 300.0


def test_optimized_forgetting_diagnostics_match_canonical_formula():
    dynamics = ForgettingDynamics()
    concepts = [
        Concept(
            type=ConceptType.FACT,
            description=f"diagnostic-{index}",
            importance=ImportanceVector(
                novelty=0.2 + index * 0.1,
                task_relevance=0.3 + index * 0.1,
                repetition=0.1 * index,
            ),
            state=state,
            version_parent="prior" if index == 2 else None,
            is_current_version=index != 2,
        )
        for index, state in enumerate(
            [MemoryState.ACTIVE, MemoryState.SUPPRESSED, MemoryState.ARCHIVED]
        )
    ]
    now = utc_now()
    canonical = [
        dynamics.compute_retention_score(
            concept,
            conflict_counts=Counter(),
            now=now,
        )
        for concept in concepts
    ]
    threshold = dynamics.compute_forgetting_threshold(concepts)
    expected_decays = [
        dynamics.compute_decay_lambda(concept, retention, interference)
        for concept, (retention, interference) in zip(concepts, canonical)
    ]

    stats = dynamics.get_forgetting_stats(concepts)
    assert stats["forgettable"] == sum(
        1 for retention, _ in canonical if retention < threshold
    )
    assert stats["avg_retention"] == round(
        sum(retention for retention, _ in canonical) / len(canonical), 4
    )
    assert stats["avg_decay"] == round(sum(expected_decays) / len(expected_decays), 4)
