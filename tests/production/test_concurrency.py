from __future__ import annotations

import threading
import time
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.integrations.mcp_server import IngestQueueFull, UserEnginePool
from src.integrations.user_state_store import UserStateStore
from scm import SCM


pytestmark = [pytest.mark.production, pytest.mark.load]
PROCESS_TIMEOUT_SECONDS = 60


class CountingEngine:
    def __init__(self, delay: float = 0.0, gate: threading.Event | None = None):
        self.delay = delay
        self.gate = gate
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def chat(self, text: str):
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.calls.append(text)
        return "", {"concepts_added": 1}

    def export_memory(self):
        with self._lock:
            return {"calls": list(self.calls)}

    def import_memory(self, payload, replace_existing=True):
        with self._lock:
            self.calls = list(payload.get("calls", []))
        return {"concepts_imported": len(self.calls)}


def _embedded_process_write(data_dir: str, index: int) -> None:
    memory = SCM(user_id="shared-process-user", data_dir=data_dir, auto_sleep=False)
    try:
        memory.add_memory(f"Process fact {index} uses marker-{index}.")
    finally:
        memory.close()


def _embedded_stale_process_write(data_dir: str, ready, proceed) -> None:
    memory = SCM(user_id="shared-refresh-user", data_dir=data_dir, auto_sleep=False)
    try:
        memory.search_memory("warm up the process-local engine")
        ready.set()
        if not proceed.wait(timeout=PROCESS_TIMEOUT_SECONDS):
            raise RuntimeError("timed out waiting for the competing write")
        memory.add_memory("Worker fact uses marker-worker.")
    finally:
        memory.close()


def _pool(tmp_path, **kwargs) -> UserEnginePool:
    store = UserStateStore(root=tmp_path / "users", enabled=False)
    return UserEnginePool(auto_sleep=False, state_store=store, **kwargs)


def test_engine_is_constructed_exactly_once_under_creation_race(tmp_path, monkeypatch):
    pool = _pool(tmp_path)
    builds = 0
    build_lock = threading.Lock()

    def build(_user_id):
        nonlocal builds
        time.sleep(0.01)
        with build_lock:
            builds += 1
        return CountingEngine()

    monkeypatch.setattr(pool, "_build_engine", build)
    with ThreadPoolExecutor(max_workers=32) as executor:
        engines = list(executor.map(lambda _: pool.get_or_create("same-user"), range(64)))

    assert builds == 1
    assert len({id(engine) for engine in engines}) == 1
    assert pool.stop(timeout=5.0) is True


def test_same_user_operations_are_serialized(tmp_path, monkeypatch):
    pool = _pool(tmp_path)
    monkeypatch.setattr(pool, "_build_engine", lambda _uid: CountingEngine())
    active = 0
    peak = 0
    guard = threading.Lock()

    def handler(_args, _engine):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.005)
        with guard:
            active -= 1
        return {"ok": True}

    def call(_index):
        return pool.call_handler(
            "search_memory", {"user_id": "one"}, handler, bump_activity=True
        )

    with ThreadPoolExecutor(max_workers=16) as executor:
        list(executor.map(call, range(64)))
    assert peak == 1
    pool.stop(timeout=5.0)


def test_different_users_execute_in_parallel(tmp_path, monkeypatch):
    pool = _pool(tmp_path)
    monkeypatch.setattr(pool, "_build_engine", lambda _uid: CountingEngine())
    rendezvous = threading.Barrier(2)

    def handler(_args, _engine):
        rendezvous.wait(timeout=2.0)
        return {"ok": True}

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                pool.call_handler,
                "search_memory",
                {"user_id": user_id},
                handler,
                bump_activity=True,
            )
            for user_id in ("alice", "bob")
        ]
        assert all(future.result(timeout=3.0)["ok"] for future in futures)
    pool.stop(timeout=5.0)


def test_shutdown_drains_every_accepted_async_write(tmp_path, monkeypatch):
    pool = _pool(tmp_path, max_pending_per_user=200)
    engine = CountingEngine(delay=0.001)
    monkeypatch.setattr(pool, "_build_engine", lambda _uid: engine)

    accepted = 100
    for index in range(accepted):
        pool.enqueue_ingest("drain-user", f"memory-{index}")

    assert pool.stop(timeout=10.0) is True
    assert pool.pending_count("drain-user") == 0
    assert engine.calls == [f"memory-{index}" for index in range(accepted)]


def test_async_queue_is_bounded_and_applies_backpressure(tmp_path, monkeypatch):
    gate = threading.Event()
    pool = _pool(tmp_path, max_pending_per_user=2)
    monkeypatch.setattr(pool, "_build_engine", lambda _uid: CountingEngine(gate=gate))

    pool.enqueue_ingest("bounded", "first")
    pool.enqueue_ingest("bounded", "second")
    with pytest.raises(IngestQueueFull):
        pool.enqueue_ingest("bounded", "third")

    gate.set()
    assert pool.stop(timeout=5.0) is True


def test_pool_rejects_writes_after_shutdown(tmp_path):
    pool = _pool(tmp_path)
    assert pool.stop(timeout=1.0) is True
    with pytest.raises(RuntimeError, match="shutting down"):
        pool.enqueue_ingest("late", "must not be accepted")


def test_local_embedded_same_user_writes_survive_multiple_processes(tmp_path):
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_embedded_process_write, args=(str(tmp_path), index))
        for index in range(4)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=PROCESS_TIMEOUT_SECONDS)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    memory = SCM(user_id="shared-process-user", data_dir=tmp_path, auto_sleep=False)
    try:
        descriptions = "\n".join(
            concept["description"]
            for concept in memory.export_user()["memory"]["concepts"]
        )
        for index in range(4):
            assert f"marker-{index}" in descriptions
    finally:
        memory.close()


def test_local_embedded_refreshes_state_written_by_another_process(tmp_path):
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    proceed = context.Event()
    process = context.Process(
        target=_embedded_stale_process_write,
        args=(str(tmp_path), ready, proceed),
    )
    process.start()
    try:
        assert ready.wait(timeout=PROCESS_TIMEOUT_SECONDS)
        with SCM(
            user_id="shared-refresh-user",
            data_dir=tmp_path,
            auto_sleep=False,
        ) as memory:
            memory.add_memory("Parent fact uses marker-parent.")
        proceed.set()
        process.join(timeout=PROCESS_TIMEOUT_SECONDS)
        assert process.exitcode == 0
    finally:
        proceed.set()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

    with SCM(
        user_id="shared-refresh-user",
        data_dir=tmp_path,
        auto_sleep=False,
    ) as memory:
        descriptions = "\n".join(
            concept["description"]
            for concept in memory.export_user()["memory"]["concepts"]
        )
    assert "marker-parent" in descriptions
    assert "marker-worker" in descriptions
