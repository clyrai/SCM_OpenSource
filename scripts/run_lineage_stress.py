"""Run the release-only contradiction-lineage storm in fresh processes."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.long_term_memory import LongTermMemory  # noqa: E402
from src.core.models import Concept, ConceptType  # noqa: E402
from src.integrations.tools import _search_memory_handler  # noqa: E402


class _RetrievalEngine:
    def __init__(self, ltm: LongTermMemory) -> None:
        self.long_term_memory = ltm
        self.session_id = "lineage-stress"
        self._last_hybrid_query = None
        self._last_hybrid_candidates = []
        self._spreading_activation = None

    def _retrieve_hme(self, _query):
        return "", {}


def _worker(process_index: int, updates: int, results: Any) -> None:
    started = time.monotonic()
    try:
        ltm = LongTermMemory(persist=False)
        base_time = datetime(2026, 7, 14, tzinfo=timezone.utc)
        for update_index in range(updates):
            timestamp = base_time + timedelta(
                seconds=update_index,
                microseconds=process_index,
            )
            concept = Concept(
                id=f"p{process_index:02d}-v{update_index:03d}",
                type=ConceptType.FACT,
                description=(
                    "The current deployment marker is "
                    f"process-{process_index}-release-{update_index}."
                ),
                embedding=[1.0, 0.0, 0.0],
                created_at=timestamp,
                last_accessed=timestamp,
                valid_from=timestamp,
            )
            ltm.add_concept(concept, allow_versioning=True)

        response = _search_memory_handler(
            {
                "query": "current deployment marker",
                "user_id": "stress-user",
                "limit": 1,
            },
            _RetrievalEngine(ltm),
        )
        memory = (response.get("memories") or [{}])[0]
        retrieved_id = memory.get("id")
        lineage = ltm.get_lineage(f"p{process_index:02d}-v000")
        flagged = [
            item["id"]
            for item in lineage.get("versions", [])
            if item.get("is_current_version")
        ]
        current_id = lineage.get("current_id")
        passed = (
            response.get("ok") is True
            and lineage.get("version_count") == updates
            and len(flagged) == 1
            and flagged[0] == current_id
            and retrieved_id == current_id
            and (memory.get("lineage") or {}).get("current_id") == retrieved_id
        )
        results.put({
            "process_index": process_index,
            "passed": passed,
            "version_count": lineage.get("version_count"),
            "current_count": len(flagged),
            "retrieved_matches_current": retrieved_id == current_id,
            "duration_seconds": round(time.monotonic() - started, 3),
        })
    except Exception as exc:
        results.put({
            "process_index": process_index,
            "passed": False,
            "error_type": type(exc).__name__,
            "duration_seconds": round(time.monotonic() - started, 3),
        })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.updates < 2 or args.workers < 1:
        parser.error("iterations/workers must be positive and updates must be at least 2")

    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    records: list[dict[str, Any]] = []

    for batch_start in range(0, args.iterations, args.workers):
        processes = [
            context.Process(target=_worker, args=(index, args.updates, queue))
            for index in range(
                batch_start,
                min(batch_start + args.workers, args.iterations),
            )
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for process in processes:
            if process.exitcode != 0:
                records.append({
                    "process_index": None,
                    "passed": False,
                    "error_type": f"process_exit_{process.exitcode}",
                })
        expected = len(processes) - sum(
            1 for process in processes if process.exitcode != 0
        )
        for _ in range(expected):
            records.append(queue.get(timeout=5))

    records.sort(key=lambda item: (
        item.get("process_index") is None,
        item.get("process_index") if item.get("process_index") is not None else 0,
    ))
    passed_count = sum(1 for record in records if record.get("passed"))
    report = {
        "schema_version": 1,
        "gate": "contradiction-lineage-stress",
        "fresh_processes_required": args.iterations,
        "updates_per_process": args.updates,
        "passed_processes": passed_count,
        "failed_processes": args.iterations - passed_count,
        "ready": passed_count == args.iterations and len(records) == args.iterations,
        "duration_seconds": round(time.monotonic() - started, 3),
        "records": records,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
