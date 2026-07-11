"""Crash-safe per-user snapshots for the public REST and MCP runtimes."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


SNAPSHOT_FORMAT_VERSION = 1
DEFAULT_MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


class SnapshotError(RuntimeError):
    """Base class for snapshot persistence failures."""


class SnapshotWriteError(SnapshotError):
    """Raised when an atomic snapshot cannot be committed."""


@dataclass(frozen=True)
class SnapshotLoadResult:
    loaded: bool
    status: str
    stats: Optional[Dict[str, int]] = None
    quarantine_path: Optional[Path] = None


def _json_default(value: Any) -> str:
    try:
        return value.isoformat()
    except Exception:
        return str(value)


class UserStateStore:
    """Persist isolated engine exports without exposing user IDs as paths.

    The legacy SQLite layer is process-global, so the multi-user product
    runtime keeps engines in sandbox mode. This store adds durability around
    those isolated engines using checksummed, atomic JSON snapshots.
    """

    def __init__(
        self,
        root: Optional[Path] = None,
        enabled: bool = True,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    ) -> None:
        data_dir = Path(
            os.environ.get("SCM_DATA_DIR", str(Path.home() / ".scm"))
        ).expanduser()
        self.root = Path(root) if root is not None else data_dir / "users"
        self.enabled = bool(enabled)
        self.max_snapshot_bytes = int(max_snapshot_bytes)
        self._locks_guard = threading.Lock()
        self._locks: Dict[str, threading.RLock] = {}
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def user_key(user_id: str) -> str:
        normalized = str(user_id or "default").encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    def snapshot_path(self, user_id: str) -> Path:
        return self.root / f"{self.user_key(user_id)}.json"

    def _lock_for(self, user_id: str) -> threading.RLock:
        key = self.user_key(user_id)
        with self._locks_guard:
            return self._locks.setdefault(key, threading.RLock())

    @staticmethod
    def _memory_bytes(memory: Dict[str, Any]) -> bytes:
        return json.dumps(
            memory,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_json_default,
        ).encode("utf-8")

    def save(self, user_id: str, engine: Any) -> Optional[Path]:
        if not self.enabled:
            return None

        memory = engine.export_memory()
        if not isinstance(memory, dict):
            raise SnapshotWriteError("engine export must be a JSON object")

        memory_bytes = self._memory_bytes(memory)
        envelope = {
            "format_version": SNAPSHOT_FORMAT_VERSION,
            "user_key": self.user_key(user_id),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "checksum_sha256": hashlib.sha256(memory_bytes).hexdigest(),
            "memory": memory,
        }
        payload = json.dumps(
            envelope,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_json_default,
        ).encode("utf-8")
        if len(payload) > self.max_snapshot_bytes:
            raise SnapshotWriteError(
                f"snapshot exceeds {self.max_snapshot_bytes} byte safety limit"
            )

        path = self.snapshot_path(user_id)
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        with self._lock_for(user_id):
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                with temp_path.open("xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp_path, path)
                self._fsync_directory()
            except Exception as exc:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                raise SnapshotWriteError(
                    f"failed to commit snapshot: {type(exc).__name__}"
                ) from exc
        return path

    def load(self, user_id: str, engine: Any) -> SnapshotLoadResult:
        if not self.enabled:
            return SnapshotLoadResult(loaded=False, status="disabled")

        path = self.snapshot_path(user_id)
        with self._lock_for(user_id):
            if not path.exists():
                return SnapshotLoadResult(loaded=False, status="missing")
            try:
                size = path.stat().st_size
                if size <= 0 or size > self.max_snapshot_bytes:
                    raise SnapshotError("snapshot size is invalid")
                envelope = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(envelope, dict):
                    raise SnapshotError("snapshot envelope is invalid")
                if envelope.get("format_version") != SNAPSHOT_FORMAT_VERSION:
                    raise SnapshotError("snapshot format is unsupported")
                if envelope.get("user_key") != self.user_key(user_id):
                    raise SnapshotError("snapshot identity does not match")
                memory = envelope.get("memory")
                if not isinstance(memory, dict):
                    raise SnapshotError("snapshot memory is invalid")
                expected = envelope.get("checksum_sha256")
                actual = hashlib.sha256(self._memory_bytes(memory)).hexdigest()
                if not expected or not hmac.compare_digest(str(expected), actual):
                    raise SnapshotError("snapshot checksum does not match")
                stats = engine.import_memory(memory, replace_existing=True)
                if not isinstance(stats, dict):
                    stats = {}
                return SnapshotLoadResult(
                    loaded=True,
                    status="loaded",
                    stats={str(k): int(v) for k, v in stats.items()},
                )
            except Exception:
                quarantine = self._quarantine(path)
                return SnapshotLoadResult(
                    loaded=False,
                    status="corrupt",
                    quarantine_path=quarantine,
                )

    def _quarantine(self, path: Path) -> Optional[Path]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = path.with_name(f"{path.name}.corrupt.{stamp}")
        try:
            os.replace(path, target)
            self._fsync_directory()
            return target
        except Exception:
            return None

    def _fsync_directory(self) -> None:
        try:
            descriptor = os.open(self.root, os.O_RDONLY)
        except Exception:
            return
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
