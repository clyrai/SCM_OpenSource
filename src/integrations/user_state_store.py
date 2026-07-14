"""Crash-safe, isolated lifecycle snapshots for embedded and server runtimes."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import hmac
import json
import logging
import os
import shutil
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from filelock import FileLock


logger = logging.getLogger(__name__)


SNAPSHOT_FORMAT_VERSION = 2
DEFAULT_MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024


class SnapshotError(RuntimeError):
    """Base class for snapshot persistence failures."""


class SnapshotWriteError(SnapshotError):
    """Raised when an atomic snapshot cannot be committed."""


class SnapshotKeyError(SnapshotError):
    """Raised when encrypted state cannot be opened with current configuration."""


@dataclass(frozen=True)
class SnapshotLoadResult:
    loaded: bool
    status: str
    stats: Optional[Dict[str, int]] = None
    quarantine_path: Optional[Path] = None
    runtime_state: Optional[Dict[str, Any]] = None
    revision: int = 0
    migrated_from: Optional[int] = None


def _json_default(value: Any) -> str:
    try:
        return value.isoformat()
    except Exception:
        return str(value)


class UserStateStore:
    """Persist one complete lifecycle state per opaque user key.

    Local files are protected by process and OS locks, committed atomically,
    checksummed, and optionally encrypted. The store remains deliberately
    independent from the legacy process-global SQLite layer.
    """

    distributed = False
    refresh_on_operation = True

    def __init__(
        self,
        root: Optional[Path] = None,
        enabled: bool = True,
        max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
        encryption_key: Optional[str] = None,
    ) -> None:
        data_dir = Path(
            os.environ.get("SCM_DATA_DIR", str(Path.home() / ".scm"))
        ).expanduser()
        self.root = Path(root) if root is not None else data_dir / "users"
        self.enabled = bool(enabled)
        self.max_snapshot_bytes = int(max_snapshot_bytes)
        self._encryption_secret = (
            encryption_key
            if encryption_key is not None
            else os.environ.get("SCM_ENCRYPTION_KEY")
        )
        self._locks_guard = threading.Lock()
        self._locks: Dict[str, threading.RLock] = {}
        self._file_locks: Dict[str, FileLock] = {}
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                self.root.chmod(0o700)
            except OSError:
                pass

    @staticmethod
    def user_key(user_id: str) -> str:
        normalized = str(user_id or "default").encode("utf-8")
        return hashlib.sha256(normalized).hexdigest()

    def snapshot_path(self, user_id: str) -> Path:
        return self.root / f"{self.user_key(user_id)}.json"

    def backup_path(self, user_id: str) -> Path:
        return self.root / f"{self.user_key(user_id)}.bak.json"

    def _lock_for(self, user_id: str) -> threading.RLock:
        key = self.user_key(user_id)
        with self._locks_guard:
            return self._locks.setdefault(key, threading.RLock())

    def _file_lock_for(self, user_id: str) -> FileLock:
        key = self.user_key(user_id)
        with self._locks_guard:
            return self._file_locks.setdefault(
                key,
                FileLock(str(self.root / f".{key}.lock")),
            )

    @contextmanager
    def operation(self, user_id: str) -> Iterator[None]:
        """Serialize one user's operations across threads and local processes."""
        if not self.enabled:
            yield
            return
        with self._lock_for(user_id):
            with self._file_lock_for(user_id):
                yield

    @staticmethod
    def _json_bytes(value: Any) -> bytes:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=_json_default,
        ).encode("utf-8")

    @classmethod
    def _memory_bytes(cls, memory: Dict[str, Any]) -> bytes:
        """Compatibility helper retained for v1 checksum verification."""
        return cls._json_bytes(memory)

    def _cipher(self) -> Optional[AESGCM]:
        if not self._encryption_secret:
            return None
        key = hashlib.sha256(self._encryption_secret.encode("utf-8")).digest()
        return AESGCM(key)

    @staticmethod
    def _aad(user_key: str, revision: int) -> bytes:
        return f"scm-state-v2:{user_key}:{revision}".encode("utf-8")

    def _read_revision(self, path: Path) -> int:
        if not path.exists():
            return 0
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            return max(0, int(envelope.get("revision", 0) or 0))
        except Exception:
            return 0

    def _build_envelope(
        self,
        user_id: str,
        state: Dict[str, Any],
        revision: int,
    ) -> Dict[str, Any]:
        state_bytes = self._json_bytes(state)
        user_key = self.user_key(user_id)
        envelope: Dict[str, Any] = {
            "format_version": SNAPSHOT_FORMAT_VERSION,
            "user_key": user_key,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "revision": revision,
            "checksum_sha256": hashlib.sha256(state_bytes).hexdigest(),
            "encrypted": False,
        }
        cipher = self._cipher()
        if cipher is None:
            envelope.update(state)
        else:
            nonce = os.urandom(12)
            ciphertext = cipher.encrypt(
                nonce,
                state_bytes,
                self._aad(user_key, revision),
            )
            envelope.update({
                "encrypted": True,
                "nonce_b64": base64.b64encode(nonce).decode("ascii"),
                "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
            })
        return envelope

    def save(
        self,
        user_id: str,
        engine: Any,
        runtime_state: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        if not self.enabled:
            return None

        memory = engine.export_memory()
        if not isinstance(memory, dict):
            raise SnapshotWriteError("engine export must be a JSON object")
        state = {
            "memory": memory,
            "runtime": runtime_state or {},
        }
        path = self.snapshot_path(user_id)

        with self.operation(user_id):
            revision = self._read_revision(path) + 1
            envelope = self._build_envelope(user_id, state, revision)

            payload = self._json_bytes(envelope)
            if len(payload) > self.max_snapshot_bytes:
                raise SnapshotWriteError(
                    f"snapshot exceeds {self.max_snapshot_bytes} byte safety limit"
                )

            temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            backup_temp: Optional[Path] = None
            try:
                self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
                descriptor = os.open(
                    temp_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                if path.exists():
                    backup = self.backup_path(user_id)
                    backup_temp = backup.with_name(
                        f".{backup.name}.{uuid.uuid4().hex}.tmp"
                    )
                    shutil.copyfile(path, backup_temp)
                    backup_temp.chmod(0o600)
                    os.replace(backup_temp, backup)
                os.replace(temp_path, path)
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
                self._fsync_directory()
            except Exception as exc:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                if backup_temp is not None:
                    try:
                        backup_temp.unlink(missing_ok=True)
                    except Exception:
                        pass
                raise SnapshotWriteError(
                    f"failed to commit snapshot: {type(exc).__name__}"
                ) from exc
        return path

    def _decode_v2_state(
        self,
        envelope: Dict[str, Any],
        user_key: str,
        revision: int,
    ) -> Dict[str, Any]:
        if not envelope.get("encrypted"):
            return {
                "memory": envelope.get("memory"),
                "runtime": envelope.get("runtime") or {},
            }
        cipher = self._cipher()
        if cipher is None:
            raise SnapshotKeyError(
                "snapshot is encrypted but SCM_ENCRYPTION_KEY is missing"
            )
        try:
            nonce = base64.b64decode(envelope["nonce_b64"], validate=True)
            ciphertext = base64.b64decode(
                envelope["ciphertext_b64"], validate=True
            )
            plaintext = cipher.decrypt(
                nonce,
                ciphertext,
                self._aad(user_key, revision),
            )
            state = json.loads(plaintext.decode("utf-8"))
        except Exception as exc:
            raise SnapshotError("snapshot decryption failed") from exc
        if not isinstance(state, dict):
            raise SnapshotError("snapshot state is invalid")
        return state

    def _decode_envelope(
        self,
        user_id: str,
        envelope: Dict[str, Any],
    ) -> tuple[Dict[str, Any], Dict[str, Any], int, Optional[int]]:
        version = int(envelope.get("format_version", 0) or 0)
        if version not in {1, SNAPSHOT_FORMAT_VERSION}:
            raise SnapshotError("snapshot format is unsupported")
        user_key = self.user_key(user_id)
        if envelope.get("user_key") != user_key:
            raise SnapshotError("snapshot identity does not match")

        revision = max(0, int(envelope.get("revision", 0) or 0))
        if version == 1:
            memory = envelope.get("memory")
            runtime_state: Dict[str, Any] = {}
            checksum_bytes = self._memory_bytes(memory)
        else:
            state = self._decode_v2_state(envelope, user_key, revision)
            memory = state.get("memory")
            runtime_state = state.get("runtime") or {}
            checksum_bytes = self._json_bytes({
                "memory": memory,
                "runtime": runtime_state,
            })

        if not isinstance(memory, dict):
            raise SnapshotError("snapshot memory is invalid")
        if not isinstance(runtime_state, dict):
            raise SnapshotError("snapshot runtime state is invalid")
        expected = envelope.get("checksum_sha256")
        actual = hashlib.sha256(checksum_bytes).hexdigest()
        if not expected or not hmac.compare_digest(str(expected), actual):
            raise SnapshotError("snapshot checksum does not match")
        return memory, runtime_state, revision, 1 if version == 1 else None

    def load(self, user_id: str, engine: Any) -> SnapshotLoadResult:
        if not self.enabled:
            return SnapshotLoadResult(loaded=False, status="disabled")

        path = self.snapshot_path(user_id)
        with self.operation(user_id):
            if not path.exists():
                return SnapshotLoadResult(loaded=False, status="missing")
            try:
                size = path.stat().st_size
                if size <= 0 or size > self.max_snapshot_bytes:
                    raise SnapshotError("snapshot size is invalid")
                envelope = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(envelope, dict):
                    raise SnapshotError("snapshot envelope is invalid")
                memory, runtime_state, revision, migrated_from = (
                    self._decode_envelope(user_id, envelope)
                )

                stats = engine.import_memory(memory, replace_existing=True)
                if not isinstance(stats, dict):
                    stats = {}
                repaired = int(stats.get("lineages_repaired", 0) or 0)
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
                        self.user_key(user_id)[:12],
                    )
                return SnapshotLoadResult(
                    loaded=True,
                    status="repaired" if repaired else "loaded",
                    stats={str(k): int(v) for k, v in stats.items()},
                    runtime_state=runtime_state,
                    revision=revision,
                    migrated_from=migrated_from,
                )
            except SnapshotKeyError:
                return SnapshotLoadResult(loaded=False, status="locked")
            except SnapshotWriteError:
                raise
            except Exception:
                quarantine = self._quarantine(path)
                recovered = self._recover_backup(user_id, engine, path)
                if recovered is not None:
                    return SnapshotLoadResult(
                        loaded=True,
                        status="recovered",
                        stats=recovered.stats,
                        quarantine_path=quarantine,
                        runtime_state=recovered.runtime_state,
                        revision=recovered.revision,
                        migrated_from=recovered.migrated_from,
                    )
                return SnapshotLoadResult(
                    loaded=False,
                    status="corrupt",
                    quarantine_path=quarantine,
                )

    def _recover_backup(
        self,
        user_id: str,
        engine: Any,
        current_path: Path,
    ) -> Optional[SnapshotLoadResult]:
        backup = self.backup_path(user_id)
        if not backup.exists():
            return None
        restore_temp: Optional[Path] = None
        try:
            envelope = json.loads(backup.read_text(encoding="utf-8"))
            memory, runtime_state, revision, migrated_from = self._decode_envelope(
                user_id, envelope
            )
            stats = engine.import_memory(memory, replace_existing=True) or {}
            restore_temp = current_path.with_name(
                f".{current_path.name}.{uuid.uuid4().hex}.restore.tmp"
            )
            shutil.copyfile(backup, restore_temp)
            restore_temp.chmod(0o600)
            os.replace(restore_temp, current_path)
            self._fsync_directory()
            repaired = int(stats.get("lineages_repaired", 0) or 0)
            if repaired:
                self.save(
                    user_id,
                    engine,
                    runtime_state=runtime_state,
                )
                revision += 1
                logger.warning(
                    "repaired %d recovered lineage root(s) for user_key=%s",
                    repaired,
                    self.user_key(user_id)[:12],
                )
            return SnapshotLoadResult(
                loaded=True,
                status="recovered",
                stats={str(key): int(value) for key, value in stats.items()},
                runtime_state=runtime_state,
                revision=revision,
                migrated_from=migrated_from,
            )
        except SnapshotWriteError:
            raise
        except Exception:
            if restore_temp is not None:
                try:
                    restore_temp.unlink(missing_ok=True)
                except Exception:
                    pass
            return None

    def delete(self, user_id: str) -> bool:
        if not self.enabled:
            return False
        path = self.snapshot_path(user_id)
        backup = self.backup_path(user_id)
        with self.operation(user_id):
            existed = path.exists()
            path.unlink(missing_ok=True)
            backup.unlink(missing_ok=True)
            self._fsync_directory()
            return existed

    def try_acquire_sleep_lease(self, user_id: str, ttl_seconds: float) -> bool:
        """Local stores already serialize a user's scheduler operations."""
        return True

    def release_sleep_lease(self, user_id: str) -> None:
        """Local operation locks release automatically."""

    def _quarantine(self, path: Path) -> Optional[Path]:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = path.with_name(f"{path.name}.corrupt.{stamp}")
        try:
            os.replace(path, target)
            try:
                target.chmod(0o600)
            except OSError:
                pass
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
