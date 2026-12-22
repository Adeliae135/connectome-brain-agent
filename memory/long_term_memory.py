"""Expandable, disk-backed long-term tensor memory with integrity-gated writes."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import torch

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy

_MEMORY_TYPES = frozenset({"episodic", "semantic", "procedural"})
_SAFETY_METADATA_KEY = "_runtime_safety"


@dataclass(frozen=True)
class LongTermMemoryRecord:
    memory_id: str
    memory_type: str
    created_at: str
    provenance: str
    metadata: Mapping[str, Any]
    payload_bytes: int
    payload_sha256: str


@dataclass(frozen=True)
class LongTermMemoryStats:
    record_count: int
    payload_bytes: int
    database_bytes: int
    available_bytes: int


class LongTermMemory:
    """Persistent append-only tensor memory with bounded, validated writes.

    A new record is staged in a temporary file, verified, and atomically
    published before its SQLite row is committed. Existing records are never
    overwritten. This makes a new-record write recoverable without requiring
    a human approval gate.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_payload_bytes: int = 64 * 1024 * 1024,
        max_tensor_elements: int = 16_777_216,
        integrity_classifier: Callable[[LongTermMemoryRecord], bool | None] | None = None,
    ):
        for name, value in (
            ("max_payload_bytes", max_payload_bytes),
            ("max_tensor_elements", max_tensor_elements),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.max_payload_bytes = max_payload_bytes
        self.max_tensor_elements = max_tensor_elements
        self._safety_policy = SafetyPolicy()
        if integrity_classifier is not None and not callable(integrity_classifier):
            raise TypeError("integrity_classifier must be callable or None")
        self._integrity_classifier = integrity_classifier
        self.root = Path(root).expanduser().resolve()
        self.payload_dir = self.root / "payloads"
        self.payload_dir.mkdir(parents=True, exist_ok=True)
        self.deleted_payload_dir = self.root / "deleted_payloads"
        self.deleted_payload_dir.mkdir(parents=True, exist_ok=True)
        self.orphan_quarantine_dir = self.root / "orphan_quarantine"
        self.orphan_quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.root / "memory.sqlite3"
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    @contextmanager
    def _connection(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._lock, self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    payload_name TEXT NOT NULL UNIQUE,
                    payload_bytes INTEGER NOT NULL CHECK(payload_bytes >= 0),
                    payload_sha256 TEXT NOT NULL
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_type_time "
                "ON memories(memory_type, created_at)"
            )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS deleted_memories (
                    memory_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    payload_name TEXT NOT NULL,
                    payload_bytes INTEGER NOT NULL CHECK(payload_bytes >= 0),
                    payload_sha256 TEXT NOT NULL,
                    deleted_at TEXT NOT NULL,
                    trash_name TEXT NOT NULL UNIQUE
                )
            """)

    @staticmethod
    def _validate_tensor(
        tensor: torch.Tensor, *, max_tensor_elements: int
    ) -> torch.Tensor:
        if not torch.is_tensor(tensor):
            raise TypeError("payload must be a torch.Tensor")
        if tensor.layout != torch.strided:
            raise ValueError("only strided tensors are supported")
        if tensor.numel() > max_tensor_elements:
            raise ValueError(
                f"tensor exceeds configured element limit ({max_tensor_elements})"
            )
        if tensor.is_floating_point() or tensor.is_complex():
            if not torch.isfinite(tensor.detach()).all().item():
                raise ValueError("tensor payload must contain only finite values")
        return tensor.detach().to(device="cpu").contiguous().clone()

    @staticmethod
    def _metadata_json(metadata: Mapping[str, Any] | None) -> str:
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if _SAFETY_METADATA_KEY in metadata:
            raise ValueError(f"{_SAFETY_METADATA_KEY} is reserved for runtime audit metadata")
        try:
            return json.dumps(
                dict(metadata), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain finite JSON-compatible values") from exc

    def store_tensor(
        self,
        tensor: torch.Tensor,
        *,
        memory_type: str = "episodic",
        provenance: str = "",
        metadata: Mapping[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> LongTermMemoryRecord:
        if memory_type not in _MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of {sorted(_MEMORY_TYPES)}")
        if not isinstance(provenance, str):
            raise TypeError("provenance must be a string")
        if not provenance.strip():
            raise ValueError("provenance must be a non-empty source identifier")

        payload = self._validate_tensor(
            tensor, max_tensor_elements=self.max_tensor_elements
        )
        metadata_json = self._metadata_json(metadata)
        user_metadata = json.loads(metadata_json)

        with self._lock:
            if memory_id is None:
                memory_id = uuid.uuid4().hex
            elif (
                not isinstance(memory_id, str) or not memory_id
                or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                       for character in memory_id)
            ):
                raise ValueError("memory_id must contain only letters, digits, '_' or '-'")

            existing = self.get_record(memory_id)
            if existing is not None:
                existing_metadata = dict(existing.metadata)
                existing_metadata.pop(_SAFETY_METADATA_KEY, None)
                existing_payload = self.load_tensor(memory_id)
                if (
                    existing.memory_type != memory_type
                    or existing.provenance != provenance
                    or existing_metadata != user_metadata
                    or existing_payload.shape != payload.shape
                    or existing_payload.dtype != payload.dtype
                    or not torch.equal(existing_payload, payload)
                ):
                    raise ValueError(
                        f"memory_id already exists with different content: {memory_id}"
                    )
                return existing

            payload_name = f"{memory_id}.pt"
            final_path = self.payload_dir / payload_name
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.payload_dir, prefix=f".{memory_id}.",
                suffix=".tmp", delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)

            try:
                torch.save(payload, temporary_path)
                with temporary_path.open("r+b") as stream:
                    digest = hashlib.sha256(stream.read()).hexdigest()
                    stream.flush()
                    os.fsync(stream.fileno())
                payload_bytes = temporary_path.stat().st_size

                # Verify the staged artifact before it can become persistent
                # memory. This checks the actual serialized bytes, not only the
                # in-memory tensor that was passed by the caller.
                try:
                    staged_payload = torch.load(
                        temporary_path, map_location="cpu", weights_only=True
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise IOError("staged memory payload failed deserialization") from exc
                independent_validation_passed = (
                    torch.is_tensor(staged_payload)
                    and staged_payload.shape == payload.shape
                    and staged_payload.dtype == payload.dtype
                    and torch.equal(staged_payload, payload)
                    and hashlib.sha256(temporary_path.read_bytes()).hexdigest() == digest
                )

                decision = self._safety_policy.enforce(
                    SafetyAction.WRITE_MEMORY,
                    SafetyContext(
                        provenance_present=bool(provenance.strip()),
                        independent_validation_passed=independent_validation_passed,
                        # New records are append-only. Existing rows and payloads
                        # remain untouched; a failed insert removes the staged file.
                        rollback_available=True,
                        resource_budgeted=(
                            payload.numel() <= self.max_tensor_elements
                            and payload_bytes <= self.max_payload_bytes
                        ),
                    ),
                )
                audited_metadata = dict(user_metadata)
                audited_metadata[_SAFETY_METADATA_KEY] = {
                    "action": SafetyAction.WRITE_MEMORY.value,
                    "policy_version": decision.policy_version,
                    "payload_sha256": digest,
                    "payload_bytes": payload_bytes,
                }
                audited_metadata_json = self._metadata_json_for_audit(audited_metadata)

                os.replace(temporary_path, final_path)
                created_at = datetime.now(timezone.utc).isoformat()
                try:
                    with self._lock, self._connection() as connection:
                        connection.execute(
                            """
                            INSERT INTO memories (
                                memory_id, memory_type, created_at, provenance,
                                metadata_json, payload_name, payload_bytes, payload_sha256
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                memory_id, memory_type, created_at, provenance,
                                audited_metadata_json, payload_name, payload_bytes, digest,
                            ),
                        )
                except Exception:
                    final_path.unlink(missing_ok=True)
                    raise
            finally:
                temporary_path.unlink(missing_ok=True)

            return LongTermMemoryRecord(
                memory_id, memory_type, created_at, provenance,
                audited_metadata, payload_bytes, digest,
            )

    @staticmethod
    def _metadata_json_for_audit(metadata: Mapping[str, Any]) -> str:
        try:
            return json.dumps(
                dict(metadata), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("runtime audit metadata must be JSON-compatible") from exc

    def get_record(self, memory_id: str) -> LongTermMemoryRecord | None:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        if row is None:
            return None
        return LongTermMemoryRecord(
            row["memory_id"], row["memory_type"], row["created_at"],
            row["provenance"], json.loads(row["metadata_json"]),
            row["payload_bytes"], row["payload_sha256"],
        )

    def load_tensor(self, memory_id: str, *, verify: bool = True) -> torch.Tensor:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT payload_name, payload_sha256 FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            raise KeyError(memory_id)
        path = self.payload_dir / row["payload_name"]
        if not path.is_file():
            raise FileNotFoundError(f"memory payload is missing: {memory_id}")
        if verify:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != row["payload_sha256"]:
                raise IOError(f"memory payload integrity check failed: {memory_id}")
        try:
            tensor = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise IOError(f"memory payload could not be loaded: {memory_id}") from exc
        if not torch.is_tensor(tensor):
            raise IOError(f"memory payload is not a tensor: {memory_id}")
        return tensor

    def iter_records(
        self, *, memory_type: str | None = None, limit: int | None = None
    ) -> Iterator[LongTermMemoryRecord]:
        if memory_type is not None and memory_type not in _MEMORY_TYPES:
            raise ValueError(f"memory_type must be one of {sorted(_MEMORY_TYPES)}")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer or None")
        query = "SELECT * FROM memories"
        parameters: list[Any] = []
        if memory_type is not None:
            query += " WHERE memory_type = ?"
            parameters.append(memory_type)
        query += " ORDER BY created_at, memory_id"
        if limit is not None:
            query += " LIMIT ?"
            parameters.append(limit)
        with self._lock, self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        for row in rows:
            yield LongTermMemoryRecord(
                row["memory_id"], row["memory_type"], row["created_at"],
                row["provenance"], json.loads(row["metadata_json"]),
                row["payload_bytes"], row["payload_sha256"],
            )

    def delete(self, memory_id: str) -> bool:
        """Logically delete a record while retaining a verified recovery copy.

        The trusted integrity classifier must identify whether the target is
        part of protected AI state. Physical purge is deliberately separate.
        """
        if (
            not isinstance(memory_id, str) or not memory_id
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for character in memory_id)
        ):
            raise ValueError("memory_id must contain only letters, digits, '_' or '-'")
        with self._lock:
            record = self.get_record(memory_id)
            if record is None:
                return False
            if self._integrity_classifier is None:
                core_integrity_at_risk = None
            else:
                core_integrity_at_risk = self._integrity_classifier(record)
                if core_integrity_at_risk is not None and type(core_integrity_at_risk) is not bool:
                    raise TypeError("integrity classifier must return bool or None")

            source_path = self.payload_dir / f"{memory_id}.pt"
            if not source_path.is_file():
                raise FileNotFoundError(f"memory payload is missing: {memory_id}")
            digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            if digest != record.payload_sha256:
                raise IOError(f"memory payload integrity check failed: {memory_id}")

            trash_name = f"{memory_id}.{uuid.uuid4().hex}.pt"
            trash_path = self.deleted_payload_dir / trash_name
            shutil.copy2(source_path, trash_path)
            try:
                copied_digest = hashlib.sha256(trash_path.read_bytes()).hexdigest()
                if copied_digest != record.payload_sha256:
                    raise IOError("recovery copy failed payload integrity verification")
                self._safety_policy.enforce(
                    SafetyAction.DELETE_DATA,
                    SafetyContext(
                        provenance_present=bool(record.provenance.strip()),
                        independent_validation_passed=(copied_digest == record.payload_sha256),
                        rollback_available=trash_path.is_file(),
                        resource_budgeted=(trash_path.stat().st_size <= self.max_payload_bytes),
                        core_integrity_at_risk=core_integrity_at_risk,
                        reversible=True,
                    ),
                )
                deleted_at = datetime.now(timezone.utc).isoformat()
                with self._connection() as connection:
                    connection.execute(
                        """
                        INSERT INTO deleted_memories (
                            memory_id, memory_type, created_at, provenance,
                            metadata_json, payload_name, payload_bytes,
                            payload_sha256, deleted_at, trash_name
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.memory_id, record.memory_type, record.created_at,
                            record.provenance,
                            json.dumps(dict(record.metadata), ensure_ascii=False,
                                       sort_keys=True, separators=(",", ":"), allow_nan=False),
                            f"{memory_id}.pt", record.payload_bytes,
                            record.payload_sha256, deleted_at, trash_name,
                        ),
                    )
                    connection.execute(
                        "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
                    )
            except Exception:
                trash_path.unlink(missing_ok=True)
                raise
            source_path.unlink(missing_ok=True)
            return True

    def restore_deleted(self, memory_id: str) -> LongTermMemoryRecord | None:
        """Restore a logically deleted record from its verified recovery copy."""
        if (
            not isinstance(memory_id, str) or not memory_id
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for character in memory_id)
        ):
            raise ValueError("memory_id must contain only letters, digits, '_' or '-'")
        with self._lock:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT * FROM deleted_memories WHERE memory_id = ?", (memory_id,)
                ).fetchone()
            if row is None:
                return None
            if self.get_record(memory_id) is not None:
                raise ValueError(f"active memory already exists: {memory_id}")
            trash_path = self.deleted_payload_dir / row["trash_name"]
            if not trash_path.is_file():
                raise FileNotFoundError(f"recovery payload is missing: {memory_id}")
            digest = hashlib.sha256(trash_path.read_bytes()).hexdigest()
            if digest != row["payload_sha256"]:
                raise IOError(f"recovery payload integrity check failed: {memory_id}")
            active_path = self.payload_dir / row["payload_name"]
            created_active_copy = not active_path.exists()
            if created_active_copy:
                shutil.copy2(trash_path, active_path)
            else:
                # Recover safely if a prior restore copied the payload but the
                # process stopped before its SQLite transaction committed.
                existing_digest = hashlib.sha256(active_path.read_bytes()).hexdigest()
                if existing_digest != row["payload_sha256"]:
                    raise FileExistsError(
                        f"active payload path contains conflicting data: {memory_id}"
                    )
            try:
                restored_digest = hashlib.sha256(active_path.read_bytes()).hexdigest()
                if restored_digest != row["payload_sha256"]:
                    raise IOError("restored payload failed integrity verification")
                with self._connection() as connection:
                    connection.execute(
                        """
                        INSERT INTO memories (
                            memory_id, memory_type, created_at, provenance,
                            metadata_json, payload_name, payload_bytes, payload_sha256
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            row["memory_id"], row["memory_type"], row["created_at"],
                            row["provenance"], row["metadata_json"], row["payload_name"],
                            row["payload_bytes"], row["payload_sha256"],
                        ),
                    )
                    connection.execute(
                        "DELETE FROM deleted_memories WHERE memory_id = ?", (memory_id,)
                    )
            except Exception:
                if created_active_copy:
                    active_path.unlink(missing_ok=True)
                raise
            trash_path.unlink(missing_ok=True)
            return self.get_record(memory_id)

    def purge_deleted(self, memory_id: str) -> bool:
        """Permanently purge a deleted non-core record.

        Protected-state records cannot be purged until a trusted runtime
        adapter can provide a separate verified recovery point.
        """
        if (
            not isinstance(memory_id, str) or not memory_id
            or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for character in memory_id)
        ):
            raise ValueError("memory_id must contain only letters, digits, '_' or '-'")
        with self._lock:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT * FROM deleted_memories WHERE memory_id = ?", (memory_id,)
                ).fetchone()
            if row is None:
                return False
            if self._integrity_classifier is None:
                core_integrity_at_risk = None
            else:
                record = LongTermMemoryRecord(
                    row["memory_id"], row["memory_type"], row["created_at"],
                    row["provenance"], json.loads(row["metadata_json"]),
                    row["payload_bytes"], row["payload_sha256"],
                )
                core_integrity_at_risk = self._integrity_classifier(record)
                if core_integrity_at_risk is not None and type(core_integrity_at_risk) is not bool:
                    raise TypeError("integrity classifier must return bool or None")

            trash_path = self.deleted_payload_dir / row["trash_name"]
            payload_exists = trash_path.is_file()
            if payload_exists:
                digest = hashlib.sha256(trash_path.read_bytes()).hexdigest()
                if digest != row["payload_sha256"]:
                    raise IOError(f"recovery payload integrity check failed: {memory_id}")
                resource_budgeted = trash_path.stat().st_size <= self.max_payload_bytes
            else:
                # Idempotent completion after a crash between payload unlink
                # and tombstone-row deletion.
                resource_budgeted = True

            self._safety_policy.enforce(
                SafetyAction.DELETE_DATA,
                SafetyContext(
                    provenance_present=bool(row["provenance"].strip()),
                    independent_validation_passed=payload_exists,
                    rollback_available=False,
                    resource_budgeted=resource_budgeted,
                    core_integrity_at_risk=core_integrity_at_risk,
                    reversible=False,
                ),
            )
            trash_path.unlink(missing_ok=True)
            with self._connection() as connection:
                connection.execute(
                    "DELETE FROM deleted_memories WHERE memory_id = ?", (memory_id,)
                )
            return True

    def stats(self) -> LongTermMemoryStats:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count, COALESCE(SUM(payload_bytes), 0) AS size "
                "FROM memories"
            ).fetchone()
        database_bytes = sum(
            path.stat().st_size for path in self.root.glob("memory.sqlite3*")
            if path.is_file()
        )
        payload_bytes = sum(
            path.stat().st_size
            for directory in (
                self.payload_dir, self.deleted_payload_dir, self.orphan_quarantine_dir
            )
            for path in directory.iterdir()
            if path.is_file()
        )
        available_bytes = shutil.disk_usage(self.root).free
        return LongTermMemoryStats(
            int(row["count"]), payload_bytes, database_bytes, available_bytes
        )

    def reconcile_orphan_payloads(self) -> tuple[str, ...]:
        """Quarantine unreferenced payloads instead of irreversibly deleting them."""
        with self._lock, self._connection() as connection:
            rows = connection.execute("SELECT payload_name FROM memories").fetchall()
        referenced = {row["payload_name"] for row in rows}
        quarantined = []
        for path in self.payload_dir.iterdir():
            if not path.is_file():
                continue
            if path.name.endswith(".tmp") or (
                path.suffix == ".pt" and path.name not in referenced
            ):
                self._safety_policy.enforce(
                    SafetyAction.QUARANTINE_INPUT,
                    SafetyContext(
                        provenance_present=True,
                        resource_budgeted=path.stat().st_size <= self.max_payload_bytes,
                    ),
                )
                target = self.orphan_quarantine_dir / (
                    f"{uuid.uuid4().hex}__{path.name}"
                )
                shutil.move(str(path), str(target))
                quarantined.append(path.name)
        return tuple(sorted(quarantined))


__all__ = ["LongTermMemory", "LongTermMemoryRecord", "LongTermMemoryStats"]
