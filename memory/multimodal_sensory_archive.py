"""Persistent raw sensory-event archive for multimodal episodic memory.

Payloads are opaque bytes: capture, decoding, feature extraction and temporal
alignment belong to separate perception adapters. The archive preserves source
material so future encoders can reprocess it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping


_MODALITIES = frozenset({"vision", "audio", "text", "action", "other"})


@dataclass(frozen=True)
class SensoryEventRecord:
    event_id: str
    episode_id: str
    modality: str
    timestamp_ns: int
    duration_ns: int
    media_type: str
    created_at: str
    metadata: Mapping[str, Any]
    payload_bytes: int
    payload_sha256: str


@dataclass(frozen=True)
class SensoryAssociation:
    source_event_id: str
    target_event_id: str
    relation: str
    metadata: Mapping[str, Any]


class MultimodalSensoryArchive:
    """Append-oriented, disk-backed archive for original sensory payloads.

    The archive has no configured record/byte quota and never silently evicts
    data. Filesystem capacity is the physical limit. Event metadata is indexed
    in SQLite; payloads are immutable files verified with SHA-256 on read.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.payload_dir = self.root / "payloads"
        self.payload_dir.mkdir(parents=True, exist_ok=True)
        self.database_path = self.root / "sensory.sqlite3"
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
                CREATE TABLE IF NOT EXISTS sensory_events (
                    event_id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    timestamp_ns INTEGER NOT NULL CHECK(timestamp_ns >= 0),
                    duration_ns INTEGER NOT NULL CHECK(duration_ns >= 0),
                    media_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    payload_name TEXT NOT NULL UNIQUE,
                    payload_bytes INTEGER NOT NULL CHECK(payload_bytes >= 0),
                    payload_sha256 TEXT NOT NULL
                )
            """)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_sensory_episode_time "
                "ON sensory_events(episode_id, timestamp_ns, event_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_sensory_modality_time "
                "ON sensory_events(modality, timestamp_ns, event_id)"
            )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS sensory_associations (
                    source_event_id TEXT NOT NULL REFERENCES sensory_events(event_id) ON DELETE CASCADE,
                    target_event_id TEXT NOT NULL REFERENCES sensory_events(event_id) ON DELETE CASCADE,
                    relation TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY(source_event_id, target_event_id, relation)
                )
            """)

    @staticmethod
    def _validate_metadata(metadata: Mapping[str, Any] | None) -> str:
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        try:
            return json.dumps(
                dict(metadata), ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain finite JSON-compatible values") from exc

    @staticmethod
    def _validate_nonnegative_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    @staticmethod
    def _record(row: sqlite3.Row) -> SensoryEventRecord:
        return SensoryEventRecord(
            event_id=row["event_id"],
            episode_id=row["episode_id"],
            modality=row["modality"],
            timestamp_ns=row["timestamp_ns"],
            duration_ns=row["duration_ns"],
            media_type=row["media_type"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata_json"]),
            payload_bytes=row["payload_bytes"],
            payload_sha256=row["payload_sha256"],
        )

    def store_event(
        self,
        payload: bytes,
        *,
        episode_id: str,
        modality: str,
        timestamp_ns: int,
        duration_ns: int = 0,
        media_type: str = "application/octet-stream",
        metadata: Mapping[str, Any] | None = None,
        event_id: str | None = None,
    ) -> SensoryEventRecord:
        """Persist one original sensory segment and its temporal provenance."""
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if modality not in _MODALITIES:
            raise ValueError(f"modality must be one of {sorted(_MODALITIES)}")
        self._validate_nonnegative_integer("timestamp_ns", timestamp_ns)
        self._validate_nonnegative_integer("duration_ns", duration_ns)
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("media_type must be a non-empty string")
        if event_id is None:
            event_id = uuid.uuid4().hex
        if not isinstance(event_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", event_id):
            raise ValueError("event_id must contain only letters, digits, '_' or '-' (max 128)")
        metadata_json = self._validate_metadata(metadata)
        digest = hashlib.sha256(payload).hexdigest()
        payload_name = f"{event_id}.blob"
        final_path = self.payload_dir / payload_name

        with self._lock:
            if final_path.exists():
                raise FileExistsError(f"sensory payload already exists: {event_id}")
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.payload_dir, prefix=f".{event_id}.",
                suffix=".tmp", delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
            try:
                os.replace(temporary_path, final_path)
                created_at = datetime.now(timezone.utc).isoformat()
                try:
                    with self._connection() as connection:
                        connection.execute(
                            """
                            INSERT INTO sensory_events (
                                event_id, episode_id, modality, timestamp_ns,
                                duration_ns, media_type, created_at, metadata_json,
                                payload_name, payload_bytes, payload_sha256
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                event_id, episode_id, modality, timestamp_ns,
                                duration_ns, media_type, created_at, metadata_json,
                                payload_name, len(payload), digest,
                            ),
                        )
                except Exception:
                    final_path.unlink(missing_ok=True)
                    raise
            finally:
                temporary_path.unlink(missing_ok=True)

        record = self.get_event(event_id)
        if record is None:
            raise RuntimeError("stored sensory event could not be read back")
        return record

    def get_event(self, event_id: str) -> SensoryEventRecord | None:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM sensory_events WHERE event_id = ?", (event_id,)
            ).fetchone()
        return None if row is None else self._record(row)

    def load_payload(self, event_id: str, *, verify: bool = True) -> bytes:
        with self._lock, self._connection() as connection:
            row = connection.execute(
                "SELECT payload_name, payload_sha256 FROM sensory_events "
                "WHERE event_id = ?", (event_id,)
            ).fetchone()
        if row is None:
            raise KeyError(event_id)
        path = self.payload_dir / row["payload_name"]
        if not path.is_file():
            raise FileNotFoundError(f"sensory payload is missing: {event_id}")
        payload = path.read_bytes()
        if verify and hashlib.sha256(payload).hexdigest() != row["payload_sha256"]:
            raise IOError(f"sensory payload integrity check failed: {event_id}")
        return payload

    def iter_events(
        self,
        *,
        episode_id: str | None = None,
        modality: str | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Iterator[SensoryEventRecord]:
        """Return a stable, bounded page; payload bytes are not loaded."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if modality is not None and modality not in _MODALITIES:
            raise ValueError(f"modality must be one of {sorted(_MODALITIES)}")
        if start_ns is not None:
            self._validate_nonnegative_integer("start_ns", start_ns)
        if end_ns is not None:
            self._validate_nonnegative_integer("end_ns", end_ns)
        if start_ns is not None and end_ns is not None and end_ns < start_ns:
            raise ValueError("end_ns must be greater than or equal to start_ns")

        clauses, parameters = [], []
        for column, value in (
            ("episode_id", episode_id), ("modality", modality),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                parameters.append(value)
        if start_ns is not None:
            clauses.append("timestamp_ns >= ?")
            parameters.append(start_ns)
        if end_ns is not None:
            clauses.append("timestamp_ns <= ?")
            parameters.append(end_ns)
        query = "SELECT * FROM sensory_events"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp_ns, event_id LIMIT ? OFFSET ?"
        parameters.extend((limit, offset))
        with self._lock, self._connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        for row in rows:
            yield self._record(row)

    def associate_events(
        self,
        source_event_id: str,
        target_event_id: str,
        *,
        relation: str = "co_occurs",
        metadata: Mapping[str, Any] | None = None,
    ) -> SensoryAssociation:
        """Create a directed, typed link between two archived sensory events."""
        if source_event_id == target_event_id:
            raise ValueError("an event cannot be associated with itself")
        if not isinstance(relation, str) or not relation.strip():
            raise ValueError("relation must be a non-empty string")
        metadata_json = self._validate_metadata(metadata)
        with self._lock, self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sensory_associations (
                    source_event_id, target_event_id, relation, metadata_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(source_event_id, target_event_id, relation)
                DO UPDATE SET metadata_json = excluded.metadata_json
                """,
                (source_event_id, target_event_id, relation, metadata_json),
            )
        return SensoryAssociation(
            source_event_id, target_event_id, relation, json.loads(metadata_json)
        )

    def iter_associations(
        self, event_id: str, *, limit: int = 100
    ) -> Iterator[SensoryAssociation]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        with self._lock, self._connection() as connection:
            rows = connection.execute(
                """
                SELECT source_event_id, target_event_id, relation, metadata_json
                FROM sensory_associations
                WHERE source_event_id = ? OR target_event_id = ?
                ORDER BY source_event_id, target_event_id, relation LIMIT ?
                """,
                (event_id, event_id, limit),
            ).fetchall()
        for row in rows:
            yield SensoryAssociation(
                row["source_event_id"], row["target_event_id"], row["relation"],
                json.loads(row["metadata_json"]),
            )

    def delete_event(self, event_id: str) -> bool:
        """Explicitly delete an event; related links cascade through the schema."""
        with self._lock:
            with self._connection() as connection:
                row = connection.execute(
                    "SELECT payload_name FROM sensory_events WHERE event_id = ?",
                    (event_id,),
                ).fetchone()
                if row is None:
                    return False
                connection.execute(
                    "DELETE FROM sensory_events WHERE event_id = ?", (event_id,)
                )
            (self.payload_dir / row["payload_name"]).unlink(missing_ok=True)
        return True


__all__ = [
    "MultimodalSensoryArchive",
    "SensoryAssociation",
    "SensoryEventRecord",
]
