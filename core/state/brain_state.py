"""Hardware-independent, atomic checkpoint storage for brain-like AI state.

The format stores logical state on CPU and records a versioned manifest. Runtime
backends export/import their own state tensors; device contexts are never saved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import uuid
from typing import Any, Mapping

import torch

BRAIN_STATE_SCHEMA_VERSION = 1
_MANIFEST_FILENAME = "manifest.json"


class BrainStateError(RuntimeError):
    """Base error for portable brain-state persistence."""


class BrainStateIntegrityError(BrainStateError):
    """Raised when a checkpoint payload does not match its manifest."""


class BrainStateCompatibilityError(BrainStateError):
    """Raised when a checkpoint schema cannot be loaded by this runtime."""


def _normalize_value(value: Any, path: str = "sections") -> Any:
    """Convert supported state values to portable CPU-backed primitives."""
    if torch.is_tensor(value):
        if value.layout != torch.strided:
            raise TypeError(f"{path}: only strided tensors are currently supported")
        normalized = value.detach().to(device="cpu").contiguous()
        if (normalized.is_floating_point() or normalized.is_complex()) and not torch.isfinite(normalized).all().item():
            raise ValueError(f"{path}: tensor values must be finite")
        return normalized
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path}: floating-point values must be finite")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: mapping keys must be strings")
            normalized[key] = _normalize_value(item, f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise TypeError(
        f"{path}: unsupported state value {type(value).__name__}; "
        "export backend objects as tensors and primitive containers"
    )


def _json_metadata(value: Mapping[str, Any]) -> dict[str, Any]:
    normalized = _normalize_value(value, "metadata")

    def ensure_json(item: Any, path: str) -> None:
        if torch.is_tensor(item):
            raise TypeError(f"{path}: manifest metadata must be JSON-compatible")
        if isinstance(item, dict):
            for key, child in item.items():
                ensure_json(child, f"{path}.{key}")
        elif isinstance(item, list):
            for index, child in enumerate(item):
                ensure_json(child, f"{path}[{index}]")

    ensure_json(normalized, "metadata")
    json.dumps(normalized, ensure_ascii=False, allow_nan=False)
    return normalized


@dataclass
class BrainStateSnapshot:
    """Logical brain state independent of a particular CPU/GPU backend.

    Sections may include connectome, neurons, synapses, memory, cognition,
    learning, rng, and event_queue. Values contain tensors and primitive
    nested containers only.
    """

    sections: Mapping[str, Any]
    logical_step: int = 0
    model_version: str = "unspecified"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: int = BRAIN_STATE_SCHEMA_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.schema_version != BRAIN_STATE_SCHEMA_VERSION:
            raise BrainStateCompatibilityError(
                f"new snapshots must use schema version {BRAIN_STATE_SCHEMA_VERSION}"
            )
        if not isinstance(self.logical_step, int) or self.logical_step < 0:
            raise ValueError("logical_step must be a non-negative integer")
        if not isinstance(self.model_version, str) or not self.model_version:
            raise ValueError("model_version must be a non-empty string")
        if not isinstance(self.created_at, str) or not self.created_at:
            raise ValueError("created_at must be a non-empty ISO timestamp")
        normalized_sections = _normalize_value(self.sections)
        if not isinstance(normalized_sections, dict) or not normalized_sections:
            raise ValueError("sections must be a non-empty mapping")
        if any(not key for key in normalized_sections):
            raise ValueError("section names must not be empty")
        self.sections = normalized_sections
        self.metadata = _json_metadata(self.metadata)


@dataclass(frozen=True)
class BrainStateManifest:
    schema_version: int
    payload_file: str
    payload_sha256: str
    payload_bytes: int
    logical_step: int
    model_version: str
    created_at: str
    section_names: tuple[str, ...]
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "payload_file": self.payload_file,
            "payload_sha256": self.payload_sha256,
            "payload_bytes": self.payload_bytes,
            "logical_step": self.logical_step,
            "model_version": self.model_version,
            "created_at": self.created_at,
            "section_names": list(self.section_names),
            "metadata": dict(self.metadata),
        }


class BrainStateManager:
    """Store portable snapshots with immutable payloads and atomic manifest swaps."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    @property
    def manifest_path(self) -> Path:
        return self.directory / _MANIFEST_FILENAME

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        encoded = json.dumps(
            data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        try:
            with temporary.open("wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def save(self, snapshot: BrainStateSnapshot) -> BrainStateManifest:
        if not isinstance(snapshot, BrainStateSnapshot):
            raise TypeError("snapshot must be a BrainStateSnapshot")
        self.directory.mkdir(parents=True, exist_ok=True)
        generation = uuid.uuid4().hex
        payload_name = f"state-{generation}.pt"
        payload_path = self.directory / payload_name
        temporary_payload = self.directory / f".{payload_name}.tmp"
        payload = {
            "schema_version": snapshot.schema_version,
            "logical_step": snapshot.logical_step,
            "model_version": snapshot.model_version,
            "created_at": snapshot.created_at,
            "sections": _normalize_value(snapshot.sections),
        }
        try:
            with temporary_payload.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_payload, payload_path)
            manifest = BrainStateManifest(
                schema_version=snapshot.schema_version,
                payload_file=payload_name,
                payload_sha256=self._sha256(payload_path),
                payload_bytes=payload_path.stat().st_size,
                logical_step=snapshot.logical_step,
                model_version=snapshot.model_version,
                created_at=snapshot.created_at,
                section_names=tuple(sorted(snapshot.sections)),
                metadata=dict(snapshot.metadata),
            )
            self._atomic_write_json(self.manifest_path, manifest.to_dict())
            return manifest
        finally:
            if temporary_payload.exists():
                temporary_payload.unlink()

    def read_manifest(self) -> BrainStateManifest:
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"No brain-state checkpoint at {self.directory}") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise BrainStateIntegrityError("Checkpoint manifest is unreadable") from exc

        required = {
            "schema_version", "payload_file", "payload_sha256", "payload_bytes",
            "logical_step", "model_version", "created_at", "section_names", "metadata",
        }
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise BrainStateIntegrityError("Checkpoint manifest is missing required fields")
        if raw["schema_version"] != BRAIN_STATE_SCHEMA_VERSION:
            raise BrainStateCompatibilityError(
                f"checkpoint schema {raw['schema_version']} is not supported; "
                f"runtime supports {BRAIN_STATE_SCHEMA_VERSION}"
            )
        payload_file = raw["payload_file"]
        if not isinstance(payload_file, str) or Path(payload_file).name != payload_file:
            raise BrainStateIntegrityError("Manifest payload_file must be a local filename")
        if not isinstance(raw["section_names"], list) or not all(
            isinstance(name, str) for name in raw["section_names"]
        ):
            raise BrainStateIntegrityError("Manifest section_names is invalid")
        if not isinstance(raw["metadata"], dict):
            raise BrainStateIntegrityError("Manifest metadata is invalid")
        return BrainStateManifest(
            schema_version=raw["schema_version"],
            payload_file=payload_file,
            payload_sha256=raw["payload_sha256"],
            payload_bytes=raw["payload_bytes"],
            logical_step=raw["logical_step"],
            model_version=raw["model_version"],
            created_at=raw["created_at"],
            section_names=tuple(raw["section_names"]),
            metadata=raw["metadata"],
        )

    def verify(self) -> BrainStateManifest:
        manifest = self.read_manifest()
        payload_path = self.directory / manifest.payload_file
        if not payload_path.is_file():
            raise BrainStateIntegrityError("Checkpoint payload is missing")
        if payload_path.stat().st_size != manifest.payload_bytes:
            raise BrainStateIntegrityError("Checkpoint payload size does not match manifest")
        if self._sha256(payload_path) != manifest.payload_sha256:
            raise BrainStateIntegrityError("Checkpoint payload checksum does not match manifest")
        return manifest

    def load(self, *, map_location: str | torch.device = "cpu") -> BrainStateSnapshot:
        manifest = self.verify()
        payload_path = self.directory / manifest.payload_file
        try:
            payload = torch.load(payload_path, map_location=map_location, weights_only=True)
        except Exception as exc:
            raise BrainStateIntegrityError(
                "Checkpoint payload could not be decoded safely"
            ) from exc
        if not isinstance(payload, dict):
            raise BrainStateIntegrityError("Checkpoint payload root must be a mapping")
        if payload.get("schema_version") != manifest.schema_version:
            raise BrainStateIntegrityError("Payload and manifest schema versions differ")
        if payload.get("logical_step") != manifest.logical_step:
            raise BrainStateIntegrityError("Payload and manifest logical steps differ")
        if payload.get("model_version") != manifest.model_version:
            raise BrainStateIntegrityError("Payload and manifest model versions differ")
        sections = payload.get("sections")
        if not isinstance(sections, dict):
            raise BrainStateIntegrityError("Checkpoint payload has no sections mapping")
        if tuple(sorted(sections)) != tuple(sorted(manifest.section_names)):
            raise BrainStateIntegrityError("Payload and manifest section names differ")
        return BrainStateSnapshot(
            sections=sections,
            logical_step=payload["logical_step"],
            model_version=payload["model_version"],
            metadata=manifest.metadata,
            schema_version=payload["schema_version"],
            created_at=payload["created_at"],
        )
