"""Versioned, integrity-checked persistence for model and runtime session state.

Dynamic cortical topology is restored before tensor weights. Schema migrations
are explicit and fail closed; arbitrary Python objects are never deserialized.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import torch

from runtime.session import BrainSessionState
from runtime.topology import (
    describe_topology,
    restore_topology,
    topology_fingerprint,
    validate_state_dict_compatibility,
)

SCHEMA_VERSION = 2


def _validate_finite_tree(value: Any, path: str = "checkpoint") -> None:
    """Reject non-finite floating state without restricting finite model evolution."""
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            try:
                finite = torch.isfinite(value.detach()).all().item()
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"{path} could not be checked for finite values") from exc
            if not finite:
                raise ValueError(f"{path} contains non-finite tensor values")
        return
    if isinstance(value, float):
        if not torch.isfinite(torch.tensor(value, dtype=torch.float64)).item():
            raise ValueError(f"{path} contains a non-finite floating-point value")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_finite_tree(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_finite_tree(item, f"{path}[{index}]")



def _encode(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(item) for item in value]}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("session state dictionaries must use string keys")
        return {key: _encode(item) for key, item in value.items()}
    raise TypeError(f"unsupported checkpoint value: {type(value).__name__}")


def _decode(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device=device)
    if isinstance(value, list):
        return [_decode(item, device) for item in value]
    if isinstance(value, dict):
        if set(value) == {"__tuple__"}:
            return tuple(_decode(item, device) for item in value["__tuple__"])
        return {key: _decode(item, device) for key, item in value.items()}
    return value


def _digest(value: Any, hasher: "hashlib._Hash") -> None:
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        hasher.update(b"T")
        hasher.update(str(tensor.dtype).encode())
        hasher.update(json.dumps(list(tensor.shape)).encode())
        hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        hasher.update(b"D")
        for key in sorted(value):
            hasher.update(str(key).encode())
            _digest(value[key], hasher)
    elif isinstance(value, (list, tuple)):
        hasher.update(b"L")
        for item in value:
            _digest(item, hasher)
    else:
        hasher.update(type(value).__name__.encode())
        hasher.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def _payload_digest(payload: Mapping[str, Any]) -> str:
    hasher = hashlib.sha256()
    for key in sorted(payload):
        if key != "integrity_sha256":
            hasher.update(key.encode())
            _digest(payload[key], hasher)
    return hasher.hexdigest()


def _migrate_v1_to_v2(payload: dict[str, Any]) -> dict[str, Any]:
    """Preserve legacy fixed-topology checkpoints without guessing structure."""
    migrated = dict(payload)
    migrated["schema_version"] = 2
    migrated["topology"] = None
    migrated["topology_fingerprint"] = None
    return migrated


MIGRATION_REGISTRY = {1: _migrate_v1_to_v2}


def _migrate_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    version = payload.get("schema_version")
    if not isinstance(version, int) or version < 1 or version > SCHEMA_VERSION:
        raise ValueError(f"unsupported runtime checkpoint schema: {version!r}")
    migrated = dict(payload)
    applied = []
    while version < SCHEMA_VERSION:
        migration = MIGRATION_REGISTRY.get(version)
        if migration is None:
            raise ValueError(f"no checkpoint migration registered from schema {version}")
        migrated = migration(migrated)
        next_version = migrated.get("schema_version")
        if next_version != version + 1:
            raise ValueError("checkpoint migration did not advance exactly one schema version")
        applied.append(f"{version}->{next_version}")
        version = next_version
    return migrated, applied


def _migrate_allowlisted_model_state_additions(
    model: torch.nn.Module, state: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Initialize only the complete new cortical-attention gate on legacy models.

    All other missing, unexpected, or shape-incompatible state remains an error.
    The allowlist is intentionally exact and applies only when the current model
    exposes the lifecycle integration's cortical_memory_attention module.
    """
    current = model.state_dict()
    prefix = "cortical_memory_attention.gate_network."
    expected = {name for name in current if name.startswith(prefix)}
    missing = set(current) - set(state)
    unexpected = set(state) - set(current)
    if not missing:
        return dict(state), []
    if not expected or missing != expected or unexpected:
        return dict(state), []
    mismatched = [
        name for name in set(current) & set(state)
        if torch.is_tensor(current[name]) and (
            not torch.is_tensor(state[name]) or current[name].shape != state[name].shape
        )
    ]
    if mismatched:
        return dict(state), []
    migrated = dict(state)
    for name in sorted(expected):
        migrated[name] = current[name].detach().clone()
    return migrated, ["initialize_default_cortical_memory_attention_gate"]


def _named_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    result = {}
    for parameter, state in optimizer.state.items():
        name = names.get(id(parameter))
        if name is not None:
            result[name] = _encode(state)
    return result


def _optimizer_matches_model(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> bool:
    model_ids = {id(parameter) for parameter in model.parameters()}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    return bool(optimizer_ids) and optimizer_ids.issubset(model_ids)


def _restore_named_optimizer_state(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer, saved: Mapping[str, Any]
) -> int:
    restored = 0
    for name, parameter in model.named_parameters():
        state = saved.get(name)
        if not isinstance(state, dict):
            continue
        compatible = True
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = state.get(key)
            if torch.is_tensor(value) and value.shape != parameter.shape:
                compatible = False
                break
        if not compatible:
            continue
        restored_state = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                if key == "step" and value.ndim == 0:
                    restored_state[key] = value.cpu()
                else:
                    restored_state[key] = value.to(device=parameter.device)
            else:
                restored_state[key] = value
        optimizer.state[parameter] = restored_state
        restored += 1
    return restored


class RuntimeCheckpointStore:
    """Save and restore model weights, dynamic topology, optimizer, session and RNG."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def save(
        self,
        model: torch.nn.Module,
        *,
        session: BrainSessionState | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        try:
            safe_metadata = json.loads(
                json.dumps(dict(metadata or {}), sort_keys=True, ensure_ascii=False, allow_nan=False)
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("checkpoint metadata must be finite JSON-serializable values") from exc

        topology = describe_topology(model)
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_state_dict": model.state_dict(),
            "topology": topology,
            "topology_fingerprint": topology_fingerprint(topology),
            "metadata": safe_metadata,
            "saved_at": datetime.now().astimezone().isoformat(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "python_rng_state": _encode(random.getstate()),
        }
        if torch.cuda.is_available():
            payload["cuda_rng_states"] = [state.cpu() for state in torch.cuda.get_rng_state_all()]
        if optimizer is not None:
            payload["optimizer_state_by_name"] = _named_optimizer_state(model, optimizer)
        if session is not None:
            payload["session"] = {
                "session_id": session.session_id,
                "created_at": session.created_at.isoformat(),
                "last_activity_at": session.last_activity_at.isoformat(),
                "turn_count": session.turn_count,
                "previous_sensory_state": _encode(session.previous_sensory_state),
                "previous_prediction": _encode(session.previous_prediction),
                "ssm_state": _encode(session.ssm_state),
                "text_context": _encode(session.text_context),
                "cortex_state": _encode(session.cortex_state),
            }
        # Check the complete serialized state before touching the existing checkpoint.
        # Finite parameter/structure changes remain unrestricted.
        _validate_finite_tree(payload)
        payload["integrity_sha256"] = _payload_digest(payload)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{self.path.name}.", suffix=".tmp",
                dir=self.path.parent, delete=False
            ) as handle:
                temporary = Path(handle.name)
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.path)
        except Exception:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise
        return self.path

    def load(
        self,
        model: torch.nn.Module,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        map_location: str | torch.device = "cpu",
        strict: bool = True,
        restore_rng: bool = False,
    ) -> dict[str, Any]:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        target = torch.device(map_location)
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("malformed runtime checkpoint payload")
        # Reject unsupported schema versions before integrity verification so a
        # malformed/future format is reported as a schema error, not a digest error.
        source_schema = payload.get("schema_version")
        if type(source_schema) is not int or source_schema < 1 or source_schema > SCHEMA_VERSION:
            raise ValueError(f"unsupported runtime checkpoint schema: {source_schema!r}")
        expected = payload.get("integrity_sha256")
        if not isinstance(expected, str) or _payload_digest(payload) != expected:
            raise ValueError("runtime checkpoint integrity verification failed")
        # A valid checksum proves byte consistency, not numerical usability.
        # Validate before topology reconstruction or any live model mutation.
        _validate_finite_tree(payload)

        original_schema = payload.get("schema_version")
        payload, migrations = _migrate_payload(payload)
        state = payload.get("model_state_dict")
        if not isinstance(state, dict):
            raise ValueError("runtime checkpoint is missing model_state_dict")

        topology = payload.get("topology")
        fingerprint = payload.get("topology_fingerprint")
        if topology is not None:
            if not isinstance(topology, dict) or fingerprint != topology_fingerprint(topology):
                raise ValueError("runtime checkpoint topology fingerprint mismatch")
            restore_topology(model, topology)
        # Preserve strict compatibility while allowing one explicit additive
        # migration: legacy checkpoints predate the cortical-memory gate.
        state, model_state_migrations = _migrate_allowlisted_model_state_additions(
            model, state
        )
        # Validate before load_state_dict: PyTorch may copy compatible tensors
        # before reporting a later shape/key mismatch.
        validate_state_dict_compatibility(model, state)
        model.load_state_dict(state, strict=strict)

        optimizer_restored = 0
        optimizer_status = "not_requested"
        if optimizer is not None:
            if _optimizer_matches_model(model, optimizer):
                optimizer_restored = _restore_named_optimizer_state(
                    model, optimizer, payload.get("optimizer_state_by_name", {})
                )
                optimizer_status = "restored"
            else:
                optimizer_status = "skipped_stale_parameter_references"
        session_data = payload.get("session")
        restored_session = None
        if isinstance(session_data, dict):
            required = {
                "session_id", "created_at", "last_activity_at", "turn_count",
                "previous_sensory_state", "previous_prediction", "ssm_state",
                "text_context", "cortex_state",
            }
            if set(session_data) != required:
                raise ValueError("malformed runtime checkpoint session payload")
            restored_session = BrainSessionState(
                session_id=session_data["session_id"],
                created_at=datetime.fromisoformat(session_data["created_at"]),
                last_activity_at=datetime.fromisoformat(session_data["last_activity_at"]),
                turn_count=int(session_data["turn_count"]),
                previous_sensory_state=_decode(session_data["previous_sensory_state"], target),
                previous_prediction=_decode(session_data["previous_prediction"], target),
                ssm_state=_decode(session_data["ssm_state"], target),
                text_context=_decode(session_data["text_context"], target),
                cortex_state=_decode(session_data["cortex_state"], target),
            )

        if restore_rng:
            torch.set_rng_state(payload["torch_rng_state"].cpu())
            random.setstate(_decode(payload["python_rng_state"], torch.device("cpu")))
            if torch.cuda.is_available() and "cuda_rng_states" in payload:
                states = payload["cuda_rng_states"]
                if len(states) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([state.cpu() for state in states])

        return {
            "schema_version": SCHEMA_VERSION,
            "source_schema_version": original_schema,
            "migrations_applied": migrations,
            "topology_fingerprint": fingerprint,
            "topology_restored": topology is not None,
            "model_state_migrations": model_state_migrations,
            "metadata": payload.get("metadata", {}),
            "saved_at": payload.get("saved_at"),
            "session": restored_session,
            "optimizer_parameters_restored": optimizer_restored,
            "optimizer_status": optimizer_status,
            "rng_restored": bool(restore_rng),
        }
