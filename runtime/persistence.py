"""Versioned, integrity-checked persistence for model and runtime session state.

This store is intentionally separate from the legacy evolution skill library.
Only tensors and primitive containers are serialized; arbitrary Python objects
are rejected so checkpoints remain compatible with torch.load(weights_only=True).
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

SCHEMA_VERSION = 1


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


def _named_optimizer_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    result = {}
    for parameter, state in optimizer.state.items():
        name = names.get(id(parameter))
        if name is not None:
            result[name] = _encode(state)
    return result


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
                # PyTorch Adam-family optimizers keep the scalar step counter on CPU
                # unless capturable/fused execution is explicitly configured.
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
    """Save and restore model weights, optimizer moments, session and RNG state."""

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
                json.dumps(dict(metadata or {}), sort_keys=True, ensure_ascii=False)
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("checkpoint metadata must be JSON-serializable") from exc

        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "model_state_dict": model.state_dict(),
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
        # Load storage on CPU for backend-neutral deserialization; load_state_dict
        # copies model tensors to the model device and session tensors use target.
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported or malformed runtime checkpoint schema")
        expected = payload.get("integrity_sha256")
        if not isinstance(expected, str) or _payload_digest(payload) != expected:
            raise ValueError("runtime checkpoint integrity verification failed")

        state = payload["model_state_dict"]
        model.load_state_dict(state, strict=strict)
        optimizer_restored = 0
        if optimizer is not None:
            optimizer_restored = _restore_named_optimizer_state(
                model, optimizer, payload.get("optimizer_state_by_name", {})
            )

        session_data = payload.get("session")
        restored_session = None
        if isinstance(session_data, dict):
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
            "metadata": payload.get("metadata", {}),
            "saved_at": payload.get("saved_at"),
            "session": restored_session,
            "optimizer_parameters_restored": optimizer_restored,
            "rng_restored": bool(restore_rng),
        }
