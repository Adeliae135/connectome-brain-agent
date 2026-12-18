"""Cross-platform PyTorch runtime and portable checkpoint utilities.

The module intentionally keeps device selection and checkpoint metadata outside
model definitions so the same model code can run on CUDA, Apple MPS, and CPU.
"""
from __future__ import annotations

import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class RuntimeInfo:
    """Reproducibility metadata for the active runtime."""

    device: str
    backend: str
    os: str
    architecture: str
    python_version: str
    torch_version: str
    cuda_available: bool
    mps_available: bool
    deterministic_algorithms: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def available_accelerators() -> dict[str, bool]:
    """Return runtime availability; this does not imply every op is supported."""
    return {
        "cuda": bool(torch.cuda.is_available()),
        "mps": _mps_available(),
        "cpu": True,
    }


def select_device(
    requested: str | torch.device | None = None,
    *,
    allow_fallback: bool = False,
) -> torch.device:
    """Select a supported device.

    Automatic priority is CUDA -> MPS -> CPU. An explicitly requested but
    unavailable accelerator raises by default to avoid silently changing
    experiment conditions. Set allow_fallback=True to fall back to CPU.
    """
    availability = available_accelerators()
    if requested is None or str(requested).lower() == "auto":
        if availability["cuda"]:
            return torch.device("cuda")
        if availability["mps"]:
            return torch.device("mps")
        return torch.device("cpu")

    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Unsupported device request: {requested!r}") from exc

    if device.type not in availability:
        raise ValueError(
            f"Unsupported device type {device.type!r}; expected cuda, mps, or cpu"
        )
    if device.type == "cuda":
        if not availability["cuda"]:
            if allow_fallback:
                return torch.device("cpu")
            raise RuntimeError("CUDA was requested but is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} is unavailable "
                f"(device count: {torch.cuda.device_count()})"
            )
    elif device.type == "mps" and not availability["mps"]:
        if allow_fallback:
            return torch.device("cpu")
        raise RuntimeError("MPS was requested but is not available")
    elif device.type == "cpu" and device.index is not None:
        raise ValueError("CPU device must not include an index")
    return device


def runtime_info(device: str | torch.device | None = None) -> RuntimeInfo:
    """Capture platform and accelerator metadata for experiment reports."""
    selected = select_device(device)
    availability = available_accelerators()
    if selected.type == "cuda":
        backend = "cuda"
    elif selected.type == "mps":
        backend = "mps"
    else:
        backend = "cpu"
    return RuntimeInfo(
        device=str(selected),
        backend=backend,
        os=platform.system(),
        architecture=platform.machine(),
        python_version=platform.python_version(),
        torch_version=str(torch.__version__),
        cuda_available=availability["cuda"],
        mps_available=availability["mps"],
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
    )


def _json_safe_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    # Round-trip through JSON both validates the contract and prevents storing
    # arbitrary Python objects in a checkpoint metadata field.
    try:
        return json.loads(json.dumps(dict(metadata), sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise TypeError("checkpoint metadata must contain JSON-serializable values") from exc


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a portable state_dict checkpoint."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "metadata": _json_safe_metadata(metadata),
        "runtime": runtime_info(next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu").to_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{target.name}.", suffix=".tmp",
            dir=target.parent, delete=False
        ) as handle:
            temp_path = Path(handle.name)
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(target)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return target


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load state_dict tensors onto the requested device.

    Uses weights_only=True so loading does not execute arbitrary pickle globals.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        payload = torch.load(source, map_location=map_location, weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch version lacks safe weights_only checkpoint loading; "
            "upgrade to PyTorch >= 2.3."
        ) from exc
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("Unsupported or malformed checkpoint format")
    state = payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing model_state_dict")
    model.load_state_dict(state, strict=strict)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return {
        "metadata": payload.get("metadata", {}),
        "runtime": payload.get("runtime", {}),
        "format_version": payload["format_version"],
    }
