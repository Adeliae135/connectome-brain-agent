"""Model-neutral checkpoint helpers for resumable neural runtime state.

Neuron/population implementations own their state schemas and compatibility
checks. This module standardizes persistence through BrainStateManager.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, TypeVar

import torch

from core.brain_state import BrainStateManager, BrainStateManifest, BrainStateSnapshot


class PortableRuntimeState(Protocol):
    """Structural contract shared by model-specific runtime state objects."""

    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> Mapping[str, Any]:
        """Export model-specific tensors and metadata as portable sections."""


RuntimeStateT = TypeVar("RuntimeStateT", bound=PortableRuntimeState)


def save_runtime_state(
    manager: BrainStateManager,
    state: PortableRuntimeState,
    *,
    model_version: str,
    metadata: Mapping[str, Any] | None = None,
) -> BrainStateManifest:
    """Persist any state implementing PortableRuntimeState.

    The generic layer validates envelope metadata; each model-specific state
    remains responsible for validating its tensors and configuration.
    """
    logical_step = state.logical_step
    if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
        raise ValueError("runtime state logical_step must be a non-negative integer")
    fingerprint = state.config_fingerprint
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("runtime state config_fingerprint must be a non-empty string")
    sections = state.to_sections()
    if not isinstance(sections, Mapping) or not sections:
        raise ValueError("runtime state must export a non-empty section mapping")

    combined_metadata = dict(metadata or {})
    combined_metadata["runtime_state"] = {
        "config_fingerprint": fingerprint,
        "state_type": type(state).__name__,
    }
    snapshot = BrainStateSnapshot(
        sections=sections,
        logical_step=logical_step,
        model_version=model_version,
        metadata=combined_metadata,
    )
    return manager.save(snapshot)


def load_runtime_state(
    manager: BrainStateManager,
    state_type: type[RuntimeStateT],
    *,
    expected_model_version: str | None = None,
    map_location: str | torch.device = "cpu",
    restore_kwargs: Mapping[str, Any] | None = None,
) -> RuntimeStateT:
    """Load a snapshot and delegate device/config restoration to its state type."""
    snapshot = manager.load(map_location=map_location)
    if expected_model_version is not None and snapshot.model_version != expected_model_version:
        raise ValueError(
            "checkpoint model_version does not match requested model: "
            f"{snapshot.model_version!r} != {expected_model_version!r}"
        )
    runtime_metadata = snapshot.metadata.get("runtime_state")
    if not isinstance(runtime_metadata, Mapping):
        raise ValueError("checkpoint is missing runtime-state envelope metadata")
    fingerprint = runtime_metadata.get("config_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("checkpoint runtime-state fingerprint is invalid")

    state = state_type.from_sections(snapshot.sections, **dict(restore_kwargs or {}))
    if state.logical_step != snapshot.logical_step:
        raise ValueError("restored runtime state logical_step does not match checkpoint")
    if state.config_fingerprint != fingerprint:
        raise ValueError("restored runtime state fingerprint does not match checkpoint")
    return state
