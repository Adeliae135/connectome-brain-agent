"""Consistent multi-subsystem runtime checkpoints.

Callers provide a quiescence context that pauses all participating subsystems.
Every participant is captured at the same logical step, then committed as one
BrainStateSnapshot. Restore is staged into new state objects and returned only
after every participant has validated successfully.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, TypeVar

import torch

from core.brain_state import BrainStateManager, BrainStateManifest, BrainStateSnapshot


class CheckpointableRuntimeState(Protocol):
    """Portable state contract required from each participant."""

    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> Mapping[str, Any]:
        """Export portable state sections."""

    @classmethod
    def from_sections(
        cls, sections: Mapping[str, Any], **kwargs: Any
    ) -> "CheckpointableRuntimeState":
        """Build a new state object without mutating a live subsystem."""


StateT = TypeVar("StateT", bound=CheckpointableRuntimeState)


class RuntimeCheckpointParticipant(Protocol):
    """A named subsystem that can capture its current portable state."""

    checkpoint_name: str

    def capture_runtime_state(self) -> CheckpointableRuntimeState:
        """Return an immutable-in-practice snapshot of the subsystem state."""


@dataclass(frozen=True)
class CoordinatedRuntimeState:
    """Fully restored participant states, ready for an application-level swap."""

    logical_step: int
    participants: Mapping[str, CheckpointableRuntimeState]


def save_coordinated_runtime_checkpoint(
    manager: BrainStateManager,
    participants: list[RuntimeCheckpointParticipant] | tuple[RuntimeCheckpointParticipant, ...],
    *,
    quiesce: AbstractContextManager[Any],
    model_version: str,
    metadata: Mapping[str, Any] | None = None,
) -> BrainStateManifest:
    """Capture participants under caller-provided quiescence and commit once.

    The context manager must prevent all registered participants from advancing
    while capture occurs. This function deliberately does not invent a global
    lock or assume that pausing one runtime also pauses its dependencies.
    """
    if not participants:
        raise ValueError("at least one checkpoint participant is required")

    with quiesce:
        captured: dict[str, CheckpointableRuntimeState] = {}
        captured_sections: dict[str, dict[str, Any]] = {}
        for participant in participants:
            name = participant.checkpoint_name
            if not isinstance(name, str) or not name or "/" in name or "\\" in name:
                raise ValueError("participant checkpoint_name must be a non-empty local name")
            if name in captured:
                raise ValueError(f"duplicate checkpoint participant name: {name!r}")
            state = participant.capture_runtime_state()
            step = state.logical_step
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError(f"participant {name!r} has an invalid logical_step")
            fingerprint = state.config_fingerprint
            if not isinstance(fingerprint, str) or not fingerprint:
                raise ValueError(f"participant {name!r} has an invalid config_fingerprint")
            sections = state.to_sections()
            if not isinstance(sections, Mapping) or not sections:
                raise ValueError(f"participant {name!r} exported no state sections")
            captured[name] = state
            captured_sections[name] = dict(sections)

        steps = {state.logical_step for state in captured.values()}
        if len(steps) != 1:
            detail = {name: state.logical_step for name, state in captured.items()}
            raise ValueError(f"checkpoint participants are not at one logical step: {detail}")

        participant_sections = {
            name: sections for name, sections in captured_sections.items()
        }
        descriptors = {
            name: {
                "state_type": type(state).__name__,
                "config_fingerprint": state.config_fingerprint,
            }
            for name, state in captured.items()
        }
        combined_metadata = dict(metadata or {})
        if "coordinated_runtime" in combined_metadata:
            raise ValueError("metadata key 'coordinated_runtime' is reserved")
        logical_step = next(iter(steps))
        combined_metadata["coordinated_runtime"] = {
            "logical_step": logical_step,
            "participants": descriptors,
        }
        snapshot = BrainStateSnapshot(
            sections={"runtime_participants": participant_sections},
            logical_step=logical_step,
            model_version=model_version,
            metadata=combined_metadata,
        )
        return manager.save(snapshot)


def load_coordinated_runtime_checkpoint(
    manager: BrainStateManager,
    participant_types: Mapping[str, type[StateT]],
    *,
    expected_model_version: str | None = None,
    map_location: str | torch.device = "cpu",
    restore_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> CoordinatedRuntimeState:
    """Stage every participant restore and return only after all validate.

    No live participant is mutated. The caller can atomically install the
    returned state set at its own quiescent boundary.
    """
    if not participant_types:
        raise ValueError("at least one participant state type is required")
    snapshot = manager.load(map_location=map_location)
    if expected_model_version is not None and snapshot.model_version != expected_model_version:
        raise ValueError(
            "checkpoint model_version does not match requested model: "
            f"{snapshot.model_version!r} != {expected_model_version!r}"
        )

    envelope = snapshot.metadata.get("coordinated_runtime")
    if not isinstance(envelope, Mapping):
        raise ValueError("checkpoint is missing coordinated-runtime metadata")
    if envelope.get("logical_step") != snapshot.logical_step:
        raise ValueError("coordinated checkpoint logical step does not match manifest")
    descriptors = envelope.get("participants")
    if not isinstance(descriptors, Mapping):
        raise ValueError("coordinated checkpoint participant metadata is invalid")

    expected_names = set(participant_types)
    stored_names = set(descriptors)
    if expected_names != stored_names:
        raise ValueError(
            "checkpoint participant set does not match requested types: "
            f"stored={sorted(stored_names)}, requested={sorted(expected_names)}"
        )

    root = snapshot.sections.get("runtime_participants")
    if not isinstance(root, Mapping) or set(root) != expected_names:
        raise ValueError("checkpoint participant sections do not match metadata")

    staged: dict[str, CheckpointableRuntimeState] = {}
    kwargs_by_name = restore_kwargs or {}
    for name, state_type in participant_types.items():
        descriptor = descriptors[name]
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"participant {name!r} metadata is invalid")
        if descriptor.get("state_type") != state_type.__name__:
            raise ValueError(f"participant {name!r} state type does not match checkpoint")
        fingerprint = descriptor.get("config_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(f"participant {name!r} fingerprint is invalid")

        state = state_type.from_sections(
            root[name], **dict(kwargs_by_name.get(name, {}))
        )
        if state.logical_step != snapshot.logical_step:
            raise ValueError(f"restored participant {name!r} has a mismatched logical_step")
        if state.config_fingerprint != fingerprint:
            raise ValueError(f"restored participant {name!r} fingerprint does not match checkpoint")
        staged[name] = state

    return CoordinatedRuntimeState(
        logical_step=snapshot.logical_step,
        participants=staged,
    )
