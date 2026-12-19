from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Mapping

import pytest
import torch

from core.brain_state import BrainStateManager
from core.coordinated_runtime_checkpoint import (
    load_coordinated_runtime_checkpoint,
    save_coordinated_runtime_checkpoint,
)


@dataclass
class FakeRuntimeState:
    value: torch.Tensor
    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> Mapping[str, Any]:
        return {
            "fake": {
                "value": self.value,
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
            }
        }

    @classmethod
    def from_sections(cls, sections, *, device="cpu"):
        values = sections["fake"]
        return cls(
            value=values["value"].to(device=device),
            logical_step=values["logical_step"],
            config_fingerprint=values["config_fingerprint"],
        )


@dataclass
class FakeParticipant:
    checkpoint_name: str
    state: FakeRuntimeState

    def capture_runtime_state(self):
        return self.state


def participant(name, step=7, value=1.0):
    return FakeParticipant(
        name,
        FakeRuntimeState(torch.tensor([value]), step, f"fingerprint-{name}"),
    )


def test_coordinated_checkpoint_round_trip(tmp_path):
    manager = BrainStateManager(tmp_path / "coordinated")
    participants = [participant("neurons", value=2.0), participant("synapses", value=3.0)]

    manifest = save_coordinated_runtime_checkpoint(
        manager,
        participants,
        quiesce=nullcontext(),
        model_version="brain-v1",
    )
    restored = load_coordinated_runtime_checkpoint(
        manager,
        {"neurons": FakeRuntimeState, "synapses": FakeRuntimeState},
        expected_model_version="brain-v1",
    )

    assert manifest.logical_step == 7
    assert restored.logical_step == 7
    assert torch.equal(restored.participants["neurons"].value, torch.tensor([2.0]))
    assert torch.equal(restored.participants["synapses"].value, torch.tensor([3.0]))


def test_save_rejects_participants_at_different_steps_without_replacing_checkpoint(tmp_path):
    manager = BrainStateManager(tmp_path / "coordinated")
    original = [participant("neurons", step=7)]
    first_manifest = save_coordinated_runtime_checkpoint(
        manager, original, quiesce=nullcontext(), model_version="brain-v1"
    )

    with pytest.raises(ValueError, match="one logical step"):
        save_coordinated_runtime_checkpoint(
            manager,
            [participant("neurons", step=8), participant("synapses", step=7)],
            quiesce=nullcontext(),
            model_version="brain-v1",
        )

    assert manager.read_manifest() == first_manifest


def test_save_rejects_duplicate_participant_names(tmp_path):
    manager = BrainStateManager(tmp_path / "coordinated")
    with pytest.raises(ValueError, match="duplicate"):
        save_coordinated_runtime_checkpoint(
            manager,
            [participant("neurons"), participant("neurons")],
            quiesce=nullcontext(),
            model_version="brain-v1",
        )


def test_load_stages_all_participants_and_rejects_missing_type(tmp_path):
    manager = BrainStateManager(tmp_path / "coordinated")
    save_coordinated_runtime_checkpoint(
        manager,
        [participant("neurons"), participant("synapses")],
        quiesce=nullcontext(),
        model_version="brain-v1",
    )

    with pytest.raises(ValueError, match="participant set"):
        load_coordinated_runtime_checkpoint(
            manager, {"neurons": FakeRuntimeState}, expected_model_version="brain-v1"
        )


def test_load_rejects_wrong_participant_fingerprint(tmp_path):
    manager = BrainStateManager(tmp_path / "coordinated")
    save_coordinated_runtime_checkpoint(
        manager, [participant("neurons")], quiesce=nullcontext(), model_version="brain-v1"
    )

    class WrongFingerprintState(FakeRuntimeState):
        @classmethod
        def from_sections(cls, sections, *, device="cpu"):
            state = super().from_sections(sections, device=device)
            state.config_fingerprint = "wrong"
            return state

    WrongFingerprintState.__name__ = "FakeRuntimeState"

    with pytest.raises(ValueError, match="fingerprint"):
        load_coordinated_runtime_checkpoint(
            manager, {"neurons": WrongFingerprintState}, expected_model_version="brain-v1"
        )
