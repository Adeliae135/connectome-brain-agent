import json

import pytest
import torch

from core.brain_state import (
    BRAIN_STATE_SCHEMA_VERSION,
    BrainStateCompatibilityError,
    BrainStateIntegrityError,
    BrainStateManager,
    BrainStateSnapshot,
)


def make_snapshot(step=42):
    return BrainStateSnapshot(
        sections={
            "neurons": {
                "voltage_mV": torch.tensor([-65.0, -52.5]),
                "refractory_ms": torch.tensor([0.0, 1.5]),
            },
            "synapses": {
                "weights": torch.tensor([0.1, 0.8]),
                "pre_trace": torch.tensor([0.0, 0.25]),
            },
            "memory": {"items": ["first experience", "second experience"]},
            "rng": {"seed": 1234, "counter": 7},
        },
        logical_step=step,
        model_version="test-brain-v1",
        metadata={"backend_at_save": "mps", "precision": "float32"},
    )


def test_snapshot_normalizes_tensors_to_cpu():
    snapshot = make_snapshot()
    assert snapshot.sections["neurons"]["voltage_mV"].device.type == "cpu"
    assert snapshot.logical_step == 42


def test_snapshot_rejects_backend_objects_and_non_string_keys():
    with pytest.raises(TypeError, match="unsupported state value"):
        BrainStateSnapshot(sections={"runtime": object()})
    with pytest.raises(TypeError, match="mapping keys must be strings"):
        BrainStateSnapshot(sections={"state": {1: "invalid"}})


def test_snapshot_rejects_non_finite_manifest_metadata():
    with pytest.raises(ValueError, match="finite"):
        BrainStateSnapshot(sections={"neurons": {}}, metadata={"loss": float("nan")})


def test_snapshot_requires_non_negative_logical_step():
    with pytest.raises(ValueError, match="non-negative"):
        BrainStateSnapshot(sections={"neurons": {}}, logical_step=-1)


def test_save_and_restore_portable_state(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    original = make_snapshot()
    manifest = manager.save(original)

    assert manifest.schema_version == BRAIN_STATE_SCHEMA_VERSION
    assert manifest.logical_step == 42
    assert set(manifest.section_names) == {"neurons", "synapses", "memory", "rng"}
    assert manager.verify().payload_sha256 == manifest.payload_sha256

    restored = manager.load(map_location="cpu")
    assert restored.logical_step == original.logical_step
    assert restored.model_version == original.model_version
    assert restored.metadata == original.metadata
    assert torch.equal(
        restored.sections["neurons"]["voltage_mV"],
        original.sections["neurons"]["voltage_mV"],
    )
    assert restored.sections["memory"]["items"] == ["first experience", "second experience"]


def test_save_replaces_manifest_after_new_payload_is_written(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    first = manager.save(make_snapshot(step=10))
    second = manager.save(make_snapshot(step=20))

    assert manager.read_manifest().logical_step == 20
    assert (tmp_path / "brain" / first.payload_file).is_file()
    assert (tmp_path / "brain" / second.payload_file).is_file()
    assert manager.load().logical_step == 20


def test_corrupted_payload_is_rejected(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    manifest = manager.save(make_snapshot())
    payload = tmp_path / "brain" / manifest.payload_file
    payload.write_bytes(payload.read_bytes() + b"corruption")

    with pytest.raises(BrainStateIntegrityError, match="size"):
        manager.load()


def test_missing_payload_is_rejected(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    manifest = manager.save(make_snapshot())
    (tmp_path / "brain" / manifest.payload_file).unlink()

    with pytest.raises(BrainStateIntegrityError, match="missing"):
        manager.verify()


def test_unsupported_schema_version_is_rejected(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    manager.save(make_snapshot())
    manifest_path = tmp_path / "brain" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = BRAIN_STATE_SCHEMA_VERSION + 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(BrainStateCompatibilityError, match="not supported"):
        manager.load()


def test_manifest_rejects_payload_path_traversal(tmp_path):
    manager = BrainStateManager(tmp_path / "brain")
    manager.save(make_snapshot())
    manifest_path = tmp_path / "brain" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payload_file"] = "../outside.pt"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(BrainStateIntegrityError, match="local filename"):
        manager.verify()


def test_missing_checkpoint_reports_clear_error(tmp_path):
    manager = BrainStateManager(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="No brain-state checkpoint"):
        manager.load()



@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.tensor([float("nan")]),
        torch.tensor([float("inf")]),
        torch.tensor([float("-inf")]),
    ],
)
def test_snapshot_rejects_non_finite_tensor_state(bad_tensor):
    with pytest.raises(ValueError, match="tensor values must be finite"):
        BrainStateSnapshot(sections={"neurons": {"voltage_mV": bad_tensor}})
