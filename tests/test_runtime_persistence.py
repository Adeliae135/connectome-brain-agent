import torch
from torch import nn
import pytest

from runtime import BrainSessionState
from runtime.persistence import RuntimeCheckpointStore


def test_round_trip_model_session_optimizer_and_metadata(tmp_path):
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4, 3)
    model(x).square().mean().backward()
    optimizer.step()

    session = BrainSessionState(session_id="session-123")
    session.turn_count = 7
    session.previous_sensory_state = {"vision": torch.randn(2, 3), "labels": [1, 2]}
    session.ssm_state = (torch.randn(1, 5), {"step": 9})
    session.cortex_state = {"memory": torch.randn(2, 5)}
    session.text_context = torch.randn(1, 5)

    store = RuntimeCheckpointStore(tmp_path / "nested" / "runtime.pt")
    store.save(
        model, session=session, optimizer=optimizer,
        metadata={"data_mode": "synthetic_demo", "seed": 11},
    )

    restored_model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    report = store.load(restored_model, optimizer=restored_optimizer, map_location="cpu")

    assert torch.allclose(model(x), restored_model(x))
    assert report["metadata"] == {"data_mode": "synthetic_demo", "seed": 11}
    assert report["schema_version"] == 2
    assert report["source_schema_version"] == 2
    assert report["migrations_applied"] == []
    assert report["optimizer_parameters_restored"] == len(list(model.parameters()))
    restored = report["session"]
    assert restored.session_id == session.session_id
    assert restored.turn_count == 7
    assert torch.equal(restored.previous_sensory_state["vision"], session.previous_sensory_state["vision"])
    assert restored.previous_sensory_state["labels"] == [1, 2]
    assert isinstance(restored.ssm_state, tuple)
    assert torch.equal(restored.ssm_state[0], session.ssm_state[0])
    assert torch.equal(restored.cortex_state["memory"], session.cortex_state["memory"])


def test_rejects_non_json_metadata_and_unsupported_session_values(tmp_path):
    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    model = nn.Linear(2, 2)
    with pytest.raises(TypeError, match="JSON-serializable"):
        store.save(model, metadata={"bad": object()})
    session = BrainSessionState()
    session.text_context = object()
    with pytest.raises(TypeError, match="unsupported checkpoint value"):
        store.save(model, session=session)


def test_detects_checkpoint_payload_tampering(tmp_path):
    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    model = nn.Linear(2, 2)
    store.save(model)
    payload = torch.load(store.path, map_location="cpu", weights_only=True)
    payload["metadata"]["tampered"] = True
    torch.save(payload, store.path)

    with pytest.raises(ValueError, match="integrity"):
        store.load(nn.Linear(2, 2))


def test_rejects_unknown_schema_version(tmp_path):
    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    model = nn.Linear(2, 2)
    store.save(model)
    payload = torch.load(store.path, map_location="cpu", weights_only=True)
    payload["schema_version"] = 999
    payload["integrity_sha256"] = "irrelevant"
    torch.save(payload, store.path)

    with pytest.raises(ValueError, match="schema"):
        store.load(nn.Linear(2, 2))


class _DynamicBrain(nn.Module):
    def __init__(self):
        super().__init__()
        from core.brain_model import HemisphericDualCortex

        self.cortex = HemisphericDualCortex(
            hidden_dim=8,
            num_experts=4,
            hcp_adj=torch.zeros(4, 4),
            h01_mask=torch.eye(8),
            top_k=1,
        )
        self.readout = nn.Linear(8, 3)


def _grow_left_hemisphere(model):
    from types import SimpleNamespace
    from evolution.neurogenesis import StructuralPlasticityManager

    wrapper = SimpleNamespace(
        experts=model.cortex.left_experts,
        router=model.cortex.left_router,
    )
    manager = StructuralPlasticityManager(max_experts=8, min_experts=1)
    assert manager.maybe_grow_expert(wrapper, recent_surprise=1.0)


def test_dynamic_cortical_topology_is_reconstructed_before_weights(tmp_path):
    torch.manual_seed(31)
    source = _DynamicBrain().eval()
    _grow_left_hemisphere(source)
    source_state = {
        name: value.detach().clone()
        for name, value in source.state_dict().items()
    }
    store = RuntimeCheckpointStore(tmp_path / "dynamic.pt")
    store.save(source)

    restored = _DynamicBrain().eval()
    assert len(restored.cortex.left_experts) == 2
    report = store.load(restored)

    assert len(restored.cortex.left_experts) == 3
    assert len(restored.cortex.right_experts) == 2
    assert report["topology_restored"] is True
    assert report["topology_fingerprint"]
    for name, expected in source_state.items():
        assert torch.equal(restored.state_dict()[name], expected)


def test_legacy_schema_v1_checkpoint_migrates_without_topology_guessing(tmp_path):
    from runtime.persistence import _payload_digest

    store = RuntimeCheckpointStore(tmp_path / "legacy-v1.pt")
    source = nn.Linear(3, 2)
    store.save(source)
    payload = torch.load(store.path, map_location="cpu", weights_only=True)
    payload["schema_version"] = 1
    payload.pop("topology")
    payload.pop("topology_fingerprint")
    payload["integrity_sha256"] = _payload_digest(payload)
    torch.save(payload, store.path)

    restored = nn.Linear(3, 2)
    report = store.load(restored)
    assert report["source_schema_version"] == 1
    assert report["schema_version"] == 2
    assert report["migrations_applied"] == ["1->2"]
    assert report["topology_restored"] is False
    for name, expected in source.state_dict().items():
        assert torch.equal(restored.state_dict()[name], expected)


def test_rejects_topology_fingerprint_mismatch_before_reconstruction(tmp_path):
    from runtime.persistence import _payload_digest

    source = _DynamicBrain()
    store = RuntimeCheckpointStore(tmp_path / "bad-topology.pt")
    store.save(source)
    payload = torch.load(store.path, map_location="cpu", weights_only=True)
    payload["topology"]["hemispheres"]["left"]["experts"] = 7
    payload["integrity_sha256"] = _payload_digest(payload)
    torch.save(payload, store.path)

    restored = _DynamicBrain()
    before = len(restored.cortex.left_experts)
    with pytest.raises(ValueError, match="topology fingerprint"):
        store.load(restored)
    assert len(restored.cortex.left_experts) == before
