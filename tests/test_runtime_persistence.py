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



def test_save_rejects_non_finite_model_state_without_replacing_checkpoint(tmp_path):
    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    model = nn.Linear(2, 2)
    store.save(model)
    original_checkpoint = store.path.read_bytes()

    with torch.no_grad():
        model.weight[0, 0] = float("nan")

    with pytest.raises(ValueError, match="model_state_dict.weight.*non-finite"):
        store.save(model)

    assert store.path.read_bytes() == original_checkpoint


def test_save_rejects_non_finite_optimizer_and_session_state(tmp_path):
    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.state[model.weight]["exp_avg"] = torch.full_like(model.weight, float("inf"))

    with pytest.raises(ValueError, match="optimizer_state_by_name.*non-finite"):
        store.save(model, optimizer=optimizer)

    optimizer.state.clear()
    session = BrainSessionState()
    session.previous_prediction = torch.tensor([float("nan")])

    with pytest.raises(ValueError, match="session.previous_prediction.*non-finite"):
        store.save(model, session=session)


def test_load_rejects_rechecksummed_non_finite_weights_before_model_mutation(tmp_path):
    from runtime.persistence import _payload_digest

    store = RuntimeCheckpointStore(tmp_path / "runtime.pt")
    source = nn.Linear(2, 2)
    store.save(source)

    payload = torch.load(store.path, map_location="cpu", weights_only=True)
    payload["model_state_dict"]["weight"][0, 0] = float("nan")
    payload["integrity_sha256"] = _payload_digest(payload)
    torch.save(payload, store.path)

    target = nn.Linear(2, 2)
    before = {name: tensor.detach().clone() for name, tensor in target.state_dict().items()}
    with pytest.raises(ValueError, match="model_state_dict.weight.*non-finite"):
        store.load(target)

    for name, expected in before.items():
        assert torch.equal(target.state_dict()[name], expected)


def test_round_trip_tensor_runtime_state_with_integer_optimizer_keys(tmp_path):
    model = nn.Linear(2, 2)
    store = RuntimeCheckpointStore(tmp_path / "runtime-state.pt")
    runtime_state = {
        "predictor": {
            "weights": {"layer.weight": torch.tensor([[1.0, 2.0]])},
            "optimizer": {
                "state": {0: {"step": torch.tensor(3), "exp_avg": torch.tensor([0.1, 0.2])}},
                "param_groups": [{"params": [0], "lr": 1e-3}],
            },
            "sequence": (1, "pending-cleared-on-restore"),
        }
    }
    store.save(model, runtime_state=runtime_state)
    restored = store.load(nn.Linear(2, 2), map_location="cpu")["runtime_state"]

    assert torch.equal(
        restored["predictor"]["weights"]["layer.weight"],
        runtime_state["predictor"]["weights"]["layer.weight"],
    )
    assert torch.equal(
        restored["predictor"]["optimizer"]["state"][0]["exp_avg"],
        runtime_state["predictor"]["optimizer"]["state"][0]["exp_avg"],
    )
    assert restored["predictor"]["sequence"] == runtime_state["predictor"]["sequence"]
