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
    assert report["schema_version"] == 1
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
