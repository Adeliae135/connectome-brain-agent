import pytest
import torch
from torch import nn

from core.runtime import (
    available_accelerators,
    load_checkpoint,
    runtime_info,
    save_checkpoint,
    select_device,
)


def test_auto_device_selects_available_backend():
    selected = select_device()
    availability = available_accelerators()
    expected = "cuda" if availability["cuda"] else ("mps" if availability["mps"] else "cpu")
    assert selected.type == expected


def test_explicit_cpu_and_runtime_metadata():
    assert select_device("cpu") == torch.device("cpu")
    info = runtime_info("cpu")
    assert info.backend == "cpu"
    assert info.device == "cpu"
    assert info.os
    assert info.architecture
    assert info.torch_version


def test_unavailable_accelerator_requires_explicit_fallback(monkeypatch):
    monkeypatch.setattr("core.runtime.available_accelerators", lambda: {
        "cuda": False, "mps": False, "cpu": True
    })
    with pytest.raises(RuntimeError, match="CUDA"):
        select_device("cuda")
    assert select_device("cuda", allow_fallback=True) == torch.device("cpu")


def test_invalid_device_is_rejected():
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("tpu")


def test_checkpoint_round_trip_is_portable(tmp_path):
    torch.manual_seed(7)
    source = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 2))
    optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
    x = torch.randn(3, 4)
    loss = source(x).square().mean()
    loss.backward()
    optimizer.step()
    expected = source(x).detach()

    path = save_checkpoint(
        tmp_path / "nested" / "portable.pt",
        source,
        optimizer=optimizer,
        metadata={"dataset": "synthetic-test", "seed": 7},
    )
    restored = nn.Sequential(nn.Linear(4, 8), nn.GELU(), nn.Linear(8, 2))
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    report = load_checkpoint(
        path, restored, optimizer=restored_optimizer, map_location="cpu"
    )

    assert torch.allclose(restored(x), expected)
    assert report["metadata"] == {"dataset": "synthetic-test", "seed": 7}
    assert report["format_version"] == 1


def test_checkpoint_rejects_non_json_metadata(tmp_path):
    model = nn.Linear(2, 2)
    with pytest.raises(TypeError, match="JSON-serializable"):
        save_checkpoint(tmp_path / "bad.pt", model, metadata={"bad": object()})


def test_parameterless_buffer_module_checkpoint(tmp_path):
    class BufferOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", torch.tensor([1.0, 2.0]))

    model = BufferOnly()
    path = save_checkpoint(tmp_path / "buffer-only.pt", model)
    restored = BufferOnly()
    load_checkpoint(path, restored)
    assert torch.equal(restored.state, model.state)
