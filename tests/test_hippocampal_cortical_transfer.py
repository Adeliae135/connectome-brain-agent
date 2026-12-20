import pytest
import torch
from torch import nn

from evolution.hippocampal_cortical_transfer import (
    CorticalTransferExample,
    HippocampalCorticalTransferRunner,
)


def test_transfer_trains_encoder_toward_hippocampal_targets():
    torch.manual_seed(7)
    encoder = nn.Linear(4, 4, bias=False)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.2)
    inputs = torch.randn(16, 4)
    teacher = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        targets = teacher(inputs)
    example = CorticalTransferExample(inputs, targets, "synthetic-replay")
    report = HippocampalCorticalTransferRunner(loss="mse").consolidate(
        encoder, optimizer, [example], epochs=20
    )
    assert report.example_count == 1
    assert report.optimizer_steps == 20
    assert report.final_loss < report.initial_loss
    assert report.provenance == ("synthetic-replay",)


def test_transfer_rejects_non_finite_teacher_targets():
    with pytest.raises(ValueError, match="finite"):
        CorticalTransferExample(
            torch.ones(2, 3), torch.full((2, 3), float("nan")), "bad-target"
        )


def test_transfer_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shapes must match"):
        CorticalTransferExample(torch.ones(2, 3), torch.ones(2, 4), "shape")


def test_transfer_requires_examples():
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="at least one"):
        HippocampalCorticalTransferRunner().consolidate(encoder, optimizer, [])


def test_transfer_does_not_mutate_teacher_target():
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    inputs = torch.randn(2, 3)
    target = torch.randn(2, 3)
    original = target.clone()
    example = CorticalTransferExample(inputs, target, "teacher")
    HippocampalCorticalTransferRunner().consolidate(
        encoder, optimizer, [example], epochs=2
    )
    assert torch.equal(target, original)


def test_transfer_restores_parameters_if_optimizer_creates_non_finite_values():
    torch.manual_seed(29)
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=float("inf"))
    inputs = torch.randn(4, 3)
    targets = torch.randn(4, 3)
    original = [parameter.detach().clone() for parameter in encoder.parameters()]
    example = CorticalTransferExample(inputs, targets, "integrity-test")

    with pytest.raises(FloatingPointError, match="previous finite parameters were restored"):
        HippocampalCorticalTransferRunner(loss="mse").consolidate(
            encoder, optimizer, [example], epochs=1
        )

    assert all(
        torch.equal(before, after.detach())
        for before, after in zip(original, encoder.parameters())
    )


def test_transfer_preserves_encoder_evaluation_mode():
    encoder = nn.Linear(3, 3)
    encoder.eval()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.01)
    example = CorticalTransferExample(
        torch.randn(2, 3), torch.randn(2, 3), "eval-mode",
    )
    HippocampalCorticalTransferRunner().consolidate(
        encoder, optimizer, [example], epochs=1
    )
    assert not encoder.training
