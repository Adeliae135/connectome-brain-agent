import pytest
import torch
from torch import nn

from evolution.hippocampal_cortical_transfer import (
    CorticalTransferExample,
    HippocampalCorticalTransferRunner,
)


def make_models():
    live = nn.Linear(4, 4, bias=False)
    candidate = nn.Linear(4, 4, bias=False)
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.2, momentum=0.9)
    inputs = torch.randn(16, 4)
    teacher = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        targets = teacher(inputs)
    example = CorticalTransferExample(inputs, targets, "synthetic-replay")
    return live, candidate, optimizer, example


def test_transfer_trains_isolated_encoder_toward_hippocampal_targets():
    torch.manual_seed(7)
    live, encoder, optimizer, example = make_models()
    live_before = [p.detach().clone() for p in live.parameters()]
    report = HippocampalCorticalTransferRunner(loss="mse").consolidate(
        encoder, optimizer, [example], live_model=live,
        provenance="sleep-cycle:42", epochs=20,
    )
    assert report.example_count == 1
    assert report.optimizer_steps == 20
    assert report.final_loss < report.initial_loss
    assert report.provenance == ("synthetic-replay",)
    assert all(torch.equal(a, b) for a, b in zip(live_before, live.parameters()))


def test_transfer_rejects_non_finite_teacher_targets():
    with pytest.raises(ValueError, match="finite"):
        CorticalTransferExample(
            torch.ones(2, 3), torch.full((2, 3), float("nan")), "bad-target"
        )


def test_transfer_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shapes must match"):
        CorticalTransferExample(torch.ones(2, 3), torch.ones(2, 4), "shape")


def test_transfer_requires_examples():
    live = nn.Linear(3, 3)
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="at least one"):
        HippocampalCorticalTransferRunner().consolidate(
            encoder, optimizer, [], live_model=live, provenance="empty"
        )


def test_transfer_does_not_mutate_teacher_target():
    live = nn.Linear(3, 3)
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    inputs = torch.randn(2, 3)
    target = torch.randn(2, 3)
    original = target.clone()
    example = CorticalTransferExample(inputs, target, "teacher")
    HippocampalCorticalTransferRunner().consolidate(
        encoder, optimizer, [example], live_model=live,
        provenance="teacher-transfer", epochs=2,
    )
    assert torch.equal(target, original)


def test_transfer_rolls_back_parameters_and_optimizer_state_on_non_finite_update():
    torch.manual_seed(29)
    live = nn.Linear(3, 3)
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=float("inf"), momentum=0.9)
    inputs = torch.randn(4, 3)
    targets = torch.randn(4, 3)
    example = CorticalTransferExample(inputs, targets, "integrity-test")
    original = [parameter.detach().clone() for parameter in encoder.parameters()]
    original_optimizer = optimizer.state_dict()

    with pytest.raises(FloatingPointError, match="non-finite parameters"):
        HippocampalCorticalTransferRunner(loss="mse").consolidate(
            encoder, optimizer, [example], live_model=live,
            provenance="integrity-test", epochs=1,
        )

    assert all(torch.equal(before, after.detach()) for before, after in zip(original, encoder.parameters()))
    assert optimizer.state_dict()["state"] == original_optimizer["state"]


def test_transfer_preserves_encoder_evaluation_mode():
    live = nn.Linear(3, 3)
    encoder = nn.Linear(3, 3)
    encoder.eval()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.01)
    example = CorticalTransferExample(
        torch.randn(2, 3), torch.randn(2, 3), "eval-mode",
    )
    HippocampalCorticalTransferRunner().consolidate(
        encoder, optimizer, [example], live_model=live,
        provenance="eval-mode", epochs=1,
    )
    assert not encoder.training


def test_transfer_rejects_live_model_identity():
    encoder = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)
    example = CorticalTransferExample(torch.randn(2, 3), torch.randn(2, 3), "same")
    with pytest.raises(PermissionError, match="must not be the live model"):
        HippocampalCorticalTransferRunner().consolidate(
            encoder, optimizer, [example], live_model=encoder, provenance="same"
        )


def test_transfer_rejects_shared_parameter_storage():
    live = nn.Linear(3, 3)
    candidate = nn.Linear(3, 3)
    candidate.weight = nn.Parameter(live.weight.detach())
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    example = CorticalTransferExample(torch.randn(2, 3), torch.randn(2, 3), "alias")
    with pytest.raises(PermissionError, match="share parameter or buffer storage"):
        HippocampalCorticalTransferRunner().consolidate(
            candidate, optimizer, [example], live_model=live, provenance="alias"
        )


def test_transfer_rejects_shared_buffer_storage():
    class Model(nn.Module):
        def __init__(self, shared):
            super().__init__()
            self.layer = nn.Linear(3, 3)
            self.register_buffer("shared_context", shared)

        def forward(self, x):
            return self.layer(x) + self.shared_context.sum() * 0.0

    shared = torch.zeros(1)
    live, candidate = Model(shared), Model(shared)
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.1)
    example = CorticalTransferExample(torch.randn(2, 3), torch.randn(2, 3), "buffer")
    with pytest.raises(PermissionError, match="share parameter or buffer storage"):
        HippocampalCorticalTransferRunner().consolidate(
            candidate, optimizer, [example], live_model=live, provenance="buffer"
        )


def test_transfer_rejects_optimizer_parameters_outside_candidate():
    live = nn.Linear(3, 3)
    candidate = nn.Linear(3, 3)
    foreign = nn.Linear(3, 3)
    optimizer = torch.optim.SGD(
        list(candidate.parameters()) + list(foreign.parameters()), lr=0.1
    )
    example = CorticalTransferExample(torch.randn(2, 3), torch.randn(2, 3), "optimizer")
    with pytest.raises(PermissionError, match="candidate parameters only"):
        HippocampalCorticalTransferRunner().consolidate(
            candidate, optimizer, [example], live_model=live, provenance="optimizer"
        )


def test_transfer_enforces_example_and_epoch_budgets():
    live, encoder, optimizer, example = make_models()
    runner = HippocampalCorticalTransferRunner(max_examples=1, max_epochs=2)
    with pytest.raises(ValueError, match="example count exceeds"):
        runner.consolidate(
            encoder, optimizer, [example, example], live_model=live,
            provenance="budget",
        )
    with pytest.raises(ValueError, match="epochs must be between"):
        runner.consolidate(
            encoder, optimizer, [example], live_model=live,
            provenance="budget", epochs=3,
        )


def test_transfer_stops_consuming_iterable_at_configured_example_limit():
    live, encoder, optimizer, example = make_models()
    runner = HippocampalCorticalTransferRunner(max_examples=2)
    def endless_examples():
        while True:
            yield example
    with pytest.raises(ValueError, match="example count exceeds"):
        runner.consolidate(
            encoder, optimizer, endless_examples(), live_model=live,
            provenance="bounded-iterator",
        )


def test_transfer_requires_operation_provenance():
    live, encoder, optimizer, example = make_models()
    with pytest.raises(ValueError, match="provenance must be a non-empty"):
        HippocampalCorticalTransferRunner().consolidate(
            encoder, optimizer, [example], live_model=live, provenance=" "
        )
