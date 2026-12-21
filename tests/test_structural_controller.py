import torch
from torch import nn

from core.connectome_moe import HCPConnectomeRouter
from core.neural_state import (
    AstrocyteState,
    CortexState,
    HippocampalMemoryState,
    RouterState,
)
from evolution.neurogenesis import StructuralPlasticityManager
from evolution.structural_controller import CortexStructuralEvolutionController


class ToyCortex(nn.Module):
    def __init__(self, experts_per_side=2, hidden_dim=3):
        super().__init__()
        self.left_experts = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(experts_per_side)]
        )
        self.right_experts = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(experts_per_side)]
        )
        self.left_router = HCPConnectomeRouter(
            hidden_dim, experts_per_side, 2, torch.eye(experts_per_side)
        )
        self.right_router = HCPConnectomeRouter(
            hidden_dim, experts_per_side, 2, torch.eye(experts_per_side)
        )


def make_state(batch=1, experts=2, hidden=3, left=None, right=None):
    return CortexState(
        left_router=RouterState(
            torch.ones(batch, experts) if left is None else left.clone()
        ),
        right_router=RouterState(
            torch.ones(batch, experts) if right is None else right.clone()
        ),
        astrocyte=AstrocyteState(torch.zeros(batch, hidden)),
        hippocampus=HippocampalMemoryState(torch.zeros(batch, hidden, hidden)),
    )


def test_high_surprise_grows_both_hemispheres_and_extends_fatigue_state():
    cortex = ToyCortex()
    optimizer = torch.optim.AdamW(cortex.parameters(), lr=1e-3)
    state = make_state()
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.5, max_experts=None)
    )

    report = controller.step(cortex, state, recent_surprise=0.9, optimizer=optimizer)

    assert report.grown_hemispheres == ("left", "right")
    assert report.left_expert_count == report.right_expert_count == 3
    assert tuple(report.candidate_state.left_router.fatigue.shape) == (1, 3)
    assert tuple(report.candidate_state.right_router.fatigue.shape) == (1, 3)
    assert torch.equal(report.candidate_state.left_router.fatigue[:, -1], torch.ones(1))
    assert torch.equal(report.candidate_state.right_router.fatigue[:, -1], torch.ones(1))
    assert len(optimizer.param_groups) > 1
    assert state.left_router.fatigue.shape == (1, 2)


def test_explicit_batch_stream_prunes_idle_expert_and_preserves_other_streams():
    cortex = ToyCortex(experts_per_side=2)
    state = make_state(
        batch=2,
        left=torch.tensor([[1.0, 0.4], [0.3, 0.7]]),
        right=torch.tensor([[0.4, 1.0], [0.6, 0.2]]),
    )
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.9, min_experts=1)
    )

    report = controller.step(
        cortex, state, recent_surprise=0.1, pruning_stream_index=0
    )

    assert report.pruned_hemispheres == ("left", "right")
    assert report.pruned_expert_indices == (("left", 0), ("right", 1))
    assert report.left_expert_count == report.right_expert_count == 1
    assert tuple(report.candidate_state.left_router.fatigue.shape) == (2, 1)
    assert tuple(report.candidate_state.right_router.fatigue.shape) == (2, 1)
    assert torch.equal(report.candidate_state.left_router.fatigue[:, 0], torch.tensor([0.4, 0.7]))
    assert torch.equal(report.candidate_state.right_router.fatigue[:, 0], torch.tensor([0.4, 0.6]))
    assert state.left_router.fatigue.shape == (2, 2)


def test_pruning_is_not_attempted_without_explicit_stream_selection():
    cortex = ToyCortex()
    state = make_state(left=torch.tensor([[1.0, 0.4]]))
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.9, min_experts=1)
    )

    report = controller.step(cortex, state, recent_surprise=0.1)

    assert report.pruned_hemispheres == ()
    assert report.left_expert_count == report.right_expert_count == 2
    assert report.candidate_state.left_router is state.left_router


def test_controller_rejects_invalid_stream_or_mismatched_state_before_mutation():
    cortex = ToyCortex()
    state = make_state()
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.5, max_experts=None)
    )

    try:
        controller.step(
            cortex, state, recent_surprise=0.9, pruning_stream_index=3
        )
    except ValueError as exc:
        assert "pruning_stream_index" in str(exc)
    else:
        raise AssertionError("invalid stream index was accepted")

    assert len(cortex.left_experts) == 2
    assert len(cortex.right_experts) == 2



def test_structural_controller_output_state_runs_through_real_dual_cortex_after_growth():
    from core.brain_model import HemisphericDualCortex

    torch.manual_seed(31)
    cortex = HemisphericDualCortex(
        hidden_dim=4,
        num_experts=4,
        hcp_adj=torch.eye(4),
        h01_mask=torch.ones(4, 4),
        top_k=2,
    )
    state = cortex.initial_state(batch_size=1)
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=0.5, max_experts=None)
    )

    report = controller.step(cortex, state, recent_surprise=0.9)
    output, next_state = cortex(
        torch.randn(1, 4),
        surprise=0.9,
        focus_gain=torch.ones(1, 1),
        explore_gain=torch.zeros(1, 1),
        state=report.candidate_state,
        update_state=True,
        return_state=True,
    )

    assert output.shape == (1, 4)
    assert next_state.left_router.fatigue.shape == (1, 3)
    assert next_state.right_router.fatigue.shape == (1, 3)


def test_structural_controller_pruned_single_expert_hemispheres_remain_executable():
    from core.brain_model import HemisphericDualCortex

    torch.manual_seed(37)
    cortex = HemisphericDualCortex(
        hidden_dim=4,
        num_experts=4,
        hcp_adj=torch.eye(4),
        h01_mask=torch.ones(4, 4),
        top_k=2,
    )
    state = cortex.initial_state(batch_size=1)
    state.left_router.fatigue.fill_(1.0)
    state.right_router.fatigue.fill_(1.0)
    controller = CortexStructuralEvolutionController(
        StructuralPlasticityManager(error_threshold=1.5, min_experts=1)
    )

    report = controller.step(
        cortex, state, recent_surprise=0.0, pruning_stream_index=0
    )
    output, next_state = cortex(
        torch.randn(1, 4),
        surprise=0.0,
        focus_gain=torch.ones(1, 1),
        explore_gain=torch.zeros(1, 1),
        state=report.candidate_state,
        update_state=True,
        return_state=True,
    )

    assert report.left_expert_count == report.right_expert_count == 1
    assert output.shape == (1, 4)
    assert next_state.left_router.fatigue.shape == (1, 1)
    assert next_state.right_router.fatigue.shape == (1, 1)
