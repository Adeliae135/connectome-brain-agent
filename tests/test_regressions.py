from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from core.brain_model import HemisphericDualCortex
from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from data.real_connectome_importer import RealConnectomeImporter
from effectors.action_executor import MotorActionExecutor
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine
from evolution.neurogenesis import StructuralPlasticityManager


class FixedRouter(nn.Module):
    def forward(self, x):
        indices = torch.arange(x.shape[0], device=x.device).remainder(2).unsqueeze(-1)
        return indices, torch.ones_like(indices, dtype=x.dtype)


class ScaleExpert(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


def test_hemisphere_routes_each_batch_row_independently():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    experts = nn.ModuleList([ScaleExpert(2.0), ScaleExpert(3.0)])
    router = FixedRouter()
    router.route = lambda values, state: router(values)
    router.update_state = lambda state, indices: state
    state = torch.ones(2, 2)
    out, _ = HemisphericDualCortex._run_hemisphere(
        x, router, experts, torch.zeros(2, 1), state, update_state=False
    )
    assert torch.equal(out, torch.tensor([[2.0, 4.0], [9.0, 12.0]]))


def test_expert_preserves_signed_ei_mask():
    mask = torch.tensor([[1.0, -1.0], [0.0, 1.0]])
    expert = H01MicroExpert(2, mask, use_ternary=False)
    with torch.no_grad():
        expert.w_in.fill_(1.0)
        expert.w_out.fill_(1.0)
    assert expert.h01_mask[0, 1].item() == -1.0
    x = torch.ones(1, 2)
    result = expert(x)
    assert result.shape == (1, 2)
    assert torch.isfinite(result).all()


def _optimizer_parameters(optimizer):
    return {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }


def test_neurogenesis_and_pruning_update_optimizer_and_modulelist():
    class Brain(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(2, 2) for _ in range(4)])
            self.router = HCPConnectomeRouter(2, 4, 2, torch.eye(4))

    brain = Brain()
    wrapper = SimpleNamespace(experts=brain.experts, router=brain.router)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-3)
    manager = StructuralPlasticityManager(
        error_threshold=0.5, max_experts=8, min_experts=2
    )

    old_router_parameters = list(brain.router.router_proj.parameters())
    assert manager.maybe_grow_expert(wrapper, recent_surprise=0.9, optimizer=optimizer)
    assert len(brain.experts) == 5
    params = _optimizer_parameters(optimizer)
    assert all(id(p) in params for p in brain.experts[-1].parameters())
    assert all(id(p) not in params for p in old_router_parameters)
    assert all(id(p) in params for p in brain.router.router_proj.parameters())

    removed_parameters = list(brain.experts[0].parameters())
    fatigue_state = torch.ones(1, 5)
    assert manager.maybe_prune_expert(
        wrapper, optimizer=optimizer, fatigue_state=fatigue_state
    )
    assert len(brain.experts) == 4
    params = _optimizer_parameters(optimizer)
    assert all(id(p) not in params for p in removed_parameters)
    assert all(id(p) in params for p in brain.router.router_proj.parameters())


def test_static_validator_rejects_imports_and_accepts_simple_function():
    assert AdversarialSelfPlayEngine.verify_code_in_sandbox(
        "def add(a, b):\n    return a + b"
    ) == 1.0
    assert AdversarialSelfPlayEngine.verify_code_in_sandbox(
        "import os\ndef run():\n    return 1"
    ) == 0.0


def test_action_executor_never_executes_generated_skill():
    executor = MotorActionExecutor(dry_run=False)
    result = executor.execute(
        torch.tensor([1.0, 0.0]),
        [{"task": "test", "code": "raise RuntimeError('must not run')"}],
    )
    assert result == "SKILL_NOT_EXECUTED:test"


def test_connectome_importer_rejects_out_of_range_edges(tmp_path):
    edge_file = tmp_path / "edges.json"
    edge_file.write_text(
        '[{"pre": 9999, "post": 0, "synapses": 1, "e_i_type": "excitatory"}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of range"):
        RealConnectomeImporter.load_h01_synapse_edges(
            str(edge_file), hidden_dim=32, block_size=8
        )

def test_router_fatigue_changes_only_through_explicit_state_update():
    router = HCPConnectomeRouter(4, 4, 2, torch.eye(4))
    router.eval()
    state = router.initial_state(3)
    before = state.fatigue.clone()
    indices, _ = router.route(torch.randn(3, 4), state)
    assert torch.equal(state.fatigue, before)
    next_state = router.update_state(state, indices)
    assert torch.any(next_state.fatigue < before)
    assert torch.equal(state.fatigue, before)


def test_optimizer_moments_round_trip_by_parameter_name(tmp_path):
    from evolution.persistence import BrainPersistenceManager

    class Cortex(nn.Module):
        def __init__(self):
            super().__init__()
            self.left_experts = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
            self.right_experts = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
            self.left_router = HCPConnectomeRouter(2, 2, 1, torch.eye(2))
            self.right_router = HCPConnectomeRouter(2, 2, 1, torch.eye(2))

    class TinyAgent(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(2, 2)
            self.cortex = Cortex()

    manager = BrainPersistenceManager(str(tmp_path))
    original = TinyAgent()
    optimizer = torch.optim.AdamW(original.parameters(), lr=1e-3)
    original.linear(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    manager.save_all(original, optimizer=optimizer)

    restored = TinyAgent()
    neuro = StructuralPlasticityManager(max_experts=8, min_experts=1)
    manager.load_all(restored, neuro)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
    count = manager.load_optimizer_state(restored, restored_optimizer)

    assert count > 0
    assert "exp_avg" in restored_optimizer.state[restored.linear.weight]
    assert restored_optimizer.state[restored.linear.weight]["exp_avg"].shape == restored.linear.weight.shape
