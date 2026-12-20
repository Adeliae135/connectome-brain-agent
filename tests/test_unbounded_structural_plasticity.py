import torch
from torch import nn
from types import SimpleNamespace

from evolution.neurogenesis import StructuralPlasticityManager


class _Router(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.router_proj = nn.Linear(3, count)
        self.register_buffer("hcp_adj", torch.eye(count))
        self.num_experts = count


def _wrapper(count=1):
    experts = nn.ModuleList([nn.Linear(3, 3) for _ in range(count)])
    return SimpleNamespace(experts=experts, router=_Router(count))


def test_default_structural_plasticity_has_no_artificial_growth_ceiling():
    wrapper = _wrapper()
    manager = StructuralPlasticityManager(error_threshold=0.0)

    for _ in range(70):
        assert manager.maybe_grow_expert(wrapper, recent_surprise=1.0)

    assert len(wrapper.experts) == 71
    assert wrapper.router.router_proj.out_features == 71
    assert wrapper.router.hcp_adj.shape == (71, 71)


def test_default_structural_plasticity_can_prune_to_one_expert():
    wrapper = _wrapper(count=4)
    manager = StructuralPlasticityManager(min_experts=1)

    while len(wrapper.experts) > 1:
        fatigue = torch.ones(len(wrapper.experts))
        assert manager.maybe_prune_expert(wrapper, fatigue_state=fatigue)

    assert len(wrapper.experts) == 1
    assert wrapper.router.router_proj.out_features == 1
    assert wrapper.router.hcp_adj.shape == (1, 1)
    assert not manager.maybe_prune_expert(wrapper, fatigue_state=torch.ones(1))


def test_explicit_expert_ceiling_remains_available_for_resource_experiments():
    wrapper = _wrapper(count=2)
    manager = StructuralPlasticityManager(
        error_threshold=0.0,
        max_experts=2,
        min_experts=1,
    )

    assert not manager.maybe_grow_expert(wrapper, recent_surprise=1.0)


def test_unbounded_manager_restores_checkpoint_topology_without_comparing_none():
    from evolution.persistence import BrainPersistenceManager

    wrapper = _wrapper()
    manager = StructuralPlasticityManager(max_experts=None, min_experts=1)
    persistence = BrainPersistenceManager.__new__(BrainPersistenceManager)

    # The topology cap is intentionally absent; checkpoint restoration must
    # grow the topology to the saved size without comparing against None.
    assert manager.max_experts is None
    persistence._sync_hemisphere_size(
        wrapper.experts, wrapper.router, 70, manager
    )
    assert len(wrapper.experts) == 70
    assert wrapper.router.router_proj.out_features == 70
