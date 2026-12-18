import torch

from core.brain_model import AstrocyteContextBuffer, HemisphericDualCortex
from core.connectome_moe import HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory
from core.neural_state import AstrocyteState, HippocampalMemoryState, RouterState


def test_hippocampal_memory_read_is_pure_and_session_local():
    memory = HippocampalFastMemory(hidden_dim=6, lr=0.1)
    x = torch.randn(2, 6)
    state_a = memory.initial_state(2)
    state_b = memory.initial_state(2)

    before = state_a.fast_weights.clone()
    read = memory.read(x, state_a)
    assert read.shape == x.shape
    assert torch.equal(state_a.fast_weights, before)

    next_a = memory.update(x, state_a, surprise_error=10.0)
    assert torch.equal(state_a.fast_weights, before)
    assert not torch.equal(next_a.fast_weights, before)
    assert torch.count_nonzero(state_b.fast_weights) == 0

    # Updating one session cannot mutate another session or the module.
    assert not any("fast_weights" in name for name, _ in memory.named_buffers())
    assert not any("fast_weights" in name for name, _ in memory.named_parameters())


def test_hippocampal_memory_batch_rows_are_independent():
    memory = HippocampalFastMemory(hidden_dim=5, lr=0.2)
    x = torch.randn(3, 5)
    state = memory.initial_state(3)
    updated = memory.update(x, state)
    single = memory.update(x[:1], memory.initial_state(1))
    torch.testing.assert_close(updated.fast_weights[:1], single.fast_weights[0:1])


def test_router_has_no_global_fatigue_and_updates_per_row():
    router = HCPConnectomeRouter(
        hidden_dim=4, num_experts=3, top_k=1,
        hcp_adj=torch.zeros(3, 3), fatigue_decay=0.8,
    )
    x = torch.randn(2, 4)
    state_a = router.initial_state(2)
    state_b = router.initial_state(2)
    idx, weights = router.route(x, state_a)
    next_a = router.update_state(state_a, idx)

    assert idx.shape == weights.shape == (2, 1)
    assert torch.equal(state_a.fatigue, torch.ones_like(state_a.fatigue))
    assert not torch.equal(next_a.fatigue, state_a.fatigue)
    assert torch.equal(state_b.fatigue, torch.ones_like(state_b.fatigue))
    assert not any("fatigue" in name for name, _ in router.named_buffers())


def test_astrocyte_state_is_explicit_and_read_does_not_mutate():
    astrocyte = AstrocyteContextBuffer(hidden_dim=4)
    x = torch.randn(2, 4)
    state_a = astrocyte.initial_state(2)
    state_b = astrocyte.initial_state(2)
    before = state_a.context.clone()

    output = astrocyte(x, state_a)
    assert output.shape == x.shape
    assert torch.equal(state_a.context, before)

    _, next_a = astrocyte(x, state_a, update_state=True)
    assert not torch.equal(next_a.context, before)
    assert torch.equal(state_a.context, before)
    assert torch.count_nonzero(state_b.context) == 0


def test_cortex_state_isolation_and_explicit_update():
    hidden_dim = 8
    cortex = HemisphericDualCortex(
        hidden_dim=hidden_dim,
        num_experts=4,
        hcp_adj=torch.zeros(4, 4),
        h01_mask=torch.eye(hidden_dim),
        top_k=1,
    ).eval()
    x = torch.randn(2, hidden_dim)
    focus = torch.ones(2, 1)
    state_a = cortex.initial_state(2)
    state_b = cortex.initial_state(2)
    before = state_a.clone()

    output, read_state = cortex(
        x, surprise=0.2, focus_gain=focus, state=state_a,
        update_state=False, return_state=True,
    )
    assert output.shape == x.shape
    torch.testing.assert_close(read_state.hippocampus.fast_weights, before.hippocampus.fast_weights)
    torch.testing.assert_close(state_a.astrocyte.context, before.astrocyte.context)

    _, next_a = cortex(
        x, surprise=0.2, focus_gain=focus, state=state_a,
        update_state=True, return_state=True,
    )
    assert not torch.equal(
        next_a.hippocampus.fast_weights, state_a.hippocampus.fast_weights
    )
    assert torch.count_nonzero(state_b.hippocampus.fast_weights) == 0
    assert torch.count_nonzero(state_b.astrocyte.context) == 0


def test_state_clone_and_detach_preserve_independent_storage():
    memory_state = HippocampalMemoryState(torch.ones(2, 3, 3, requires_grad=True))
    cloned = memory_state.clone()
    detached = memory_state.detach()
    cloned.fast_weights[0, 0, 0] = 9
    assert memory_state.fast_weights[0, 0, 0].item() == 1
    assert not detached.fast_weights.requires_grad
    assert AstrocyteState(torch.ones(1, 2)).clone().context.shape == (1, 2)
    assert RouterState(torch.ones(1, 2)).detach().fatigue.shape == (1, 2)


def test_cortex_batch_matches_independent_stream_execution():
    torch.manual_seed(17)
    hidden_dim = 8
    cortex = HemisphericDualCortex(
        hidden_dim=hidden_dim,
        num_experts=4,
        hcp_adj=torch.zeros(4, 4),
        h01_mask=torch.eye(hidden_dim),
        top_k=1,
    ).eval()
    x = torch.randn(2, hidden_dim)
    focus = torch.ones(2, 1)
    batch_state = cortex.initial_state(2)
    batch_out, batch_next = cortex(
        x, surprise=0.25, focus_gain=focus, state=batch_state,
        update_state=True, return_state=True,
    )

    separate_outputs = []
    separate_states = []
    for index in range(2):
        out, state = cortex(
            x[index:index + 1], surprise=0.25, focus_gain=focus[index:index + 1],
            state=cortex.initial_state(1), update_state=True, return_state=True,
        )
        separate_outputs.append(out)
        separate_states.append(state)

    torch.testing.assert_close(batch_out, torch.cat(separate_outputs, dim=0))
    for index, state in enumerate(separate_states):
        torch.testing.assert_close(
            batch_next.hippocampus.fast_weights[index:index + 1],
            state.hippocampus.fast_weights,
        )
        torch.testing.assert_close(
            batch_next.astrocyte.context[index:index + 1],
            state.astrocyte.context,
        )
