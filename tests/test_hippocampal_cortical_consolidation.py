import torch
from torch import nn

from core.brain_model import HemisphericDualCortex
from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    HippocampalCorticalConsolidator,
)
from core.sleep_runtime import (
    EpisodicTensorTrace,
    SleepPressureConfig,
    SleepPressureController,
)
from evolution.brain_lifecycle import (
    BrainLifecycleConfig,
    ContinuousBrainLifecycleRuntime,
)


class ConsolidationAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.cortex = HemisphericDualCortex(
            hidden_dim=4, num_experts=4, hcp_adj=torch.eye(4),
            h01_mask=torch.ones(4, 4), top_k=2,
        )

    def step(self, x, *, cortex_state=None, return_cortex_state=False,
             cortical_associative_memory_state=None):
        if cortex_state is None:
            cortex_state = self.cortex.initial_state(
                x.shape[0], device=x.device, dtype=x.dtype
            )
        output, next_state = self.cortex(
            x, surprise=0.4,
            focus_gain=torch.ones(x.shape[0], 1, device=x.device),
            explore_gain=torch.zeros(x.shape[0], 1, device=x.device),
            state=cortex_state, update_state=True, return_state=True,
            associative_memory_state=cortical_associative_memory_state,
        )
        result = (output, output, output, None, 0.5, "TEST", next_state)
        return result if return_cortex_state else result[:-1]


def make_runtime():
    pressure = SleepPressureConfig(
        experience_weight=0.0, memory_weight=0.0,
        prediction_error_weight=1.0, conflict_weight=0.0,
        elapsed_time_weight=0.0, ema_alpha=1.0,
        trigger_threshold=0.5, urgency_defer_threshold=0.9,
        consecutive_steps=1, cooldown_steps=0,
    )
    return ContinuousBrainLifecycleRuntime(
        ConsolidationAgent(),
        config=BrainLifecycleConfig(
            replay_capacity=8, replay_limit=4, sleep_interval_steps=10,
            sleep_pressure=pressure,
        ),
        sleep_controller=SleepPressureController(pressure),
    )


def test_associative_store_grows_without_slot_cap_and_deduplicates():
    torch.manual_seed(101)
    agent = ConsolidationAgent()
    consolidator = HippocampalCorticalConsolidator()
    hippocampus = agent.cortex.hippocampus
    fast_state = hippocampus.initial_state(1)
    state = consolidator.initial_state(1, 4)
    traces = []
    for index in range(80):
        embedding = torch.randn(1, 4)
        trace = EpisodicTensorTrace(
            trace_id=f"trace:{index}", embedding=embedding,
            importance=0.8, recency=1.0, uncertainty=0.2,
            provenance=f"test:{index}",
        )
        fast_state = hippocampus.update(embedding, fast_state, 0.2)
        traces.append(trace)
    report = consolidator.consolidate(hippocampus, fast_state, state, traces)
    assert report.transferred_trace_ids == tuple(f"trace:{i}" for i in range(80))
    assert report.candidate_state.slot_count == 80
    duplicate = consolidator.consolidate(
        hippocampus, fast_state, report.candidate_state, traces
    )
    assert duplicate.transferred_trace_ids == ()
    assert duplicate.candidate_state.slot_count == 80


def test_associative_recall_returns_weighted_values_and_top_k():
    torch.manual_seed(102)
    consolidator = HippocampalCorticalConsolidator()
    keys = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]])
    values = torch.tensor([[[2.0, 0.0]], [[0.0, 3.0]], [[-2.0, 0.0]]])
    state = CorticalAssociativeMemoryState(
        keys, values, ("a", "b", "c"), ("p:a", "p:b", "p:c")
    )
    query = torch.tensor([[1.0, 0.0]])
    recalled = consolidator.recall(query, state)
    top_one = consolidator.recall(query, state, top_k=1)
    assert recalled.shape == (1, 2)
    assert torch.isfinite(recalled).all()
    assert torch.allclose(top_one, torch.tensor([[2.0, 0.0]]))
    assert recalled[0, 0] > recalled[0, 1]


def test_associative_state_round_trip_preserves_empty_shape():
    consolidator = HippocampalCorticalConsolidator()
    empty = consolidator.initial_state(2, 4)
    restored = CorticalAssociativeMemoryState.from_dict(empty.to_dict())
    assert restored.keys.shape == (0, 2, 4)
    assert restored.values.shape == (0, 2, 4)


def test_associative_state_round_trip_preserves_all_slots():
    consolidator = HippocampalCorticalConsolidator()
    keys = torch.randn(17, 2, 4)
    values = torch.randn(17, 2, 4)
    state = CorticalAssociativeMemoryState(
        keys, values, tuple(f"id:{i}" for i in range(17)),
        tuple(f"source:{i}" for i in range(17)),
    )
    restored = CorticalAssociativeMemoryState.from_dict(state.to_dict())
    assert restored.slot_count == 17
    assert restored.trace_ids == state.trace_ids
    assert restored.provenance == state.provenance
    assert torch.equal(restored.keys, keys)
    assert torch.equal(restored.values, values)


def test_lifecycle_consolidates_replayed_trace_once_and_exposes_recall():
    torch.manual_seed(103)
    runtime = make_runtime()
    result = runtime.step(
        torch.randn(1, 4), surprise=0.9,
        provenance="lifecycle:replayed-association",
    )
    report = result.associative_consolidation_report
    assert report is not None
    assert report.transferred_trace_ids == ("experience:1",)
    assert runtime.cortical_associative_memory_state.slot_count == 1
    recalled = runtime.recall_cortical_associations(torch.randn(1, 4))
    assert recalled.shape == (1, 4)
    assert torch.isfinite(recalled).all()


def test_lifecycle_checkpoint_state_restores_associative_memory():
    torch.manual_seed(104)
    runtime = make_runtime()
    runtime.step(torch.randn(1, 4), surprise=0.9, provenance="checkpoint:assoc")
    saved = runtime.state_dict()
    restored = make_runtime()
    restored.load_state_dict(saved)
    original = runtime.cortical_associative_memory_state
    recovered = restored.cortical_associative_memory_state
    assert recovered is not None
    assert recovered.trace_ids == original.trace_ids
    assert recovered.provenance == original.provenance
    assert torch.equal(recovered.keys, original.keys)
    assert torch.equal(recovered.values, original.values)
