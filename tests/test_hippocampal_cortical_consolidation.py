import torch
import pytest

from core.dynamic_circuits import HippocampalFastMemory
from core.hippocampal_cortical_consolidation import (
    CorticalAssociativeMemoryState,
    HippocampalCorticalConsolidator,
)
from core.neural_state import HippocampalMemoryState
from core.sleep_runtime import EpisodicTensorTrace


def make_components():
    torch.manual_seed(7)
    hippocampus = HippocampalFastMemory(hidden_dim=4, lr=0.1, decay=1.0)
    embedding = torch.tensor([[1.0, 0.5, -0.25, 0.75]])
    fast = hippocampus.initial_state(1)
    fast = hippocampus.update(embedding, fast, surprise_error=0.5)
    cortical = HippocampalCorticalConsolidator(learning_rate=0.1)
    slow = cortical.initial_state(1, 4)
    trace = EpisodicTensorTrace(
        trace_id="episode-1", embedding=embedding,
        importance=0.9, recency=1.0, uncertainty=0.8,
        conflict=0.0, created_step=1, provenance="unit-test",
    )
    return hippocampus, fast, cortical, slow, trace


def test_consolidation_transfers_replayed_association_without_mutating_baseline_or_module():
    hippocampus, fast, consolidator, slow, trace = make_components()
    baseline = slow.slow_weights.clone()
    parameters = [p.detach().clone() for p in hippocampus.parameters()]

    report = consolidator.consolidate(hippocampus, fast, slow, (trace,))

    assert report.transferred_trace_ids == ("episode-1",)
    assert report.skipped_trace_ids == ()
    assert report.transferred_associations == 1
    assert report.baseline_state_unchanged
    assert torch.equal(slow.slow_weights, baseline)
    assert torch.count_nonzero(report.candidate_state.slow_weights) > 0
    assert report.candidate_state.consolidation_counts.tolist() == [1]
    assert all(torch.equal(before, after) for before, after in zip(parameters, hippocampus.parameters()))


def test_cortical_recall_recovers_the_associated_hippocampal_value():
    hippocampus, fast, consolidator, slow, trace = make_components()
    report = consolidator.consolidate(hippocampus, fast, slow, (trace,))
    query = trace.embedding.clone()
    recalled = consolidator.recall(query, report.candidate_state)
    expected = hippocampus.read(query, fast)

    assert torch.allclose(recalled, expected * report.mean_transfer_strength, atol=1e-6)


def test_conflicted_or_zero_importance_trace_is_not_transferred():
    hippocampus, fast, consolidator, slow, trace = make_components()
    blocked = EpisodicTensorTrace(
        trace_id="blocked", embedding=trace.embedding,
        importance=1.0, recency=1.0, uncertainty=1.0,
        conflict=1.0, created_step=2,
    )
    report = consolidator.consolidate(hippocampus, fast, slow, (blocked,))
    assert report.transferred_trace_ids == ()
    assert report.skipped_trace_ids == ("blocked",)
    assert torch.equal(report.candidate_state.slow_weights, slow.slow_weights)


def test_mismatched_trace_batch_is_reported_as_skipped():
    hippocampus, fast, consolidator, slow, trace = make_components()
    mismatched = EpisodicTensorTrace(
        trace_id="wrong-batch", embedding=torch.ones(2, 4),
        importance=1.0, recency=1.0, uncertainty=0.5,
    )
    report = consolidator.consolidate(hippocampus, fast, slow, (mismatched,))
    assert report.skipped_trace_ids == ("wrong-batch",)
    assert report.transferred_associations == 0


def test_repeated_replay_has_diminishing_transfer_strength():
    hippocampus, fast, consolidator, slow, trace = make_components()
    first = consolidator.consolidate(hippocampus, fast, slow, (trace,))
    second = consolidator.consolidate(hippocampus, fast, first.candidate_state, (trace,))
    assert second.mean_transfer_strength < first.mean_transfer_strength
    assert second.candidate_state.consolidation_counts.tolist() == [2]


def test_cortical_memory_state_checkpoint_round_trip():
    hippocampus, fast, consolidator, slow, trace = make_components()
    candidate = consolidator.consolidate(hippocampus, fast, slow, (trace,)).candidate_state
    restored = CorticalAssociativeMemoryState.from_dict(candidate.to_dict())
    assert torch.equal(restored.slow_weights, candidate.slow_weights)
    assert torch.equal(restored.consolidation_counts, candidate.consolidation_counts)


def test_invalid_cortical_state_is_rejected():
    with pytest.raises(ValueError, match="square matrices"):
        CorticalAssociativeMemoryState(
            torch.zeros(1, 3, 4), torch.zeros(1, dtype=torch.int64)
        )
