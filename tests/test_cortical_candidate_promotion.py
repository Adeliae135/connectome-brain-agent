import pytest
import torch
from torch import nn

from evolution.cortical_candidate_promotion import CorticalCandidatePromoter
from evolution.hippocampal_cortical_transfer import CorticalTransferExample


class TinyCortex(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.identity = nn.Identity()

    def initial_state(self, batch_size, *, device=None, dtype=None):
        return None

    def forward(
        self, embedding, _surprise, _focus, _explore, *,
        state=None, update_state=False, return_state=False,
    ):
        return self.identity(embedding @ self.weight)


def make_case():
    torch.manual_seed(31)
    teacher = torch.randn(3, 3)
    live = TinyCortex(torch.zeros(3, 3))
    candidate = TinyCortex(teacher)
    embeddings = torch.randn(8, 3)
    targets = embeddings @ teacher
    holdout = CorticalTransferExample(
        embeddings, targets, "independent-holdout",
    )
    return live, candidate, holdout


def test_promoter_autonomously_promotes_candidate_with_disjoint_holdout():
    live, candidate, holdout = make_case()
    promoter = CorticalCandidatePromoter()
    before = {key: value.detach().clone() for key, value in live.state_dict().items()}

    report = promoter.evaluate_and_promote(
        live, candidate, [holdout],
        provenance="sleep-cycle:promotion:1",
        training_provenance=("replay-training:1",),
    )

    assert report.promoted
    assert report.candidate_loss < report.baseline_loss
    assert report.recovery_digest == promoter.state_digest(before)
    assert all(torch.equal(value, report.recovery_state[key]) for key, value in before.items())
    assert all(torch.equal(value, live.state_dict()[key]) for key, value in candidate.state_dict().items())


def test_promoter_rejects_candidate_that_regresses_on_holdout():
    live, candidate, holdout = make_case()
    with torch.no_grad():
        candidate.weight.fill_(100.0)
        live.weight.copy_(torch.eye(3))
    before = {key: value.detach().clone() for key, value in live.state_dict().items()}

    report = CorticalCandidatePromoter().evaluate_and_promote(
        live, candidate, [holdout],
        provenance="sleep-cycle:promotion:2",
        training_provenance=("replay-training:2",),
    )

    assert not report.promoted
    assert report.recovery_state is None
    assert all(torch.equal(value, live.state_dict()[key]) for key, value in before.items())


def test_promoter_rejects_replay_training_data_as_holdout():
    live, candidate, holdout = make_case()
    with pytest.raises(ValueError, match="overlaps"):
        CorticalCandidatePromoter().evaluate_and_promote(
            live, candidate, [holdout],
            provenance="sleep-cycle:promotion:3",
            training_provenance=("independent-holdout",),
        )


def test_promoter_requires_bounded_independent_holdout():
    live, candidate, holdout = make_case()
    promoter = CorticalCandidatePromoter(max_examples=1)
    with pytest.raises(ValueError, match="holdout count exceeds"):
        promoter.evaluate_and_promote(
            live, candidate, [holdout, holdout],
            provenance="sleep-cycle:promotion:4",
            training_provenance=("replay-training:4",),
        )


def test_promoter_rejects_shared_live_candidate_storage():
    live, candidate, holdout = make_case()
    candidate.weight = live.weight
    with pytest.raises(PermissionError, match="share parameter or buffer storage"):
        CorticalCandidatePromoter().evaluate_and_promote(
            live, candidate, [holdout],
            provenance="sleep-cycle:promotion:5",
            training_provenance=("replay-training:5",),
        )


def test_promoter_requires_provenance_and_holdout():
    live, candidate, holdout = make_case()
    with pytest.raises(ValueError, match="provenance"):
        CorticalCandidatePromoter().evaluate_and_promote(
            live, candidate, [holdout], provenance=" ",
            training_provenance=("replay-training",),
        )
    with pytest.raises(ValueError, match="holdout"):
        CorticalCandidatePromoter().evaluate_and_promote(
            live, candidate, [], provenance="promotion",
            training_provenance=("replay-training",),
        )



def test_promoter_bounds_consumption_of_untrusted_holdout_iterables():
    live, candidate, holdout = make_case()
    consumed = []

    def endless():
        while True:
            consumed.append(len(consumed))
            yield holdout

    promoter = CorticalCandidatePromoter(max_examples=2)
    with pytest.raises(ValueError, match="holdout count exceeds"):
        promoter.evaluate_and_promote(
            live, candidate, endless(),
            provenance="bounded-promotion",
            training_provenance=("replay-training",),
        )
    assert len(consumed) == 3



def test_promoter_rejects_shared_stateless_module_instances():
    live, candidate, holdout = make_case()
    candidate.identity = live.identity
    with pytest.raises(PermissionError, match="share module instances"):
        CorticalCandidatePromoter().evaluate_and_promote(
            live, candidate, [holdout],
            provenance="shared-module-promotion",
            training_provenance=("replay-training",),
        )



def test_adaptive_threshold_increases_when_recent_holdout_results_are_noisy():
    live, candidate, holdout = make_case()
    promoter = CorticalCandidatePromoter(max_adaptive_margin=0.02)
    evaluation_signature = promoter._holdout_signature(
        holdout.embedding, holdout.target_representation
    )
    for index, gain in enumerate((0.10, -0.10, 0.10, -0.10)):
        promoter._record_observation(
            baseline_loss=1.0,
            candidate_loss=1.0 - gain,
            relative_improvement=gain,
            required_improvement=0.0,
            example_count=8,
            promoted=False,
            provenance=f"prior-cycle:{index}",
            evaluation_signature=evaluation_signature,
            evaluation_seconds=0.01,
        )

    with torch.no_grad():
        teacher = torch.linalg.lstsq(
            holdout.embedding, holdout.target_representation
        ).solution
        candidate.weight.copy_(teacher * 0.01)
    report = promoter.evaluate_and_promote(
        live, candidate, [holdout],
        provenance="adaptive-threshold-cycle",
        training_provenance=("replay-training",),
    )

    assert report.required_improvement == pytest.approx(0.02)
    assert report.relative_improvement < report.required_improvement
    assert not report.promoted
    assert len(promoter.history) == 5
    assert promoter.history[-1]["provenance"] == "adaptive-threshold-cycle"


def test_promotion_history_round_trip_preserves_adaptive_threshold():
    promoter = CorticalCandidatePromoter(history_limit=8)
    for index, gain in enumerate((0.04, -0.03, 0.02, -0.01)):
        promoter._record_observation(
            baseline_loss=1.0,
            candidate_loss=1.0 - gain,
            relative_improvement=gain,
            required_improvement=0.0,
            example_count=4,
            promoted=index % 2 == 0,
            provenance=f"history:{index}",
        )
    restored = CorticalCandidatePromoter(history_limit=8)
    restored.load_state_dict(promoter.state_dict())

    assert restored.history == promoter.history
    assert restored._adaptive_required_improvement() == pytest.approx(
        promoter._adaptive_required_improvement()
    )


def test_promotion_history_rejects_non_finite_checkpoint_metrics():
    promoter = CorticalCandidatePromoter()
    payload = {
        "schema_version": 1,
        "history_limit": promoter.history_limit,
        "history": [{
            "baseline_loss": float("nan"),
            "candidate_loss": 0.5,
            "relative_improvement": 0.5,
            "required_improvement": 0.0,
            "example_count": 1,
            "promoted": True,
            "provenance": "corrupt-history",
        }],
    }
    with pytest.raises(ValueError, match="non-finite"):
        promoter.load_state_dict(payload)



def test_adaptive_threshold_ignores_incompatible_holdout_distribution_buckets():
    live, candidate, holdout = make_case()
    promoter = CorticalCandidatePromoter(max_adaptive_margin=0.02)
    # The unrelated bucket has enough varied observations to produce a MAD margin.
    # None of those observations may tune the current holdout distribution.
    for index, gain in enumerate((0.10, 0.20, 0.40)):
        promoter._record_observation(
            baseline_loss=1.0,
            candidate_loss=1.0 - gain,
            relative_improvement=gain,
            required_improvement=0.0,
            example_count=8,
            promoted=True,
            provenance=f"different-distribution:{index}",
            evaluation_signature="other-distribution",
        )

    signature = promoter._holdout_signature(
        holdout.embedding, holdout.target_representation
    )
    assert promoter._adaptive_required_improvement(signature) == 0.0
    assert promoter._adaptive_required_improvement() > 0.0


def test_longitudinal_metrics_report_promotion_rate_and_measured_evaluation_cost():
    live, candidate, holdout = make_case()
    promoter = CorticalCandidatePromoter(max_adaptive_margin=0.0)
    with torch.no_grad():
        teacher = torch.linalg.lstsq(
            holdout.embedding, holdout.target_representation
        ).solution
        candidate.weight.copy_(teacher * 0.01)

    report = promoter.evaluate_and_promote(
        live, candidate, [holdout],
        provenance="longitudinal-metrics-cycle",
        training_provenance=("replay-training",),
    )
    metrics = promoter.longitudinal_metrics()

    assert metrics["observation_count"] == 1
    assert metrics["promotion_count"] == int(report.promoted)
    assert metrics["promotion_rate"] == float(report.promoted)
    assert metrics["holdout_examples"] == 1
    assert metrics["total_evaluation_seconds"] == pytest.approx(report.evaluation_seconds)
    assert report.evaluation_seconds >= 0.0
