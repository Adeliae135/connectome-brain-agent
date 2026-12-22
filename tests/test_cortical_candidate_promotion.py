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
