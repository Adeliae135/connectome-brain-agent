import torch
from evaluation.sequential_reward_retention import run, stages


def test_same_initial_history_and_matched_followup_controls():
    a, r1, b, r2 = stages(1)
    assert torch.equal(a, a[:, :1].expand_as(a))
    assert torch.equal(r1, r1[:, :1].expand_as(r1))
    assert b[:, 0].count_nonzero() == 0
    assert r2[:, :2].count_nonzero() == 0
    assert torch.equal(b[:, 1], b[:, 3])
    assert torch.equal(b[:, 2, 2:4], b[:, 3, :2])
    assert torch.equal(b[:, 2, 4], b[:, 3, 4])
    assert torch.equal(r2[:, 2], -r2[:, 3])


def test_quick_protocol_has_no_acceptance_claim():
    report = run(quick=True)
    assert report["acceptance"] == "not_evaluated_quick"
    assert report["quiet_gap_weights_exact"]
    assert report["zero_reward_weights_exact"]
    assert not report["protocol"]["test_teacher"] and not report["protocol"]["test_reward"]


def test_full_sequential_retention_and_conflicting_labels():
    report = run()
    assert report["acceptance"] == "passed"
    assert report["quiet_gap_weights_exact"]
    assert report["zero_reward_weights_exact"]
    assert report["results"]["disjoint"]["old_task"]["accuracy"] >= .75
    assert report["results"]["disjoint"]["disjoint_task"]["accuracy"] >= .75
    assert report["results"]["conflict"]["old_backward_transfer"] <= -.25
