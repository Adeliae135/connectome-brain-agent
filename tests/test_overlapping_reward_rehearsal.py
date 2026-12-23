import torch
from evaluation.overlapping_reward_rehearsal import PATTERNS, phases, run


def test_compatible_patterns_share_all_features_and_match_budget():
    for task in PATTERNS:
        assert set(task[0]) | set(task[1]) == set(range(4))
        assert not set(task[0]) & set(task[1])
    assert 0 in PATTERNS[0][0] and 0 in PATTERNS[1][0]
    a, r1, b, r2 = phases(4)
    assert torch.equal(a, a[:,:1].expand_as(a))
    assert torch.equal(r1, r1[:,:1].expand_as(r1))
    assert torch.equal(b[:,0], b[:,1])
    assert torch.equal(r2[:,1], r2[:,2])
    assert r2[:,0].count_nonzero() == 0
    assert torch.equal(b[:,1].sum(0),b[:,2].sum(0))


def test_quick_reports_protocol_not_acceptance():
    report = run(quick=True)
    assert report["protocol_acceptance"] == "not_evaluated_quick"
    assert report["gap_weights_exact"] and report["zero_reward_weights_exact"]


def test_full_compatible_shared_edges_and_rehearsal_budget():
    report = run()
    assert report["protocol_acceptance"] == "passed"
    assert report["gap_weights_exact"] and report["zero_reward_weights_exact"]
    assert all(result["accuracy"] >= .75 for result in report["feasible_witness"])
    mixed, new = (report["results"][name] for name in ("mixed_rehearsal", "new_only"))
    assert mixed["stage2_reward_events"] == new["stage2_reward_events"] == 8
    assert mixed["stage2_old_pairs"] == mixed["stage2_new_pairs"] == 2
    assert new["stage2_new_pairs"] == 4
    for condition in report["results"].values():
        assert all(0 <= task["accuracy"] <= 1 for task in condition["tasks"])


def test_competitive_budget_with_mixed_rehearsal_retains_both_tasks():
    # Engineering cap chosen above the known 5.5 nS feasible witness.
    report = run(excitatory_budget_nS=6.)
    assert report["protocol_acceptance"] == "passed"
    assert report["protocol"]["excitatory_budget_nS"] == 6.
    assert report["gap_weights_exact"] and report["zero_reward_weights_exact"]
    for control in report["results"].values():
        assert sum(control["weights_nS"]) <= 6. + 1e-12
    mixed = report["results"]["mixed_rehearsal"]
    assert all(task["accuracy"] >= .75 for task in mixed["tasks"])
    assert mixed["stage2_reward_events"] == 8
