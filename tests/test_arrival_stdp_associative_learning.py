import torch

from evaluation.arrival_stdp_associative_learning import _circuit, _test_drive, _training_drive, run


def test_balanced_heldout_cues_have_no_teacher_and_differ_from_training():
    drive, labels, patterns = _test_drive(4, 17)
    assert labels.sum() == 4
    assert torch.count_nonzero(drive[:, :, 2]) == 0
    assert torch.equal(drive[:, ::2, 0], drive[:, 1::2, 1])
    assert all(len(p["ticks"]) == 6 for p in patterns)
    assert torch.count_nonzero(_training_drive(1, 0)[:, :, 2]) == 3


def test_quick_protocol_reports_controls_and_does_not_change_fixed_graph():
    base = _circuit()
    report = run(quick=True)
    assert report["acceptance"] == "not_evaluated_quick"
    assert set(report["results"]) == {"fixed_trained", "paired_a", "reversed_b"}
    assert report["results"]["fixed_trained"]["weights_nS"] == base.connectivity.weights_nS.tolist()
    for result in report["results"].values():
        assert sum(result[k] for k in ("tp", "tn", "fp", "fn")) == 8
        assert 0 <= result["accuracy"] <= 1
    assert not report["protocol"]["test_teacher"]
    assert not report["protocol"]["test_plasticity"]


def test_full_protocol_reproduces_declared_acceptance_on_cpu():
    report = run()
    assert report["acceptance"] == "passed"
    assert report["accuracy_gain_vs_fixed"] >= report["protocol"]["minimum_gain_vs_fixed"]
    assert report["reversed_control_prefers_b"]
