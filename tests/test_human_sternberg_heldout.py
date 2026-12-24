import numpy as np
import pytest
from data.empirical.human_activity import sternberg_heldout as s


def test_split_locked_chronological_with_missing_kept_out():
    loads = np.tile(np.array([1,2,3]), 6)
    valid = np.ones(len(loads), dtype=bool)
    valid[0] = False
    train, held, report = s.split_trials(loads, valid)
    assert report["cut_trial_index"] == 12 and report["status"] == "ready"
    assert max(train) < min(held) and 0 not in train
    assert report["excluded_trials"] == 1
    valid[12:] = False
    assert s.split_trials(loads, valid)[2]["status"] == "insufficient_locked_load_coverage"


def test_training_only_load_conditioned_prediction():
    loads = np.tile(np.array([1,2,3]), 4)
    counts = np.column_stack([loads*4, np.zeros(len(loads), dtype=int)])
    frozen = s.fit(counts, loads)
    q = np.array([1,2,3])
    p = s.predict(frozen, q)
    assert np.all(np.diff(p["load_conditioned_poisson"][:,0]) > 0)
    assert np.all(p["pooled_poisson"][:,1] > 0)
    score_a = s.score_all(p, np.array([[4,0],[8,0],[12,0]]), q)
    score_b = s.score_all(p, np.array([[0,1],[0,1],[0,1]]), q)
    assert score_a != score_b
    assert np.array_equal(p["load_conditioned_poisson"], s.predict(frozen, q)["load_conditioned_poisson"])


def test_window_half_open_and_finite_scores():
    x = s.window_counts([np.array([0.,.5,1.,1.5])], np.array([0.,1.]))
    assert x.tolist() == [[2],[2]]
    a = s.metrics(np.ones((2,1)), x)
    assert np.isclose(a["mean_poisson_nll"], 1+np.log(2))
    with pytest.raises(ValueError, match="score"):
        s.metrics(np.zeros((2,1)), x)
