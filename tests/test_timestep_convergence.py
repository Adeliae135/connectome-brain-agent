import math
import pytest

from evaluation.timestep_convergence import TimestepRun, evaluate_timestep_convergence


def _run(dt, values, spikes=((0.5,),)):
    times = tuple(index * dt for index in range(len(values)))
    return TimestepRun(dt, times, (tuple(values),), "model-v1", "initial-v1",
                      "step-current-100pA", tuple(tuple(train) for train in spikes))


def test_converges_when_two_finest_resolution_pairs_agree():
    runs = (
        _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0)),
        _run(0.5, tuple(index * 0.5 for index in range(9))),
        _run(0.25, tuple(index * 0.25 for index in range(17))),
    )
    report = evaluate_timestep_convergence(runs)
    assert report.converged is True
    assert report.finest_pair_converged is True
    assert len(report.comparisons) == 2
    assert all(item.voltage_rmse_mV == pytest.approx(0.0) for item in report.comparisons)
    assert all(item.spike_count_mismatch == 0 for item in report.comparisons)


def test_does_not_converge_when_finest_voltage_difference_exceeds_tolerance():
    coarse = _run(1.0, (0.0, 0.0, 0.0, 0.0, 0.0))
    middle = _run(0.5, (0.0,) * 9)
    fine_values = [0.0] * 17
    fine_values[4] = 4.0
    fine = _run(0.25, tuple(fine_values))
    report = evaluate_timestep_convergence((coarse, middle, fine),
        voltage_rmse_tolerance_mV=0.1, voltage_max_error_tolerance_mV=0.2)
    assert report.finest_pair_converged is False
    assert report.converged is False


def test_spike_count_mismatch_prevents_convergence():
    runs = (
        _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0), ((0.5,),)),
        _run(0.5, tuple(index * 0.5 for index in range(9)), ((0.5, 2.0),)),
        _run(0.25, tuple(index * 0.25 for index in range(17)), ((0.5, 2.0),)),
    )
    report = evaluate_timestep_convergence(runs)
    assert report.converged is False
    assert report.comparisons[0].spike_count_mismatch == 1


def test_spike_timing_error_is_reported_and_thresholded():
    runs = (
        _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0), ((0.50,),)),
        _run(0.5, tuple(index * 0.5 for index in range(9)), ((0.50,),)),
        _run(0.25, tuple(index * 0.25 for index in range(17)), ((0.75,),)),
    )
    report = evaluate_timestep_convergence(runs, spike_time_tolerance_ms=0.1)
    assert report.finest_pair_converged is False
    assert report.comparisons[-1].spike_max_abs_time_error_ms == pytest.approx(0.25)


def test_rejects_unmatched_fingerprints():
    runs = [
        _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0)),
        _run(0.5, tuple(index * 0.5 for index in range(9))),
        _run(0.25, tuple(index * 0.25 for index in range(17))),
    ]
    runs[2] = TimestepRun(0.25, tuple(index * 0.25 for index in range(17)),
        (tuple(index * 0.25 for index in range(17)),), "other-model", "initial-v1",
        "step-current-100pA", ((0.5,),))
    with pytest.raises(ValueError, match="fingerprints"):
        evaluate_timestep_convergence(tuple(runs))


def test_rejects_duplicate_timestep_and_inconsistent_time_coverage():
    base = _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0))
    duplicate = _run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0))
    fine = _run(0.25, tuple(index * 0.25 for index in range(17)))
    with pytest.raises(ValueError, match="distinct"):
        evaluate_timestep_convergence((base, duplicate, fine))
    short = TimestepRun(0.5, (0.0, 0.5, 1.0, 1.5), ((0.0, 0.5, 1.0, 1.5),),
        "model-v1", "initial-v1", "step-current-100pA", ((0.5,),))
    with pytest.raises(ValueError, match="same recorded time interval"):
        evaluate_timestep_convergence((base, short, fine))


def test_validates_trace_grid_voltage_and_spike_shapes():
    with pytest.raises(ValueError, match="spacing"):
        TimestepRun(0.5, (0.0, 0.6, 1.0), ((0.0, 0.0, 0.0),), "m", "i", "s")
    with pytest.raises(ValueError, match="finite numeric"):
        TimestepRun(1.0, (0.0, 1.0), ((0.0, math.nan),), "m", "i", "s")
    with pytest.raises(ValueError, match="neuron count"):
        TimestepRun(1.0, (0.0, 1.0), ((0.0, 0.0),), "m", "i", "s", ((), ()))


def test_requires_three_runs_and_positive_tolerances():
    runs = (_run(1.0, (0.0, 1.0, 2.0, 3.0, 4.0)),
            _run(0.5, tuple(index * 0.5 for index in range(9))))
    with pytest.raises(ValueError, match="at least three"):
        evaluate_timestep_convergence(runs)
    full = runs + (_run(0.25, tuple(index * 0.25 for index in range(17))),)
    with pytest.raises(ValueError, match="finite and positive"):
        evaluate_timestep_convergence(full, voltage_rmse_tolerance_mV=0.0)


def test_voltage_only_runs_do_not_invent_spike_metrics():
    runs = tuple(
        TimestepRun(dt, tuple(index * dt for index in range(round(4.0 / dt) + 1)),
            (tuple(index * dt for index in range(round(4.0 / dt) + 1)),), "m", "i", "s")
        for dt in (1.0, 0.5, 0.25)
    )
    report = evaluate_timestep_convergence(runs)
    assert report.converged is True
    assert report.comparisons[0].spike_count_mismatch is None
