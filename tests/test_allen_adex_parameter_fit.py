import numpy as np
import torch

from core.adaptive_dynamics import AdExNeuron, AdExParameters, AdExState
from evaluation.allen_adex_parameter_fit import (
    DepolarizingSweep,
    _current_level_partitions,
    _evaluate_dataset,
    simulate_adex_batch,
    select_by_validation,
)


def test_numpy_batch_simulator_matches_existing_adex_forward_dynamics():
    parameters = AdExParameters(
        capacitance_pF=120.0,
        leak_conductance_nS=8.0,
        resting_potential_mV=-70.0,
        slope_factor_mV=3.0,
        exponential_threshold_mV=-55.0,
        spike_cutoff_mV=-20.0,
        reset_potential_mV=-65.0,
        adaptation_coupling_nS=2.5,
        adaptation_time_constant_ms=80.0,
        spike_adaptation_pA=15.0,
    )
    currents = np.asarray([120.0, 180.0], dtype=np.float64)
    initial = np.asarray([-70.0, -72.0], dtype=np.float64)
    step_count = 250
    dt_ms = 0.2
    config = {
        "capacitance_pF": parameters.capacitance_pF,
        "leak_conductance_nS": parameters.leak_conductance_nS,
        "resting_potential_mV": parameters.resting_potential_mV,
        "slope_factor_mV": parameters.slope_factor_mV,
        "exponential_threshold_mV": parameters.exponential_threshold_mV,
        "spike_cutoff_mV": parameters.spike_cutoff_mV,
        "reset_potential_mV": parameters.reset_potential_mV,
        "adaptation_coupling_nS": parameters.adaptation_coupling_nS,
        "adaptation_time_constant_ms": parameters.adaptation_time_constant_ms,
        "spike_adaptation_pA": parameters.spike_adaptation_pA,
    }
    numpy_voltage, numpy_spikes = simulate_adex_batch(
        currents, initial, dt_ms=dt_ms, parameters=config, step_count=step_count
    )

    model = AdExNeuron(parameters)
    current_matrix = torch.tensor(
        np.tile(currents, (step_count, 1)), dtype=torch.float32
    )
    state = AdExState(
        voltage_mV=torch.tensor(initial, dtype=torch.float32),
        adaptation_pA=torch.zeros(2, dtype=torch.float32),
    )
    with torch.no_grad():
        trace = model.simulate(
            current_matrix, dt_ms=dt_ms, initial_state=state, substeps=1
        )
    np.testing.assert_allclose(
        numpy_voltage, trace.voltage_mV.numpy(), rtol=1e-5, atol=1e-3
    )
    np.testing.assert_array_equal(numpy_spikes, trace.spikes.numpy())


def test_current_level_partitions_keep_repeats_together():
    partitions = _current_level_partitions(
        [30.0, 50.0, 70.0, 90.0, 90.0, 110.0, 130.0]
    )
    assert partitions[90.0] == "train"
    assert set(partitions.values()) == {"train", "validation", "test"}


def test_objective_evaluates_spike_and_voltage_metrics_without_autograd():
    actual_voltage = np.full(100, -65.0, dtype=np.float64)
    actual_voltage[20] = 25.0
    actual_voltage[21] = -65.0
    sweep = DepolarizingSweep(
        specimen_id=10,
        sweep_number=1,
        original_split="train",
        calibration_split="train",
        injected_current_pA=100.0,
        baseline_voltage_mV=-65.0,
        duration_ms=20.0,
        actual_voltage_mV=actual_voltage,
        actual_spike_times_ms=np.asarray([2.0]),
    )
    parameters = {
        "capacitance_pF": 100.0,
        "leak_conductance_nS": 10.0,
        "resting_potential_mV": -65.0,
        "slope_factor_mV": 2.0,
        "exponential_threshold_mV": -50.0,
        "spike_cutoff_mV": -20.0,
        "reset_potential_mV": -65.0,
        "adaptation_coupling_nS": 2.0,
        "adaptation_time_constant_ms": 100.0,
        "spike_adaptation_pA": 20.0,
    }
    report = _evaluate_dataset([sweep], parameters)
    assert report["sweep_count"] == 1
    assert np.isfinite(report["objective"])
    assert report["sweeps"][0]["spike_count_absolute_error"] >= 0



def test_validation_selector_rejects_small_or_negative_improvement():
    defaults = {"threshold": -50.0}
    candidate = {"threshold": -55.0}
    small = select_by_validation(
        {
            "sweep_count": 2,
            "default": {"objective": 4.0},
            "candidate": {"objective": 3.99},
        },
        defaults,
        candidate,
    )
    assert small["status"] == "default_retained"
    assert small["candidate_selected"] is False
    assert small["selected_parameters"] == defaults

    worse = select_by_validation(
        {
            "sweep_count": 2,
            "default": {"objective": 4.0},
            "candidate": {"objective": 4.2},
        },
        defaults,
        candidate,
    )
    assert worse["status"] == "default_retained"
    assert worse["relative_improvement"] < 0


def test_validation_selector_requires_one_percent_and_never_uses_test_data():
    defaults = {"threshold": -50.0}
    candidate = {"threshold": -58.0}
    selected = select_by_validation(
        {
            "sweep_count": 2,
            "default": {
                "objective": 4.0,
                "mean_spike_count_absolute_error": 10.0,
                "mean_subthreshold_voltage_rmse_mV": 5.0,
                "mean_matched_spike_time_mae_ms": 20.0,
            },
            "candidate": {
                "objective": 3.8,
                "mean_spike_count_absolute_error": 8.0,
                "mean_subthreshold_voltage_rmse_mV": 4.0,
                "mean_matched_spike_time_mae_ms": 15.0,
            },
            "test": {"objective": -1000.0},
        },
        defaults,
        candidate,
    )
    assert selected["status"] == "candidate_selected_for_finer_replay"
    assert selected["candidate_selected"] is True
    assert abs(selected["relative_improvement"] - 0.05) < 1e-12
    assert selected["selected_parameters"] == candidate
    assert selected["parameters_applied"] is False


def test_validation_selector_retains_defaults_without_holdout():
    result = select_by_validation(
        {"sweep_count": 0, "default": None, "candidate": None},
        {"threshold": -50.0},
        {"threshold": -60.0},
    )
    assert result["status"] == "insufficient_validation_data"
    assert result["candidate_selected"] is False



def test_validation_metric_guard_rejects_better_objective_with_bad_spike_timing():
    result = select_by_validation(
        {
            "sweep_count": 4,
            "default": {
                "objective": 5.0,
                "mean_spike_count_absolute_error": 7.0,
                "mean_subthreshold_voltage_rmse_mV": 6.0,
                "mean_matched_spike_time_mae_ms": 20.0,
            },
            "candidate": {
                "objective": 2.0,
                "mean_spike_count_absolute_error": 1.0,
                "mean_subthreshold_voltage_rmse_mV": 3.0,
                "mean_matched_spike_time_mae_ms": 300.0,
            },
        },
        {"threshold": -50.0},
        {"threshold": -40.0},
    )
    assert result["status"] == "candidate_rejected_by_validation_metric_guard"
    assert result["candidate_selected"] is False
    assert result["metric_guards"]["spike_timing_not_regressed"] is False


def test_validation_metric_guard_rejects_subthreshold_regression():
    result = select_by_validation(
        {
            "sweep_count": 2,
            "default": {
                "objective": 5.0,
                "mean_spike_count_absolute_error": 10.0,
                "mean_subthreshold_voltage_rmse_mV": 4.0,
                "mean_matched_spike_time_mae_ms": None,
            },
            "candidate": {
                "objective": 2.0,
                "mean_spike_count_absolute_error": 8.0,
                "mean_subthreshold_voltage_rmse_mV": 8.0,
                "mean_matched_spike_time_mae_ms": None,
            },
        },
        {"threshold": -50.0},
        {"threshold": -40.0},
    )
    assert result["candidate_selected"] is False
    assert result["metric_guards"]["subthreshold_voltage_error_not_regressed"] is False
