"""Derivative-free, staged AdEx parameter fitting from Allen current-clamp data.

Passive parameters are estimated from hyperpolarizing sweeps first. The
exponential threshold is then fitted with adaptation disabled, followed by
adaptation/reset fitting with threshold parameters fixed. Optimization uses
SciPy differential evolution over a NumPy forward simulator; no autograd or
backpropagation is used. Results are candidates and are never applied live.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import differential_evolution

from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_passive_calibration import (
    extract_passive_sweeps,
    fit_passive_parameters,
)

FIT_INTERVAL_MS = 0.2
LEGACY_OBJECTIVE = "v1_legacy"
COVERAGE_OBJECTIVE = "v2_spike_coverage"
SPIKE_THRESHOLD_MV = -20.0
MINIMUM_SPIKE_INTERVAL_MS = 1.0
SPIKE_MASK_HALF_WIDTH_MS = 2.0
MINIMUM_DEPOLARIZING_CURRENT_PA = 20.0

THRESHOLD_BOUNDS = (
    (-80.0, -40.0),  # exponential threshold V_T, mV
    (0.5, 8.0),      # slope factor Delta_T, mV
    (-85.0, -50.0),  # reset potential, mV
)
ADAPTATION_BOUNDS = (
    (-85.0, -50.0),  # reset potential, mV
    (0.0, 15.0),     # adaptation coupling a, nS
    (10.0, 500.0),   # adaptation time constant, ms
    (0.0, 150.0),    # spike-triggered adaptation b, pA
)


@dataclass(frozen=True)
class DepolarizingSweep:
    specimen_id: int
    sweep_number: int
    original_split: str
    calibration_split: str
    injected_current_pA: float
    baseline_voltage_mV: float
    duration_ms: float
    actual_voltage_mV: np.ndarray
    actual_spike_times_ms: np.ndarray


def _current_level_partitions(current_levels: list[float]) -> dict[float, str]:
    ordered = sorted(set(round(float(value), 1) for value in current_levels))
    if len(ordered) < 5:
        return {level: "insufficient_levels" for level in ordered}
    return {
        level: (
            "validation" if index % 7 == 2
            else "test" if index % 7 == 4
            else "train"
        )
        for index, level in enumerate(ordered)
    }


def _measured_spike_times(
    voltage_mV: np.ndarray,
    *,
    dt_ms: float,
    start: int,
    stop: int,
) -> np.ndarray:
    segment = voltage_mV[start:stop]
    crossings = (
        np.flatnonzero(
            (segment[1:] >= SPIKE_THRESHOLD_MV)
            & (segment[:-1] < SPIKE_THRESHOLD_MV)
        ) + start + 1
    )
    accepted = []
    last_time = -np.inf
    for index in crossings:
        time_ms = (int(index) - start) * dt_ms
        if time_ms - last_time >= MINIMUM_SPIKE_INTERVAL_MS:
            accepted.append(time_ms)
            last_time = time_ms
    return np.asarray(accepted, dtype=np.float64)


def extract_depolarizing_sweeps(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    fit_interval_ms: float = FIT_INTERVAL_MS,
) -> list[DepolarizingSweep]:
    if fit_interval_ms <= 0:
        raise ValueError("fit_interval_ms must be positive")
    specimen_id = int(manifest["specimen_id"])
    candidates = []
    for metadata in manifest.get("sweeps", []):
        allen = metadata.get("allen_sweep_metadata", {})
        if allen.get("stimulus_name") != "Long Square":
            continue
        sweep_number = int(metadata["sweep_number"])
        if sweep_number not in sweeps:
            raise ValueError(f"manifest references absent sweep {sweep_number}")
        stimulus, response = sweeps[sweep_number]
        sample_dt_ms = 1000.0 / float(metadata["sampling_rate_hz"])
        selected_start = int(metadata["selected_index_range"][0])
        onset_ms = (
            float(allen["stimulus_start_time"]) * 1000.0
            - selected_start * sample_dt_ms
        )
        duration_ms = float(allen["stimulus_duration"]) * 1000.0
        start = int(round(onset_ms / sample_dt_ms))
        stop = int(round((onset_ms + duration_ms) / sample_dt_ms))
        if start < 2 or stop > response.size or stop <= start:
            raise ValueError(f"invalid stimulus window for sweep {sweep_number}")
        baseline_start = max(0, start - int(round(200.0 / sample_dt_ms)))
        if start - baseline_start < 2:
            continue
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(
            np.median(stimulus[start:stop]) - baseline_current
        )
        if injected_current <= MINIMUM_DEPOLARIZING_CURRENT_PA:
            continue
        baseline_voltage = float(np.median(response[baseline_start:start]))
        actual_spikes = _measured_spike_times(
            response, dt_ms=sample_dt_ms, start=start, stop=stop
        )
        step_count = int(np.floor(duration_ms / fit_interval_ms))
        sample_times = np.arange(1, step_count + 1, dtype=np.float64) * fit_interval_ms
        original_times = np.arange(stop - start, dtype=np.float64) * sample_dt_ms
        actual_voltage = np.interp(
            sample_times,
            original_times,
            np.asarray(response[start:stop], dtype=np.float64),
        )
        candidates.append({
            "metadata": metadata,
            "sweep_number": sweep_number,
            "injected_current_pA": injected_current,
            "baseline_voltage_mV": baseline_voltage,
            "duration_ms": duration_ms,
            "actual_voltage_mV": actual_voltage,
            "actual_spike_times_ms": actual_spikes,
        })

    levels = [round(item["injected_current_pA"], 1) for item in candidates]
    partitions = _current_level_partitions(levels)
    return [
        DepolarizingSweep(
            specimen_id=specimen_id,
            sweep_number=item["sweep_number"],
            original_split=str(item["metadata"].get("split", "unknown")),
            calibration_split=partitions[level],
            injected_current_pA=float(item["injected_current_pA"]),
            baseline_voltage_mV=float(item["baseline_voltage_mV"]),
            duration_ms=float(item["duration_ms"]),
            actual_voltage_mV=item["actual_voltage_mV"],
            actual_spike_times_ms=item["actual_spike_times_ms"],
        )
        for item, level in zip(candidates, levels)
    ]


def simulate_adex_batch(
    currents_pA: np.ndarray,
    initial_voltages_mV: np.ndarray,
    *,
    dt_ms: float,
    parameters: dict[str, float],
    step_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized AdEx forward simulation; one vector element per sweep."""
    currents = np.asarray(currents_pA, dtype=np.float64)
    voltage = np.asarray(initial_voltages_mV, dtype=np.float64).copy()
    if currents.ndim != 1 or voltage.shape != currents.shape:
        raise ValueError("currents and initial voltages must be matching 1-D arrays")
    if dt_ms <= 0 or step_count < 1:
        raise ValueError("dt_ms and step_count must be positive")
    p = parameters
    capacitance = float(p["capacitance_pF"])
    leak = float(p["leak_conductance_nS"])
    resting = float(p["resting_potential_mV"])
    delta = float(p["slope_factor_mV"])
    threshold = float(p["exponential_threshold_mV"])
    cutoff = float(p["spike_cutoff_mV"])
    reset = float(p["reset_potential_mV"])
    coupling = float(p["adaptation_coupling_nS"])
    tau_w = float(p["adaptation_time_constant_ms"])
    spike_adaptation = float(p["spike_adaptation_pA"])
    if capacitance <= 0 or leak <= 0 or delta <= 0 or tau_w <= 0:
        raise ValueError("passive and time-constant parameters must be positive")
    if cutoff <= reset or coupling < 0 or spike_adaptation < 0:
        raise ValueError("invalid spike/reset/adaptation parameters")

    adaptation = np.zeros_like(voltage)
    voltage_trace = np.empty((step_count, currents.size), dtype=np.float64)
    spike_trace = np.zeros((step_count, currents.size), dtype=bool)
    for time_index in range(step_count):
        exponent = np.clip((voltage - threshold) / delta, -50.0, 20.0)
        exponential_current = leak * delta * np.exp(exponent)
        dv = (
            -leak * (voltage - resting)
            + exponential_current
            - adaptation
            + currents
        ) / capacitance
        dw = (coupling * (voltage - resting) - adaptation) / tau_w
        candidate_voltage = voltage + dt_ms * dv
        adaptation = adaptation + dt_ms * dw
        crossing = candidate_voltage >= cutoff
        voltage = np.where(crossing, reset, candidate_voltage)
        adaptation = np.where(
            crossing, adaptation + spike_adaptation, adaptation
        )
        voltage_trace[time_index] = voltage
        spike_trace[time_index] = crossing
    return voltage_trace, spike_trace


def _spike_statistics(times_ms: np.ndarray) -> dict[str, Any]:
    intervals = np.diff(times_ms)
    count = int(times_ms.size)
    return {
        "spike_count": count,
        "interspike_intervals_ms": [float(value) for value in intervals],
        "isi_cv": (
            float(np.std(intervals) / np.mean(intervals))
            if intervals.size >= 2 and np.mean(intervals) > 0 else None
        ),
        "adaptation_index": (
            float((intervals[-1] - intervals[0]) / intervals[0])
            if intervals.size >= 2 and intervals[0] > 0 else None
        ),
    }


def spike_coverage_penalty(actual_count: int, predicted_count: int, duration_ms: float) -> float:
    """Charge unmatched spike counts and undefined timing of one-sided events."""
    unmatched_fraction = abs(actual_count - predicted_count) / max(actual_count, predicted_count, 1)
    one_sided = (actual_count == 0) != (predicted_count == 0)
    return float(unmatched_fraction + (0.5 * min(duration_ms / 100.0, 10.0) if one_sided else 0.0))


def spike_coverage_metrics(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = [(row["actual"]["spike_count"], row["predicted"]["spike_count"]) for row in rows]
    return {
        "observed_spikes": sum(a for a, _ in counts),
        "ordinal_matched_spikes": sum(min(a, p) for a, p in counts),
        "observed_spiking_sweeps": sum(a > 0 for a, _ in counts),
        "missed_spiking_sweeps": sum(a > 0 and p == 0 for a, p in counts),
        "false_spiking_sweeps": sum(a == 0 and p > 0 for a, p in counts),
    }


def _evaluate_dataset(
    dataset: list[DepolarizingSweep],
    parameters: dict[str, float],
    *,
    include_adaptation_terms: bool = True,
    fit_interval_ms: float = FIT_INTERVAL_MS,
    objective_version: str = LEGACY_OBJECTIVE,
) -> dict[str, Any]:
    if objective_version not in (LEGACY_OBJECTIVE, COVERAGE_OBJECTIVE):
        raise ValueError("unknown objective version")
    if not np.isfinite(fit_interval_ms) or fit_interval_ms <= 0:
        raise ValueError("fit_interval_ms must be finite and positive")
    if not dataset:
        return {"sweep_count": 0, "objective": None, "sweeps": []}
    step_count = min(item.actual_voltage_mV.size for item in dataset)
    actual = np.stack(
        [item.actual_voltage_mV[:step_count] for item in dataset], axis=1
    )
    currents = np.asarray(
        [item.injected_current_pA for item in dataset], dtype=np.float64
    )
    baselines = np.asarray(
        [item.baseline_voltage_mV for item in dataset], dtype=np.float64
    )
    predicted_voltage, predicted_spikes = simulate_adex_batch(
        currents,
        baselines,
        dt_ms=fit_interval_ms,
        parameters=parameters,
        step_count=step_count,
    )
    sample_times = (
        np.arange(step_count, dtype=np.float64) + 1.0
    ) * fit_interval_ms
    rows = []
    objective_values = []
    for index, item in enumerate(dataset):
        actual_times = item.actual_spike_times_ms
        predicted_times = (
            np.flatnonzero(predicted_spikes[:, index]).astype(np.float64) + 1.0
        ) * fit_interval_ms
        actual_stats = _spike_statistics(actual_times)
        predicted_stats = _spike_statistics(predicted_times)
        count_error = abs(
            predicted_stats["spike_count"] - actual_stats["spike_count"]
        )
        matched = min(actual_times.size, predicted_times.size)
        spike_time_mae = (
            float(np.mean(np.abs(actual_times[:matched] - predicted_times[:matched])))
            if matched else None
        )
        latency_error = (
            float(abs(actual_times[0] - predicted_times[0]))
            if matched else None
        )
        mask = np.ones(step_count, dtype=bool)
        for spike_time in np.concatenate((actual_times, predicted_times)):
            mask &= np.abs(sample_times - spike_time) > SPIKE_MASK_HALF_WIDTH_MS
        subthreshold_rmse = (
            float(np.sqrt(np.mean(np.square(
                predicted_voltage[mask, index] - actual[mask, index]
            ))))
            if np.any(mask) else None
        )
        terms = [
            3.0 * count_error / max(actual_stats["spike_count"], 1),
            0.5 * (spike_time_mae / 100.0) if spike_time_mae is not None else 0.0,
            0.5 * (latency_error / 100.0) if latency_error is not None else 0.0,
            0.5 * (subthreshold_rmse / 10.0) if subthreshold_rmse is not None else 0.0,
        ]
        coverage_penalty = spike_coverage_penalty(
            actual_stats["spike_count"], predicted_stats["spike_count"], item.duration_ms
        ) if objective_version == COVERAGE_OBJECTIVE else 0.0
        if objective_version == COVERAGE_OBJECTIVE:
            terms.append(coverage_penalty)
        if include_adaptation_terms:
            actual_cv = actual_stats["isi_cv"]
            predicted_cv = predicted_stats["isi_cv"]
            if actual_cv is not None and predicted_cv is not None:
                terms.append(0.5 * abs(actual_cv - predicted_cv))
            actual_adapt = actual_stats["adaptation_index"]
            predicted_adapt = predicted_stats["adaptation_index"]
            if actual_adapt is not None and predicted_adapt is not None:
                terms.append(0.5 * min(abs(actual_adapt - predicted_adapt), 4.0))
        objective_values.append(float(np.sum(terms)))
        rows.append({
            "sweep_number": item.sweep_number,
            "calibration_split": item.calibration_split,
            "original_acquisition_split": item.original_split,
            "injected_current_pA": item.injected_current_pA,
            "actual": actual_stats,
            "predicted": predicted_stats,
            "spike_count_absolute_error": int(count_error),
            "matched_spike_time_mae_ms": spike_time_mae,
            "first_spike_latency_absolute_error_ms": latency_error,
            "subthreshold_voltage_rmse_mV": subthreshold_rmse,
            "spike_coverage_penalty": coverage_penalty,
            "objective": float(np.sum(terms)),
        })
    return {
        "sweep_count": len(rows),
        "objective": float(np.mean(objective_values)),
        "objective_version": objective_version,
        "spike_coverage": spike_coverage_metrics(rows),
        "mean_spike_count_absolute_error": float(np.mean([
            row["spike_count_absolute_error"] for row in rows
        ])),
        "mean_subthreshold_voltage_rmse_mV": float(np.mean([
            row["subthreshold_voltage_rmse_mV"]
            for row in rows if row["subthreshold_voltage_rmse_mV"] is not None
        ])) if any(row["subthreshold_voltage_rmse_mV"] is not None for row in rows) else None,
        "mean_matched_spike_time_mae_ms": float(np.mean([
            row["matched_spike_time_mae_ms"]
            for row in rows if row["matched_spike_time_mae_ms"] is not None
        ])) if any(row["matched_spike_time_mae_ms"] is not None for row in rows) else None,
        "sweeps": rows,
    }


def _parameter_dict(
    passive: dict[str, Any],
    *,
    threshold_mV: float,
    slope_factor_mV: float,
    reset_mV: float,
    adaptation_coupling_nS: float,
    adaptation_tau_ms: float,
    spike_adaptation_pA: float,
) -> dict[str, float]:
    return {
        "capacitance_pF": float(passive["capacitance_pF"]),
        "leak_conductance_nS": float(passive["leak_conductance_nS"]),
        "resting_potential_mV": float(passive["resting_potential_mV"]),
        "slope_factor_mV": float(slope_factor_mV),
        "exponential_threshold_mV": float(threshold_mV),
        "spike_cutoff_mV": SPIKE_THRESHOLD_MV,
        "reset_potential_mV": float(reset_mV),
        "adaptation_coupling_nS": float(adaptation_coupling_nS),
        "adaptation_time_constant_ms": float(adaptation_tau_ms),
        "spike_adaptation_pA": float(spike_adaptation_pA),
    }


def select_by_validation(
    validation_report: dict[str, Any],
    default_parameters: dict[str, float],
    candidate_parameters: dict[str, float],
    *,
    minimum_relative_improvement: float = 0.01,
    count_error_relative_tolerance: float = 0.05,
    subthreshold_relative_tolerance: float = 0.05,
    spike_time_relative_tolerance: float = 0.10,
    spike_time_absolute_tolerance_ms: float = 1.0,
    maximum_unmatched_spike_time_mae_ms: float = 50.0,
    minimum_count_error_improvement_without_baseline_timing: float = 0.10,
    require_spike_coverage: bool = False,
) -> dict[str, Any]:
    """Select a candidate only when the objective and key validation metrics agree.

    The test partition is intentionally not accepted by this function and
    therefore cannot influence model selection.
    """
    if not 0.0 <= minimum_relative_improvement < 1.0:
        raise ValueError("minimum_relative_improvement must be in [0, 1)")
    default_result = validation_report.get("default") if validation_report else None
    candidate_result = validation_report.get("candidate") if validation_report else None
    if not validation_report or validation_report.get("sweep_count", 0) < 1:
        return {
            "status": "insufficient_validation_data",
            "candidate_selected": False,
            "relative_improvement": None,
            "selected_parameters": default_parameters,
            "parameters_applied": False,
        }
    default_objective = default_result.get("objective") if default_result else None
    candidate_objective = candidate_result.get("objective") if candidate_result else None
    if (
        default_objective is None
        or candidate_objective is None
        or not np.isfinite(default_objective)
        or not np.isfinite(candidate_objective)
    ):
        return {
            "status": "invalid_validation_objective",
            "candidate_selected": False,
            "relative_improvement": None,
            "selected_parameters": default_parameters,
            "parameters_applied": False,
        }
    absolute_improvement = float(default_objective - candidate_objective)
    relative_improvement = absolute_improvement / max(abs(float(default_objective)), 1e-8)

    default_count = default_result.get("mean_spike_count_absolute_error")
    candidate_count = candidate_result.get("mean_spike_count_absolute_error")
    count_guard = (
        default_count is not None
        and candidate_count is not None
        and candidate_count <= default_count * (1.0 + count_error_relative_tolerance) + 0.1
    )

    default_voltage = default_result.get("mean_subthreshold_voltage_rmse_mV")
    candidate_voltage = candidate_result.get("mean_subthreshold_voltage_rmse_mV")
    if default_voltage is None and candidate_voltage is None:
        voltage_guard = True
    elif default_voltage is None or candidate_voltage is None:
        voltage_guard = False
    else:
        voltage_guard = (
            candidate_voltage
            <= default_voltage * (1.0 + subthreshold_relative_tolerance) + 0.1
        )

    default_spike_time = default_result.get("mean_matched_spike_time_mae_ms")
    candidate_spike_time = candidate_result.get("mean_matched_spike_time_mae_ms")
    if default_spike_time is None and candidate_spike_time is None:
        timing_guard = True
    elif default_spike_time is not None and candidate_spike_time is None:
        timing_guard = False
    elif default_spike_time is None and candidate_spike_time is not None:
        count_improvement = (
            (default_count - candidate_count) / max(default_count, 1.0)
            if default_count is not None and candidate_count is not None else 0.0
        )
        timing_guard = (
            candidate_spike_time <= maximum_unmatched_spike_time_mae_ms
            and count_improvement >= minimum_count_error_improvement_without_baseline_timing
        )
    else:
        timing_guard = (
            candidate_spike_time
            <= default_spike_time * (1.0 + spike_time_relative_tolerance)
            + spike_time_absolute_tolerance_ms
        )

    guards = {
        "spike_count_error_not_regressed": bool(count_guard),
        "subthreshold_voltage_error_not_regressed": bool(voltage_guard),
        "spike_timing_not_regressed": bool(timing_guard),
    }
    if require_spike_coverage:
        base_coverage = default_result.get("spike_coverage", {})
        candidate_coverage = candidate_result.get("spike_coverage", {})
        observed = base_coverage.get("observed_spiking_sweeps", 0)
        guards["spike_coverage_not_regressed"] = bool(
            observed > 0
            and candidate_coverage.get("observed_spiking_sweeps") == observed
            and candidate_coverage.get("observed_spikes") == base_coverage.get("observed_spikes")
            and candidate_coverage.get("missed_spiking_sweeps") == 0
            and candidate_coverage.get("false_spiking_sweeps", float("inf"))
                <= base_coverage.get("false_spiking_sweeps", -1)
            and candidate_coverage.get("ordinal_matched_spikes", -1)
                >= base_coverage.get("ordinal_matched_spikes", float("inf"))
        )
    objective_improved = relative_improvement >= minimum_relative_improvement
    selected = objective_improved and all(guards.values())
    if selected:
        status = "candidate_selected_for_finer_replay"
    elif objective_improved:
        status = "candidate_rejected_by_validation_metric_guard"
    else:
        status = "default_retained"
    return {
        "status": status,
        "candidate_selected": bool(selected),
        "default_validation_objective": float(default_objective),
        "candidate_validation_objective": float(candidate_objective),
        "absolute_improvement": absolute_improvement,
        "relative_improvement": float(relative_improvement),
        "minimum_relative_improvement": minimum_relative_improvement,
        "metric_guards": guards,
        "selected_parameters": candidate_parameters if selected else default_parameters,
        "parameters_applied": False,
    }


def fit_adex_specimen(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    maxiter: int = 8,
    popsize: int = 5,
    seed: int | None = None,
) -> dict[str, Any]:
    if maxiter < 1 or popsize < 4:
        raise ValueError("maxiter must be >= 1 and popsize must be >= 4")
    specimen_id = int(manifest["specimen_id"])
    passive_measurements = extract_passive_sweeps(manifest, sweeps)
    passive_fit = fit_passive_parameters(passive_measurements)
    if passive_fit["status"] != "candidate_fit_not_applied":
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_passive_fit",
            "passive_fit": passive_fit,
            "parameters_applied": False,
        }
    dataset = extract_depolarizing_sweeps(manifest, sweeps)
    levels = sorted({round(item.injected_current_pA, 1) for item in dataset})
    if len(levels) < 5:
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_depolarizing_current_levels",
            "passive_fit": passive_fit,
            "current_level_count": len(levels),
            "parameters_applied": False,
        }
    train = [item for item in dataset if item.calibration_split == "train"]
    validation = [item for item in dataset if item.calibration_split == "validation"]
    test = [item for item in dataset if item.calibration_split == "test"]
    train_levels = {round(item.injected_current_pA, 1) for item in train}
    if len(train_levels) < 3 or len(train) < 3:
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_depolarizing_training_data",
            "passive_fit": passive_fit,
            "train_current_level_count": len(train_levels),
            "train_sweep_count": len(train),
            "parameters_applied": False,
        }

    passive = passive_fit["candidate_parameters"]
    defaults = {
        "threshold_mV": -50.0,
        "slope_factor_mV": 2.0,
        "reset_mV": -65.0,
        "adaptation_coupling_nS": 2.0,
        "adaptation_tau_ms": 100.0,
        "spike_adaptation_pA": 20.0,
    }
    default_parameters = _parameter_dict(passive, **defaults)
    baseline_train = _evaluate_dataset(train, default_parameters, objective_version=COVERAGE_OBJECTIVE)
    chosen_seed = specimen_id if seed is None else int(seed)

    def threshold_objective(values: np.ndarray) -> float:
        threshold, delta, reset = map(float, values)
        params = _parameter_dict(
            passive,
            threshold_mV=threshold,
            slope_factor_mV=delta,
            reset_mV=reset,
            adaptation_coupling_nS=0.0,
            adaptation_tau_ms=defaults["adaptation_tau_ms"],
            spike_adaptation_pA=0.0,
        )
        result = _evaluate_dataset(
            train, params, include_adaptation_terms=False, objective_version=COVERAGE_OBJECTIVE
        )
        return float(result["objective"])

    threshold_result = differential_evolution(
        threshold_objective,
        bounds=THRESHOLD_BOUNDS,
        maxiter=maxiter,
        popsize=popsize,
        seed=chosen_seed,
        polish=False,
        workers=1,
        updating="immediate",
        tol=0.01,
    )
    fitted_threshold, fitted_delta, fitted_reset = map(
        float, threshold_result.x
    )

    def adaptation_objective(values: np.ndarray) -> float:
        reset, coupling, tau_w, spike_adaptation = map(float, values)
        params = _parameter_dict(
            passive,
            threshold_mV=fitted_threshold,
            slope_factor_mV=fitted_delta,
            reset_mV=reset,
            adaptation_coupling_nS=coupling,
            adaptation_tau_ms=tau_w,
            spike_adaptation_pA=spike_adaptation,
        )
        result = _evaluate_dataset(train, params, include_adaptation_terms=True, objective_version=COVERAGE_OBJECTIVE)
        return float(result["objective"])

    adaptation_result = differential_evolution(
        adaptation_objective,
        bounds=ADAPTATION_BOUNDS,
        maxiter=maxiter,
        popsize=popsize,
        seed=chosen_seed + 1,
        polish=False,
        workers=1,
        updating="immediate",
        tol=0.01,
    )
    fitted_reset, fitted_coupling, fitted_tau, fitted_spike_adaptation = map(
        float, adaptation_result.x
    )
    fitted_parameters = _parameter_dict(
        passive,
        threshold_mV=fitted_threshold,
        slope_factor_mV=fitted_delta,
        reset_mV=fitted_reset,
        adaptation_coupling_nS=fitted_coupling,
        adaptation_tau_ms=fitted_tau,
        spike_adaptation_pA=fitted_spike_adaptation,
    )

    def evaluate_partition(items: list[DepolarizingSweep]) -> dict[str, Any]:
        if not items:
            return {"sweep_count": 0, "default": None, "candidate": None}
        return {
            "sweep_count": len(items),
            "default": _evaluate_dataset(items, default_parameters, objective_version=COVERAGE_OBJECTIVE),
            "candidate": _evaluate_dataset(items, fitted_parameters, objective_version=COVERAGE_OBJECTIVE),
        }

    validation_report = evaluate_partition(validation)
    model_selection = select_by_validation(
        validation_report,
        default_parameters,
        fitted_parameters,
        minimum_relative_improvement=0.01,
        require_spike_coverage=True,
    )
    test_report = evaluate_partition(test)

    return {
        "specimen_id": specimen_id,
        "status": "candidate_fit_not_applied",
        "parameters_applied": False,
        "passive_fit": passive_fit,
        "baseline_default_parameters": default_parameters,
        "candidate_parameters": fitted_parameters,
        "optimizer": {
            "method": "scipy differential_evolution",
            "uses_autograd_or_backpropagation": False,
            "fit_interval_ms": FIT_INTERVAL_MS,
            "objective_version": COVERAGE_OBJECTIVE,
            "maxiter_per_stage": maxiter,
            "popsize": popsize,
            "seed": chosen_seed,
            "threshold_stage": {
                "parameters": ["exponential_threshold_mV", "slope_factor_mV", "reset_potential_mV"],
                "objective": float(threshold_result.fun),
                "function_evaluations": int(threshold_result.nfev),
                "success": bool(threshold_result.success),
                "message": str(threshold_result.message),
            },
            "adaptation_stage": {
                "parameters": ["reset_potential_mV", "adaptation_coupling_nS", "adaptation_time_constant_ms", "spike_adaptation_pA"],
                "objective": float(adaptation_result.fun),
                "function_evaluations": int(adaptation_result.nfev),
                "success": bool(adaptation_result.success),
                "message": str(adaptation_result.message),
            },
        },
        "training": {
            "default": baseline_train,
            "candidate": _evaluate_dataset(train, fitted_parameters, objective_version=COVERAGE_OBJECTIVE),
        },
        "validation": validation_report,
        "test": test_report,
        "model_selection": model_selection,
        "interpretation": {
            "passive_parameters_held_fixed": True,
            "threshold_fitted_before_adaptation": True,
            "current_level_holdouts_within_same_cell": True,
            "limitations": [
                "The optimizer fits one recorded specimen at a time and does not establish cell-class parameters.",
                "The objective combines spike counts, spike timing, unmatched spike coverage, subthreshold voltage, ISI CV, and adaptation index; weights are engineering choices.",
                "Action-potential waveform shape is not fitted by this point-neuron model.",
                "Current-level holdouts are within-cell, not independent-cell validation.",
                "Differential evolution is stochastic but seeded for reproducibility; candidate fit quality must be judged on validation/test, not optimizer success alone.",
                "Candidate parameters are not automatically applied to AdExParameters or a running model.",
                "The validation selector requires at least 1% relative objective improvement; the test partition is never used for selection.",
            ],
        },
    }


def analyze_directory(
    input_dir: str | Path,
    output_path: str | Path,
    *,
    maxiter: int = 8,
    popsize: int = 5,
) -> dict[str, Any]:
    root = Path(input_dir)
    specimens = []
    for manifest_path in sorted(root.glob("specimen_*_manifest.json")):
        specimen_text = manifest_path.name.removeprefix("specimen_").removesuffix("_manifest.json")
        npz_path = root / f"specimen_{specimen_text}_derived_sweeps.npz"
        manifest, sweeps = load_specimen(npz_path, manifest_path)
        specimens.append(
            fit_adex_specimen(manifest, sweeps, maxiter=maxiter, popsize=popsize)
        )
    if not specimens:
        raise FileNotFoundError(f"no specimen manifests found in {root}")
    report = {
        "schema_version": "1.0",
        "analysis": "allen_mouse_staged_adex_parameter_fit",
        "source_dataset": "allen-cell-types",
        "evidence_class": "derived",
        "species": "Mus musculus",
        "specimens": specimens,
        "global_limitations": [
            "The pilot is a selected mouse VISp subset, not a probability sample.",
            "No independent-cell generalization is established.",
            "No parameters are applied to live models.",
            "Allen Institute source terms restrict use to noncommercial research unless written permission is obtained.",
        ],
    }
    Path(output_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit per-specimen AdEx threshold and adaptation parameters from Allen sweeps."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("allen-adex-parameter-fit.json"))
    parser.add_argument("--maxiter", type=int, default=8)
    parser.add_argument("--popsize", type=int, default=5)
    args = parser.parse_args(argv)
    report = analyze_directory(
        args.input_dir, args.output, maxiter=args.maxiter, popsize=args.popsize
    )
    for specimen in report["specimens"]:
        print(
            f"specimen={specimen['specimen_id']} status={specimen['status']} "
            f"candidate={specimen.get('candidate_parameters')}"
        )
    print(f"report={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
