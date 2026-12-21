"""Empirical passive-membrane calibration from Allen mouse current-clamp sweeps.

This is an offline, non-gradient calibration stage. It estimates passive
membrane parameters from hyperpolarizing Long Square recordings and never
mutates AdExParameters or a live neural model.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import curve_fit

from data.empirical.allen_cell_types.characterize import load_specimen

DEFAULT_BASELINE_MS = 200.0
DEFAULT_FIT_WINDOW_MS = 200.0
DEFAULT_STEADY_WINDOW_MS = 100.0
MIN_HYPERPOLARIZING_CURRENT_PA = -20.0


@dataclass(frozen=True)
class PassiveSweep:
    specimen_id: int
    sweep_number: int
    original_split: str
    calibration_split: str
    injected_current_pA: float
    baseline_voltage_mV: float
    steady_voltage_mV: float
    tau_ms: float
    transient_rmse_mV: float
    time_from_onset_ms: np.ndarray
    voltage_from_onset_mV: np.ndarray


def _stimulus_indices(
    metadata: dict[str, Any],
    allen: dict[str, Any],
    sample_count: int,
) -> tuple[int, int, float]:
    dt_ms = 1000.0 / float(metadata["sampling_rate_hz"])
    selected_start = int(metadata["selected_index_range"][0])
    start_ms = float(allen["stimulus_start_time"]) * 1000.0 - selected_start * dt_ms
    duration_ms = float(allen["stimulus_duration"]) * 1000.0
    start = int(round(start_ms / dt_ms))
    stop = int(round((start_ms + duration_ms) / dt_ms))
    if start < 2 or stop > sample_count or stop <= start:
        raise ValueError(f"invalid stimulus window for sweep {metadata['sweep_number']}")
    return start, stop, dt_ms


def _fit_exponential_tau(
    time_ms: np.ndarray,
    voltage_mV: np.ndarray,
    baseline_voltage_mV: float,
) -> tuple[float, float]:
    if time_ms.size < 10 or voltage_mV.size != time_ms.size:
        raise ValueError("insufficient samples for passive transient fit")

    def response(t: np.ndarray, steady_mV: float, tau_ms: float) -> np.ndarray:
        return steady_mV + (baseline_voltage_mV - steady_mV) * np.exp(-t / tau_ms)

    initial_steady = float(np.median(voltage_mV[-max(3, voltage_mV.size // 5):]))
    parameters, _ = curve_fit(
        response,
        time_ms,
        voltage_mV,
        p0=(initial_steady, 10.0),
        bounds=((-150.0, 0.1), (50.0, 500.0)),
        maxfev=10000,
    )
    fitted = response(time_ms, float(parameters[0]), float(parameters[1]))
    rmse = float(np.sqrt(np.mean(np.square(fitted - voltage_mV))))
    return float(parameters[1]), rmse


def _calibration_partitions(current_levels: list[float]) -> dict[float, str]:
    """Create a deterministic task-specific split stratified by current level.

    The acquisition manifest's generic sweep split is preserved separately.
    All sweeps at the same rounded current level remain in one partition.
    The repeating pattern gives 3/1/1 for five levels, 4/1/1 for six,
    and 10/2/2 for fourteen levels.
    """
    ordered = sorted(set(round(float(value), 1) for value in current_levels))
    if len(ordered) < 5:
        return {level: "insufficient_levels" for level in ordered}
    partitions = {}
    for index, level in enumerate(ordered):
        slot = index % 7
        if slot == 2:
            partitions[level] = "validation"
        elif slot == 4:
            partitions[level] = "test"
        else:
            partitions[level] = "train"
    return partitions


def extract_passive_sweeps(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    baseline_ms: float = DEFAULT_BASELINE_MS,
    fit_window_ms: float = DEFAULT_FIT_WINDOW_MS,
    steady_window_ms: float = DEFAULT_STEADY_WINDOW_MS,
    minimum_hyperpolarizing_current_pA: float = MIN_HYPERPOLARIZING_CURRENT_PA,
) -> list[PassiveSweep]:
    """Extract hyperpolarizing Long Square sweeps and fit their passive tau."""
    if baseline_ms <= 0 or fit_window_ms <= 0 or steady_window_ms <= 0:
        raise ValueError("analysis windows must be positive")
    specimen_id = int(manifest["specimen_id"])
    candidates = []
    for metadata in manifest.get("sweeps", []):
        allen = metadata.get("allen_sweep_metadata", {})
        if allen.get("stimulus_name") != "Long Square":
            continue
        sweep_number = int(metadata["sweep_number"])
        if sweep_number not in sweeps:
            raise ValueError(f"manifest references absent sweep {sweep_number}")
        stimulus, voltage = sweeps[sweep_number]
        start, stop, dt_ms = _stimulus_indices(metadata, allen, stimulus.size)
        baseline_start = max(0, start - int(round(baseline_ms / dt_ms)))
        if start - baseline_start < 2:
            continue
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(np.median(stimulus[start:stop]) - baseline_current)
        if injected_current >= minimum_hyperpolarizing_current_pA:
            continue
        baseline_voltage = float(np.median(voltage[baseline_start:start]))
        fit_stop = min(stop, start + int(round(fit_window_ms / dt_ms)))
        stride = max(1, int(round(0.1 / dt_ms)))
        sample_indices = np.arange(start, fit_stop, stride, dtype=np.int64)
        time_from_onset = (sample_indices - start) * dt_ms
        voltage_fit = np.asarray(voltage[sample_indices], dtype=np.float64)
        tau_ms, transient_rmse = _fit_exponential_tau(
            time_from_onset, voltage_fit, baseline_voltage
        )
        steady_start = max(start, stop - int(round(steady_window_ms / dt_ms)))
        steady_voltage = float(np.median(voltage[steady_start:stop]))
        candidates.append({
            "metadata": metadata,
            "sweep_number": sweep_number,
            "injected_current_pA": injected_current,
            "baseline_voltage_mV": baseline_voltage,
            "steady_voltage_mV": steady_voltage,
            "tau_ms": tau_ms,
            "transient_rmse_mV": transient_rmse,
            "time_from_onset_ms": time_from_onset,
            "voltage_from_onset_mV": voltage_fit,
        })

    levels = [round(item["injected_current_pA"], 1) for item in candidates]
    partitions = _calibration_partitions(levels)
    output = []
    for item, level in zip(candidates, levels):
        output.append(PassiveSweep(
            specimen_id=specimen_id,
            sweep_number=item["sweep_number"],
            original_split=str(item["metadata"].get("split", "unknown")),
            calibration_split=partitions[level],
            injected_current_pA=float(item["injected_current_pA"]),
            baseline_voltage_mV=float(item["baseline_voltage_mV"]),
            steady_voltage_mV=float(item["steady_voltage_mV"]),
            tau_ms=float(item["tau_ms"]),
            transient_rmse_mV=float(item["transient_rmse_mV"]),
            time_from_onset_ms=item["time_from_onset_ms"],
            voltage_from_onset_mV=item["voltage_from_onset_mV"],
        ))
    return output


def _linear_fit_r2(observed: np.ndarray, predicted: np.ndarray) -> float | None:
    denominator = float(np.sum(np.square(observed - np.mean(observed))))
    if observed.size < 3 or denominator <= 0:
        return None
    return float(1.0 - np.sum(np.square(observed - predicted)) / denominator)


def fit_passive_parameters(
    measurements: list[PassiveSweep],
    *,
    minimum_train_levels: int = 3,
) -> dict[str, Any]:
    """Estimate EL, gL, C, and tau using only task-specific train current levels."""
    if not measurements:
        raise ValueError("at least one passive sweep is required")
    specimen_ids = {item.specimen_id for item in measurements}
    if len(specimen_ids) != 1:
        raise ValueError("all passive sweeps must belong to one specimen")
    specimen_id = next(iter(specimen_ids))
    train = [item for item in measurements if item.calibration_split == "train"]
    validation = [item for item in measurements if item.calibration_split == "validation"]
    test = [item for item in measurements if item.calibration_split == "test"]
    train_levels = sorted({round(item.injected_current_pA, 1) for item in train})
    all_levels = sorted({round(item.injected_current_pA, 1) for item in measurements})

    if len(train_levels) < minimum_train_levels:
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_training_levels",
            "train_current_level_count": len(train_levels),
            "required_train_current_level_count": minimum_train_levels,
            "all_current_levels_pA": all_levels,
            "calibration_split_counts": {
                "train": len(train), "validation": len(validation), "test": len(test)
            },
            "parameters_applied": False,
        }

    currents = np.asarray([item.injected_current_pA for item in train], dtype=np.float64)
    voltage_deflections = np.asarray([
        item.steady_voltage_mV - item.baseline_voltage_mV for item in train
    ], dtype=np.float64)
    slope, intercept = np.polyfit(currents, voltage_deflections, 1)
    if not math.isfinite(float(slope)) or slope <= 0:
        raise ValueError("passive current-voltage slope must be finite and positive")
    conductance_nS = 1.0 / float(slope)
    input_resistance_mohm = 1000.0 * float(slope)
    tau_ms = float(np.median([item.tau_ms for item in train]))
    capacitance_pF = conductance_nS * tau_ms
    resting_potential_mV = float(np.median([
        item.baseline_voltage_mV for item in train
    ]))
    train_predicted = slope * currents + intercept
    train_r2 = _linear_fit_r2(voltage_deflections, train_predicted)

    def evaluate_holdout(items: list[PassiveSweep]) -> dict[str, Any]:
        if not items:
            return {"sweep_count": 0, "steady_state_rmse_mV": None, "transient_rmse_mV": None}
        steady_errors = []
        transient_errors = []
        for item in items:
            predicted_deflection = item.injected_current_pA / conductance_nS
            observed_deflection = item.steady_voltage_mV - item.baseline_voltage_mV
            steady_errors.append(observed_deflection - predicted_deflection)
            predicted_trace = item.baseline_voltage_mV + predicted_deflection * (
                1.0 - np.exp(-item.time_from_onset_ms / tau_ms)
            )
            transient_errors.extend(
                (item.voltage_from_onset_mV - predicted_trace).tolist()
            )
        return {
            "sweep_count": len(items),
            "steady_state_rmse_mV": float(np.sqrt(np.mean(np.square(steady_errors)))),
            "transient_rmse_mV": float(np.sqrt(np.mean(np.square(transient_errors)))),
        }

    return {
        "specimen_id": specimen_id,
        "status": "candidate_fit_not_applied",
        "parameters_applied": False,
        "candidate_parameters": {
            "resting_potential_mV": resting_potential_mV,
            "leak_conductance_nS": conductance_nS,
            "input_resistance_MOhm": input_resistance_mohm,
            "membrane_time_constant_ms": tau_ms,
            "capacitance_pF": capacitance_pF,
        },
        "fit_quality": {
            "train_current_level_count": len(train_levels),
            "train_sweep_count": len(train),
            "train_current_voltage_r2": train_r2,
            "median_train_transient_fit_rmse_mV": float(np.median([
                item.transient_rmse_mV for item in train
            ])),
            "validation": evaluate_holdout(validation),
            "test": evaluate_holdout(test),
        },
        "calibration_split": {
            "policy": "deterministic current-level-stratified task split; repeated pattern T,T,V,T,X,T,T",
            "unit": "rounded injected current level; all repeats at one level stay together",
            "train_current_levels_pA": sorted({round(item.injected_current_pA, 1) for item in train}),
            "validation_current_levels_pA": sorted({round(item.injected_current_pA, 1) for item in validation}),
            "test_current_levels_pA": sorted({round(item.injected_current_pA, 1) for item in test}),
            "original_acquisition_split_is_preserved": True,
        },
        "interpretation": {
            "model": "single-compartment passive RC approximation",
            "limitations": [
                "hyperpolarizing Long Square responses can contain sag and active conductances not represented by a passive RC model",
                "the estimated leak conductance and capacitance are effective parameters over the selected current range",
                "the task-specific validation/test partitions hold out current levels within the same recorded cell, not independent cells",
                "these parameters are candidates and are not automatically copied into AdExParameters",
            ],
        },
    }


def analyze_passive_specimen(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    measurements = extract_passive_sweeps(manifest, sweeps)
    if not measurements:
        return {
            "specimen_id": int(manifest["specimen_id"]),
            "status": "no_hyperpolarizing_long_square_sweeps",
            "parameters_applied": False,
        }
    report = fit_passive_parameters(measurements)
    report["species"] = manifest.get("specimen_metadata", {}).get("species", "unknown")
    report["brain_area"] = manifest.get("specimen_metadata", {}).get("structure_area_abbrev")
    report["transgenic_line"] = manifest.get("specimen_metadata", {}).get("transgenic_line")
    report["sweep_measurements"] = [
        {
            "sweep_number": item.sweep_number,
            "original_acquisition_split": item.original_split,
            "calibration_split": item.calibration_split,
            "injected_current_pA": item.injected_current_pA,
            "baseline_voltage_mV": item.baseline_voltage_mV,
            "steady_voltage_mV": item.steady_voltage_mV,
            "tau_ms": item.tau_ms,
            "transient_fit_rmse_mV": item.transient_rmse_mV,
        }
        for item in measurements
    ]
    return report


def analyze_directory(input_dir: str | Path, output_path: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    specimens = []
    for manifest_path in sorted(root.glob("specimen_*_manifest.json")):
        specimen_text = manifest_path.name.removeprefix("specimen_").removesuffix("_manifest.json")
        npz_path = root / f"specimen_{specimen_text}_derived_sweeps.npz"
        manifest, sweeps = load_specimen(npz_path, manifest_path)
        specimens.append(analyze_passive_specimen(manifest, sweeps))
    if not specimens:
        raise FileNotFoundError(f"no specimen manifests found in {root}")
    report = {
        "schema_version": "1.0",
        "analysis": "allen_mouse_passive_membrane_calibration",
        "source_dataset": "allen-cell-types",
        "evidence_class": "derived",
        "species": "Mus musculus",
        "specimens": specimens,
        "global_limitations": [
            "This pilot is a selected mouse VISp subset, not a probability sample.",
            "No independent-cell generalization is established by current-level holdouts.",
            "No model parameters are modified by this analysis.",
            "Allen Institute source terms restrict use to noncommercial research unless written permission is obtained.",
        ],
    }
    Path(output_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate passive membrane parameters from Allen mouse Long Square sweeps."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("allen-passive-calibration.json"))
    args = parser.parse_args(argv)
    report = analyze_directory(args.input_dir, args.output)
    for specimen in report["specimens"]:
        print(
            f"specimen={specimen['specimen_id']} status={specimen['status']} "
            f"parameters={specimen.get('candidate_parameters')}"
        )
    print(f"report={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
