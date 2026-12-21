"""Held-out depolarizing replay for empirical AdEx calibration.

This stage keeps passive candidates fixed and evaluates spike timing, firing
rate, ISI statistics, and subthreshold voltage error with adaptation enabled.
It does not optimize parameters or mutate the live model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.adaptive_dynamics import AdExNeuron, AdExParameters
from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_passive_calibration import (
    extract_passive_sweeps,
    fit_passive_parameters,
)

REPLAY_INTERVAL_MS = 0.1
SPIKE_THRESHOLD_MV = -20.0
MINIMUM_SPIKE_INTERVAL_MS = 1.0
SPIKE_MASK_HALF_WIDTH_MS = 2.0
MINIMUM_DEPOLARIZING_CURRENT_PA = 20.0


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


def _spike_times(
    voltage_mV: np.ndarray,
    *,
    dt_ms: float,
    start_index: int,
    stop_index: int,
    threshold_mV: float = SPIKE_THRESHOLD_MV,
    refractory_ms: float = MINIMUM_SPIKE_INTERVAL_MS,
) -> np.ndarray:
    segment = voltage_mV[start_index:stop_index]
    crossings = (
        np.flatnonzero(
            (segment[1:] >= threshold_mV) & (segment[:-1] < threshold_mV)
        ) + start_index + 1
    )
    accepted = []
    last_time_ms = -np.inf
    for index in crossings:
        time_ms = (int(index) - start_index) * dt_ms
        if time_ms - last_time_ms >= refractory_ms:
            accepted.append(time_ms)
            last_time_ms = time_ms
    return np.asarray(accepted, dtype=np.float64)


def _spike_summary(times_ms: np.ndarray, duration_ms: float) -> dict[str, Any]:
    intervals = np.diff(times_ms)
    adaptation = (
        float((intervals[-1] - intervals[0]) / intervals[0])
        if intervals.size >= 2 and intervals[0] > 0 else None
    )
    isi_cv = (
        float(np.std(intervals) / np.mean(intervals))
        if intervals.size >= 2 and np.mean(intervals) > 0 else None
    )
    count = int(times_ms.size)
    return {
        "spike_count": count,
        "firing_rate_hz": float(count / (duration_ms / 1000.0)),
        "spike_times_ms": [float(value) for value in times_ms],
        "interspike_intervals_ms": [float(value) for value in intervals],
        "isi_cv": isi_cv,
        "spike_frequency_adaptation_index": adaptation,
    }


def _simulate(
    current_pA: float,
    baseline_voltage_mV: float,
    sample_count: int,
    dt_ms: float,
    parameters: AdExParameters,
) -> tuple[np.ndarray, np.ndarray]:
    model = AdExNeuron(parameters)
    current = torch.full(
        (sample_count,), float(current_pA), dtype=torch.float32, device="cpu"
    )
    initial_state = model.initial_state(
        1,
        device="cpu",
        dtype=torch.float32,
        initial_voltage_mV=float(baseline_voltage_mV),
        initial_adaptation_pA=0.0,
    )
    with torch.no_grad():
        trace = model.simulate(
            current,
            dt_ms=dt_ms,
            initial_state=initial_state,
            substeps=1,
        )
    return (
        trace.voltage_mV.detach().cpu().numpy().astype(np.float64),
        trace.spikes.detach().cpu().numpy().astype(bool),
    )


def _make_parameters(
    *,
    passive: dict[str, Any] | None,
    adaptation_enabled: bool,
) -> AdExParameters:
    values: dict[str, Any] = {
        "spike_cutoff_mV": SPIKE_THRESHOLD_MV,
        "reset_potential_mV": -65.0,
    }
    if passive is not None:
        values.update({
            "capacitance_pF": float(passive["capacitance_pF"]),
            "leak_conductance_nS": float(passive["leak_conductance_nS"]),
            "resting_potential_mV": float(passive["resting_potential_mV"]),
        })
    if not adaptation_enabled:
        values.update({
            "adaptation_coupling_nS": 0.0,
            "spike_adaptation_pA": 0.0,
        })
    return AdExParameters(**values)


def _subthreshold_rmse(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    sample_times_ms: np.ndarray,
    actual_spikes_ms: np.ndarray,
    predicted_spikes_ms: np.ndarray,
) -> float | None:
    mask = np.ones(actual.size, dtype=bool)
    for spike_time in np.concatenate((actual_spikes_ms, predicted_spikes_ms)):
        mask &= np.abs(sample_times_ms - spike_time) > SPIKE_MASK_HALF_WIDTH_MS
    if not np.any(mask):
        return None
    return float(np.sqrt(np.mean(np.square(predicted[mask] - actual[mask]))))


def _compare_condition(
    *,
    actual_voltage: np.ndarray,
    actual_spikes_ms: np.ndarray,
    predicted_voltage: np.ndarray,
    predicted_spikes: np.ndarray,
    sample_interval_ms: float,
    stimulus_duration_ms: float,
) -> dict[str, Any]:
    predicted_times = (
        np.flatnonzero(predicted_spikes).astype(np.float64) + 1.0
    ) * sample_interval_ms
    actual_summary = _spike_summary(actual_spikes_ms, stimulus_duration_ms)
    predicted_summary = _spike_summary(predicted_times, stimulus_duration_ms)
    matched_count = min(len(actual_spikes_ms), len(predicted_times))
    spike_time_mae = (
        float(np.mean(np.abs(actual_spikes_ms[:matched_count] - predicted_times[:matched_count])))
        if matched_count else None
    )
    sample_times = (np.arange(actual_voltage.size, dtype=np.float64) + 1.0) * sample_interval_ms
    return {
        "actual": actual_summary,
        "predicted": predicted_summary,
        "spike_count_error": int(predicted_summary["spike_count"] - actual_summary["spike_count"]),
        "firing_rate_error_hz": float(
            predicted_summary["firing_rate_hz"] - actual_summary["firing_rate_hz"]
        ),
        "matched_spike_time_mae_ms": spike_time_mae,
        "subthreshold_voltage_rmse_mV": _subthreshold_rmse(
            actual_voltage,
            predicted_voltage,
            sample_times_ms=sample_times,
            actual_spikes_ms=actual_spikes_ms,
            predicted_spikes_ms=predicted_times,
        ),
    }


def replay_depolarizing_specimen(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    replay_interval_ms: float = REPLAY_INTERVAL_MS,
) -> dict[str, Any]:
    if replay_interval_ms <= 0:
        raise ValueError("replay_interval_ms must be positive")
    passive_measurements = extract_passive_sweeps(manifest, sweeps)
    passive_fit = fit_passive_parameters(passive_measurements)
    specimen_id = int(manifest["specimen_id"])
    if passive_fit["status"] != "candidate_fit_not_applied":
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_passive_fit",
            "passive_fit": passive_fit,
            "sweeps": [],
        }

    candidates = []
    metadata_by_number = {
        int(item["sweep_number"]): item for item in manifest.get("sweeps", [])
    }
    for metadata in manifest.get("sweeps", []):
        allen = metadata.get("allen_sweep_metadata", {})
        if allen.get("stimulus_name") != "Long Square":
            continue
        sweep_number = int(metadata["sweep_number"])
        stimulus, response = sweeps[sweep_number]
        sample_dt_ms = 1000.0 / float(metadata["sampling_rate_hz"])
        selected_start = int(metadata["selected_index_range"][0])
        stimulus_start_ms = (
            float(allen["stimulus_start_time"]) * 1000.0
            - selected_start * sample_dt_ms
        )
        duration_ms = float(allen["stimulus_duration"]) * 1000.0
        start = int(round(stimulus_start_ms / sample_dt_ms))
        stop = int(round((stimulus_start_ms + duration_ms) / sample_dt_ms))
        baseline_start = max(0, start - int(round(200.0 / sample_dt_ms)))
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(
            np.median(stimulus[start:stop]) - baseline_current
        )
        if injected_current <= MINIMUM_DEPOLARIZING_CURRENT_PA:
            continue
        candidates.append({
            "metadata": metadata,
            "sweep_number": sweep_number,
            "injected_current_pA": injected_current,
        })

    if not candidates:
        return {
            "specimen_id": specimen_id,
            "status": "no_depolarizing_long_square_sweeps",
            "passive_fit": passive_fit,
            "sweeps": [],
        }
    levels = [round(item["injected_current_pA"], 1) for item in candidates]
    partitions = _current_level_partitions(levels)
    for item, level in zip(candidates, levels):
        item["calibration_split"] = partitions[level]
    if set(partitions.values()) == {"insufficient_levels"}:
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_depolarizing_current_levels",
            "passive_fit": passive_fit,
            "sweeps": [],
        }

    default_parameters = _make_parameters(passive=None, adaptation_enabled=True)
    candidate_parameters = _make_parameters(
        passive=passive_fit["candidate_parameters"], adaptation_enabled=True
    )
    replay_rows = []

    for item in candidates:
        metadata = item["metadata"]
        allen = metadata["allen_sweep_metadata"]
        stimulus, response = sweeps[item["sweep_number"]]
        sample_dt_ms = 1000.0 / float(metadata["sampling_rate_hz"])
        selected_start = int(metadata["selected_index_range"][0])
        stimulus_start_ms = (
            float(allen["stimulus_start_time"]) * 1000.0
            - selected_start * sample_dt_ms
        )
        duration_ms = float(allen["stimulus_duration"]) * 1000.0
        start = int(round(stimulus_start_ms / sample_dt_ms))
        stop = int(round((stimulus_start_ms + duration_ms) / sample_dt_ms))
        baseline_start = max(0, start - int(round(200.0 / sample_dt_ms)))
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(
            np.median(stimulus[start:stop]) - baseline_current
        )
        baseline_voltage = float(np.median(response[baseline_start:start]))
        stride = max(1, int(round(replay_interval_ms / sample_dt_ms)))
        sample_indices = np.arange(start + stride, stop, stride, dtype=np.int64)
        if sample_indices.size < 10:
            raise ValueError(f"sweep {item['sweep_number']} has too few replay samples")
        actual_voltage = np.asarray(response[sample_indices], dtype=np.float64)
        sample_interval_ms = sample_dt_ms * stride
        actual_spikes = _spike_times(
            response,
            dt_ms=sample_dt_ms,
            start_index=start,
            stop_index=stop,
        )
        default_voltage, default_spikes = _simulate(
            injected_current,
            baseline_voltage,
            actual_voltage.size,
            sample_interval_ms,
            default_parameters,
        )
        candidate_voltage, candidate_spikes = _simulate(
            injected_current,
            baseline_voltage,
            actual_voltage.size,
            sample_interval_ms,
            candidate_parameters,
        )
        replay_rows.append({
            "sweep_number": item["sweep_number"],
            "calibration_split": item["calibration_split"],
            "original_acquisition_split": metadata.get("split", "unknown"),
            "injected_current_pA": injected_current,
            "sample_interval_ms": sample_interval_ms,
            "default": _compare_condition(
                actual_voltage=actual_voltage,
                actual_spikes_ms=actual_spikes,
                predicted_voltage=default_voltage,
                predicted_spikes=default_spikes,
                sample_interval_ms=sample_interval_ms,
                stimulus_duration_ms=duration_ms,
            ),
            "passive_calibrated": _compare_condition(
                actual_voltage=actual_voltage,
                actual_spikes_ms=actual_spikes,
                predicted_voltage=candidate_voltage,
                predicted_spikes=candidate_spikes,
                sample_interval_ms=sample_interval_ms,
                stimulus_duration_ms=duration_ms,
            ),
        })

    def summarize(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
        if not rows:
            return {
                "sweep_count": 0,
                "mean_spike_count_absolute_error": None,
                "mean_firing_rate_absolute_error_hz": None,
                "mean_matched_spike_time_mae_ms": None,
                "mean_subthreshold_voltage_rmse_mV": None,
            }
        values = [item[condition] for item in rows]
        spike_time_errors = [
            item["matched_spike_time_mae_ms"]
            for item in values if item["matched_spike_time_mae_ms"] is not None
        ]
        voltage_errors = [
            item["subthreshold_voltage_rmse_mV"]
            for item in values if item["subthreshold_voltage_rmse_mV"] is not None
        ]
        return {
            "sweep_count": len(rows),
            "mean_spike_count_absolute_error": float(np.mean([
                abs(item["spike_count_error"]) for item in values
            ])),
            "mean_firing_rate_absolute_error_hz": float(np.mean([
                abs(item["firing_rate_error_hz"]) for item in values
            ])),
            "mean_matched_spike_time_mae_ms": (
                float(np.mean(spike_time_errors)) if spike_time_errors else None
            ),
            "mean_subthreshold_voltage_rmse_mV": (
                float(np.mean(voltage_errors)) if voltage_errors else None
            ),
        }

    def partition_summary(partition: str) -> dict[str, Any]:
        rows = [item for item in replay_rows if item["calibration_split"] == partition]
        return {
            "sweep_count": len(rows),
            "default": summarize(rows, "default"),
            "passive_calibrated": summarize(rows, "passive_calibrated"),
        }

    return {
        "specimen_id": specimen_id,
        "status": "replayed",
        "passive_fit": passive_fit,
        "replay_configuration": {
            "sample_interval_target_ms": replay_interval_ms,
            "spike_threshold_mV": SPIKE_THRESHOLD_MV,
            "minimum_spike_interval_ms": MINIMUM_SPIKE_INTERVAL_MS,
            "spike_mask_half_width_ms": SPIKE_MASK_HALF_WIDTH_MS,
            "adaptation_enabled": True,
            "adaptation_parameters": {
                "coupling_nS": 2.0,
                "time_constant_ms": 100.0,
                "spike_adaptation_pA": 20.0,
            },
            "autograd_enabled": False,
            "parameters_applied_to_live_model": False,
        },
        "training": partition_summary("train"),
        "validation": partition_summary("validation"),
        "test": partition_summary("test"),
        "sweeps": replay_rows,
        "interpretation": {
            "limitations": [
                "This is a replay baseline, not an optimized AdEx fit.",
                "The same default adaptation parameters are used in both conditions.",
                "Spike shape is not modeled; voltage RMSE excludes a fixed window around detected spikes.",
                "Spike timing is quantized to the effective replay interval.",
                "Current-level holdouts are within-cell, not independent-cell validation.",
                "A passive fit does not guarantee correct spike threshold or adaptation.",
            ],
        },
    }


def analyze_directory(input_dir: str | Path, output_path: str | Path) -> dict[str, Any]:
    root = Path(input_dir)
    specimens = []
    for manifest_path in sorted(root.glob("specimen_*_manifest.json")):
        specimen_text = manifest_path.name.removeprefix("specimen_").removesuffix("_manifest.json")
        npz_path = root / f"specimen_{specimen_text}_derived_sweeps.npz"
        manifest, sweeps = load_specimen(npz_path, manifest_path)
        specimens.append(replay_depolarizing_specimen(manifest, sweeps))
    if not specimens:
        raise FileNotFoundError(f"no specimen manifests found in {root}")
    report = {
        "schema_version": "1.0",
        "analysis": "allen_adex_depolarizing_replay",
        "source_dataset": "allen-cell-types",
        "evidence_class": "derived",
        "species": "Mus musculus",
        "specimens": specimens,
        "global_limitations": [
            "This is a selected mouse VISp pilot, not a probability sample.",
            "No independent-cell generalization is established.",
            "No model parameters are modified or optimized.",
            "Allen Institute source terms restrict use to noncommercial research unless written permission is obtained.",
        ],
    }
    Path(output_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay depolarizing Allen sweeps through default and passive-calibrated AdEx."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("allen-adex-depolarizing-replay.json"))
    args = parser.parse_args(argv)
    report = analyze_directory(args.input_dir, args.output)
    for specimen in report["specimens"]:
        print(
            f"specimen={specimen['specimen_id']} status={specimen['status']} "
            f"validation={specimen.get('validation')} test={specimen.get('test')}"
        )
    print(f"report={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
