"""Held-out replay of Allen passive sweeps through the existing AdEx neuron.

This evaluator compares generic default passive parameters with empirical
per-specimen passive candidates. Adaptation is disabled in both runs so this
stage isolates passive membrane calibration; no gradients or model mutation
are used.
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


def _replay_one(
    *,
    voltage: np.ndarray,
    injected_current_pA: float,
    baseline_voltage_mV: float,
    dt_ms: float,
    parameters: AdExParameters,
) -> np.ndarray:
    model = AdExNeuron(parameters)
    sample_count = voltage.size
    current = torch.full(
        (sample_count,),
        float(injected_current_pA),
        dtype=torch.float32,
        device="cpu",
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
    return trace.voltage_mV.detach().cpu().numpy().astype(np.float64)


def _parameters_with_passive_fit(candidate: dict[str, Any]) -> AdExParameters:
    return AdExParameters(
        capacitance_pF=float(candidate["capacitance_pF"]),
        leak_conductance_nS=float(candidate["leak_conductance_nS"]),
        resting_potential_mV=float(candidate["resting_potential_mV"]),
        adaptation_coupling_nS=0.0,
        spike_adaptation_pA=0.0,
    )


def _default_passive_parameters() -> AdExParameters:
    defaults = AdExParameters()
    return AdExParameters(
        capacitance_pF=defaults.capacitance_pF,
        leak_conductance_nS=defaults.leak_conductance_nS,
        resting_potential_mV=defaults.resting_potential_mV,
        slope_factor_mV=defaults.slope_factor_mV,
        exponential_threshold_mV=defaults.exponential_threshold_mV,
        spike_cutoff_mV=defaults.spike_cutoff_mV,
        reset_potential_mV=defaults.reset_potential_mV,
        adaptation_coupling_nS=0.0,
        adaptation_time_constant_ms=defaults.adaptation_time_constant_ms,
        spike_adaptation_pA=0.0,
    )


def replay_passive_specimen(
    manifest: dict[str, Any],
    sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    replay_interval_ms: float = REPLAY_INTERVAL_MS,
) -> dict[str, Any]:
    if replay_interval_ms <= 0:
        raise ValueError("replay_interval_ms must be positive")
    measurements = extract_passive_sweeps(manifest, sweeps)
    fit = fit_passive_parameters(measurements)
    specimen_id = int(manifest["specimen_id"])
    if fit["status"] != "candidate_fit_not_applied":
        return {
            "specimen_id": specimen_id,
            "status": "insufficient_passive_fit",
            "passive_fit": fit,
            "replay": None,
        }

    metadata_by_number = {
        int(item["sweep_number"]): item for item in manifest.get("sweeps", [])
    }
    candidate_parameters = _parameters_with_passive_fit(fit["candidate_parameters"])
    default_parameters = _default_passive_parameters()
    replay_rows = []

    for measurement in measurements:
        if measurement.calibration_split not in {"validation", "test"}:
            continue
        metadata = metadata_by_number[measurement.sweep_number]
        allen = metadata["allen_sweep_metadata"]
        stimulus, response = sweeps[measurement.sweep_number]
        sample_dt_ms = 1000.0 / float(metadata["sampling_rate_hz"])
        selected_start = int(metadata["selected_index_range"][0])
        stimulus_start_ms = (
            float(allen["stimulus_start_time"]) * 1000.0
            - selected_start * sample_dt_ms
        )
        stimulus_duration_ms = float(allen["stimulus_duration"]) * 1000.0
        start = int(round(stimulus_start_ms / sample_dt_ms))
        stop = int(round((stimulus_start_ms + stimulus_duration_ms) / sample_dt_ms))
        baseline_start = max(0, start - int(round(200.0 / sample_dt_ms)))
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(
            np.median(stimulus[start:stop]) - baseline_current
        )
        baseline_voltage = float(np.median(response[baseline_start:start]))

        stride = max(1, int(round(replay_interval_ms / sample_dt_ms)))
        sample_indices = np.arange(start + stride, stop, stride, dtype=np.int64)
        if sample_indices.size < 10:
            raise ValueError(
                f"sweep {measurement.sweep_number} has too few replay samples"
            )
        actual_voltage = np.asarray(response[sample_indices], dtype=np.float64)
        effective_dt_ms = sample_dt_ms * stride
        default_voltage = _replay_one(
            voltage=actual_voltage,
            injected_current_pA=injected_current,
            baseline_voltage_mV=baseline_voltage,
            dt_ms=effective_dt_ms,
            parameters=default_parameters,
        )
        candidate_voltage = _replay_one(
            voltage=actual_voltage,
            injected_current_pA=injected_current,
            baseline_voltage_mV=baseline_voltage,
            dt_ms=effective_dt_ms,
            parameters=candidate_parameters,
        )
        if default_voltage.shape != actual_voltage.shape or candidate_voltage.shape != actual_voltage.shape:
            raise RuntimeError("AdEx replay output shape does not match measured voltage")
        default_error = default_voltage - actual_voltage
        candidate_error = candidate_voltage - actual_voltage
        replay_rows.append({
            "sweep_number": measurement.sweep_number,
            "calibration_split": measurement.calibration_split,
            "original_acquisition_split": measurement.original_split,
            "injected_current_pA": injected_current,
            "sample_interval_ms": effective_dt_ms,
            "sample_count": int(actual_voltage.size),
            "default_rmse_mV": float(np.sqrt(np.mean(np.square(default_error)))),
            "candidate_rmse_mV": float(np.sqrt(np.mean(np.square(candidate_error)))),
            "candidate_minus_default_rmse_mV": float(
                np.sqrt(np.mean(np.square(candidate_error)))
                - np.sqrt(np.mean(np.square(default_error)))
            ),
            "default_mean_bias_mV": float(np.mean(default_error)),
            "candidate_mean_bias_mV": float(np.mean(candidate_error)),
            "default_max_absolute_error_mV": float(np.max(np.abs(default_error))),
            "candidate_max_absolute_error_mV": float(np.max(np.abs(candidate_error))),
        })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {
                "sweep_count": 0,
                "default_mean_rmse_mV": None,
                "candidate_mean_rmse_mV": None,
                "mean_rmse_change_mV": None,
                "candidate_wins": 0,
            }
        default_values = [item["default_rmse_mV"] for item in rows]
        candidate_values = [item["candidate_rmse_mV"] for item in rows]
        return {
            "sweep_count": len(rows),
            "default_mean_rmse_mV": float(np.mean(default_values)),
            "candidate_mean_rmse_mV": float(np.mean(candidate_values)),
            "mean_rmse_change_mV": float(np.mean(candidate_values) - np.mean(default_values)),
            "candidate_wins": sum(
                item["candidate_rmse_mV"] < item["default_rmse_mV"]
                for item in rows
            ),
        }

    validation = [item for item in replay_rows if item["calibration_split"] == "validation"]
    test = [item for item in replay_rows if item["calibration_split"] == "test"]
    return {
        "specimen_id": specimen_id,
        "status": "replayed",
        "passive_fit": fit,
        "replay_configuration": {
            "sample_interval_ms": replay_interval_ms,
            "integration_substeps": 1,
            "device": "cpu",
            "autograd_enabled": False,
            "adaptation_coupling_nS": 0.0,
            "spike_adaptation_pA": 0.0,
            "purpose": "isolate passive parameter changes before fitting AdEx adaptation",
        },
        "validation": summarize(validation),
        "test": summarize(test),
        "sweeps": replay_rows,
        "interpretation": {
            "parameters_applied_to_live_model": False,
            "cell_class_generalization_established": False,
            "limitations": [
                "Only hyperpolarizing Long Square sweeps are replayed.",
                "The comparison disables adaptation in both models to isolate passive parameters.",
                "The fixed 0.1 ms replay interval is a downsampled numerical approximation.",
                "Current-level holdouts are within-cell, not independent-cell validation.",
                "Passive RC parameters may not explain sag or active conductances.",
                "A lower voltage RMSE on passive sweeps does not establish improved spike dynamics.",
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
        specimens.append(replay_passive_specimen(manifest, sweeps))
    if not specimens:
        raise FileNotFoundError(f"no specimen manifests found in {root}")
    report = {
        "schema_version": "1.0",
        "analysis": "allen_adex_passive_parameter_replay",
        "source_dataset": "allen-cell-types",
        "evidence_class": "derived",
        "species": "Mus musculus",
        "specimens": specimens,
        "global_limitations": [
            "The pilot is a selected mouse VISp subset, not a probability sample.",
            "No independent-cell generalization is established.",
            "No model parameters are changed by this analysis.",
            "Allen Institute source terms restrict use to noncommercial research unless written permission is obtained.",
        ],
    }
    Path(output_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Replay held-out Allen passive sweeps through default and calibrated AdEx models."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("allen-adex-passive-replay.json"))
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
