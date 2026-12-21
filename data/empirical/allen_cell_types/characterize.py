"""Protocol-aware characterization of acquired Allen Cell Types current-clamp sweeps.

The report is descriptive: it preserves specimen identity and provenance,
uses the recorded stimulus waveform, and does not label the first sampled
spiking current as a continuous rheobase estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SPIKE_THRESHOLD_MV = -20.0
MINIMUM_SPIKE_INTERVAL_MS = 1.0
TARGET_PROTOCOL = "Long Square"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_specimen(npz_path: str | Path, manifest_path: str | Path) -> tuple[dict[str, Any], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Load one specimen and validate its manifest, hashes, and sweep arrays."""
    npz_file = Path(npz_path)
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != "allen-cell-types":
        raise ValueError("unsupported dataset_id")
    if manifest.get("species_filter") != "mouse":
        raise ValueError("this pilot loader accepts mouse specimens only")
    specimen_id = int(manifest["specimen_id"])
    expected_hash = manifest.get("derived_artifact", {}).get("sha256")
    if not expected_hash or _sha256(npz_file) != expected_hash:
        raise ValueError(f"derived NPZ SHA-256 mismatch for specimen {specimen_id}")

    sweeps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with np.load(npz_file, allow_pickle=False) as arrays:
        expected_numbers = {int(item["sweep_number"]) for item in manifest.get("sweeps", [])}
        actual_numbers = {
            int(key.split("_")[1])
            for key in arrays.files
            if key.endswith("_stimulus_pA")
        }
        if actual_numbers != expected_numbers:
            raise ValueError("NPZ sweep IDs do not match manifest sweep IDs")
        for sweep_number in sorted(expected_numbers):
            stimulus_key = f"sweep_{sweep_number}_stimulus_pA"
            response_key = f"sweep_{sweep_number}_response_mV"
            if stimulus_key not in arrays or response_key not in arrays:
                raise ValueError(f"sweep {sweep_number} is missing stimulus or response")
            stimulus = np.asarray(arrays[stimulus_key], dtype=np.float64).copy()
            response = np.asarray(arrays[response_key], dtype=np.float64).copy()
            if stimulus.ndim != 1 or response.ndim != 1 or stimulus.size != response.size:
                raise ValueError(f"sweep {sweep_number} has invalid array shapes")
            if stimulus.size < 3 or not np.isfinite(stimulus).all() or not np.isfinite(response).all():
                raise ValueError(f"sweep {sweep_number} contains invalid samples")
            sweeps[sweep_number] = (stimulus, response)
    return manifest, sweeps


def _crossing_spike_times(voltage_mV: np.ndarray, dt_ms: float, start: int, stop: int,
                          threshold_mV: float, refractory_ms: float) -> np.ndarray:
    segment = voltage_mV[start:stop]
    crossings = np.flatnonzero((segment[1:] >= threshold_mV) & (segment[:-1] < threshold_mV)) + start + 1
    accepted: list[int] = []
    last_time = -math.inf
    for index in crossings:
        time_ms = index * dt_ms
        if time_ms - last_time >= refractory_ms:
            accepted.append(int(index))
            last_time = time_ms
    return np.asarray(accepted, dtype=np.int64) * dt_ms


def characterize_long_square(manifest: dict[str, Any],
                             sweeps: dict[int, tuple[np.ndarray, np.ndarray]],
                             *, threshold_mV: float = SPIKE_THRESHOLD_MV,
                             refractory_ms: float = MINIMUM_SPIKE_INTERVAL_MS) -> dict[str, Any]:
    """Compute per-sweep f-I, spike timing, adaptation, and baseline summaries."""
    specimen_id = int(manifest["specimen_id"])
    results: list[dict[str, Any]] = []
    metadata_by_number = {int(item["sweep_number"]): item for item in manifest["sweeps"]}

    for sweep_number, metadata in sorted(metadata_by_number.items()):
        allen = metadata.get("allen_sweep_metadata", {})
        if allen.get("stimulus_name") != TARGET_PROTOCOL:
            continue
        if sweep_number not in sweeps:
            raise ValueError(f"manifest references absent sweep {sweep_number}")
        stimulus, voltage = sweeps[sweep_number]
        sampling_rate_hz = float(metadata["sampling_rate_hz"])
        dt_ms = 1000.0 / sampling_rate_hz
        selected_start = int(metadata["selected_index_range"][0])
        stimulus_start_s = float(allen["stimulus_start_time"])
        stimulus_duration_s = float(allen["stimulus_duration"])
        stimulus_start_ms = stimulus_start_s * 1000.0 - selected_start * dt_ms
        stimulus_end_ms = stimulus_start_ms + stimulus_duration_s * 1000.0
        start = int(round(stimulus_start_ms / dt_ms))
        stop = int(round(stimulus_end_ms / dt_ms))
        if start < 2 or stop > stimulus.size or stop <= start:
            raise ValueError(f"sweep {sweep_number} stimulus window is outside selected samples")

        # Use the 200 ms immediately preceding the stimulus, not the first
        # 200 ms of the recording. The latter can include settling transients
        # or drift when the stimulus begins later in the sweep.
        baseline_start = max(0, start - int(round(200.0 / dt_ms)))
        if start - baseline_start < 2:
            raise ValueError(f"sweep {sweep_number} has insufficient pre-stimulus baseline")
        baseline_current = float(np.median(stimulus[baseline_start:start]))
        injected_current = float(np.median(stimulus[start:stop]) - baseline_current)
        baseline_voltage = float(np.median(voltage[baseline_start:start]))
        stimulus_voltage = voltage[start:stop]
        spike_times_absolute = _crossing_spike_times(
            voltage, dt_ms, start, stop, threshold_mV, refractory_ms
        )
        spike_times_relative = spike_times_absolute - start * dt_ms
        intervals = np.diff(spike_times_relative)
        adaptation = None
        if intervals.size >= 2 and intervals[0] > 0:
            adaptation = float((intervals[-1] - intervals[0]) / intervals[0])
        isi_cv = None
        if intervals.size >= 2 and float(np.mean(intervals)) > 0:
            isi_cv = float(np.std(intervals, ddof=0) / np.mean(intervals))
        duration_ms = stimulus_end_ms - stimulus_start_ms
        spike_count = int(spike_times_relative.size)
        results.append({
            "sweep_number": sweep_number,
            "split": metadata["split"],
            "sampling_rate_hz": sampling_rate_hz,
            "dt_ms": dt_ms,
            "stimulus_start_ms_from_selected_origin": stimulus_start_ms,
            "stimulus_duration_ms": duration_ms,
            "injected_current_pA": injected_current,
            "baseline_voltage_mV": baseline_voltage,
            "stimulus_voltage_median_mV": float(np.median(stimulus_voltage)),
            "stimulus_voltage_min_mV": float(np.min(stimulus_voltage)),
            "stimulus_voltage_max_mV": float(np.max(stimulus_voltage)),
            "spike_threshold_mV": threshold_mV,
            "spike_times_ms_from_stimulus_onset": [float(value) for value in spike_times_relative],
            "spike_count": spike_count,
            "firing_rate_hz": float(spike_count / (duration_ms / 1000.0)),
            "interspike_intervals_ms": [float(value) for value in intervals],
            "isi_cv": isi_cv,
            "spike_frequency_adaptation_index": adaptation,
        })

    positive_levels = [item for item in results if item["injected_current_pA"] > 0]
    first_spiking = [
        item for item in positive_levels if item["spike_count"] > 0
    ]
    observed_first_spiking_current = (
        min(item["injected_current_pA"] for item in first_spiking)
        if first_spiking else None
    )
    return {
        "specimen_id": specimen_id,
        "species": manifest.get("specimen_metadata", {}).get("species", "unknown"),
        "brain_area": manifest.get("specimen_metadata", {}).get("structure_area_abbrev"),
        "layer": manifest.get("specimen_metadata", {}).get("structure_layer_name"),
        "transgenic_line": manifest.get("specimen_metadata", {}).get("transgenic_line"),
        "protocol": TARGET_PROTOCOL,
        "spike_detection": {
            "method": "upward voltage threshold crossing",
            "threshold_mV": threshold_mV,
            "minimum_interspike_interval_ms": refractory_ms,
        },
        "sweep_count": len(results),
        "observed_first_spiking_current_pA": observed_first_spiking_current,
        "observed_first_spiking_current_is_continuous_rheobase": False,
        "sweeps": results,
        "limitations": [
            "The first observed spiking current is bounded by the tested current steps and is not a continuous rheobase estimate.",
            "This report characterizes one recorded specimen, not a population of the transgenic line.",
            "Sweep-level train/validation/test splits can contain recordings from the same cell in multiple partitions.",
            "The fixed -20 mV threshold and 1 ms refractory period affect detected spike counts.",
            "Only Long Square sweeps are included; other stimulus protocols are retained in the source NPZ but not summarized here.",
        ],
    }


def analyze_directory(input_dir: str | Path, output_path: str | Path,
                      *, threshold_mV: float = SPIKE_THRESHOLD_MV) -> dict[str, Any]:
    root = Path(input_dir)
    reports = []
    for manifest_path in sorted(root.glob("specimen_*_manifest.json")):
        specimen_id = manifest_path.name.removeprefix("specimen_").removesuffix("_manifest.json")
        npz_path = root / f"specimen_{specimen_id}_derived_sweeps.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"missing derived sweep artifact: {npz_path}")
        manifest, sweeps = load_specimen(npz_path, manifest_path)
        reports.append(characterize_long_square(manifest, sweeps, threshold_mV=threshold_mV))
    if not reports:
        raise FileNotFoundError(f"no specimen manifests found in {root}")
    output = {
        "schema_version": "1.0",
        "analysis": "allen_mouse_long_square_characterization",
        "dataset_id": "allen-cell-types",
        "source_artifacts": [report["specimen_id"] for report in reports],
        "specimens": reports,
        "evidence": {
            "evidence_class": "derived",
            "species": "Mus musculus",
            "transformation": "Allen Cell Types NWB sweeps converted to pA/mV, then Long Square current-clamp summary metrics",
        },
        "limitations": [
            "Allen Cell Types mouse recordings are not human or whole-brain measurements.",
            "The pilot specimen selection is not a probability sample.",
            "Allen Institute terms currently mark this workflow noncommercial research only unless written permission is obtained.",
        ],
    }
    Path(output_path).write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Characterize acquired Allen mouse Long Square sweeps.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("allen-current-clamp-report.json"))
    parser.add_argument("--spike-threshold-mv", type=float, default=SPIKE_THRESHOLD_MV)
    args = parser.parse_args(argv)
    if not math.isfinite(args.spike_threshold_mv):
        parser.error("--spike-threshold-mv must be finite")
    report = analyze_directory(args.input_dir, args.output, threshold_mV=args.spike_threshold_mv)
    for specimen in report["specimens"]:
        print(
            f"specimen={specimen['specimen_id']} "
            f"long_square_sweeps={specimen['sweep_count']} "
            f"first_spiking_current_pA={specimen['observed_first_spiking_current_pA']}"
        )
    print(f"report={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
