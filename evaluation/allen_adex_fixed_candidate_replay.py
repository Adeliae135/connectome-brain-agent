"""Fixed-parameter Allen AdEx numerical replay; no optimization or promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_adex_parameter_fit import (
    FIT_INTERVAL_MS,
    LEGACY_OBJECTIVE,
    _evaluate_dataset,
    extract_depolarizing_sweeps,
)

INTERVALS_MS = (FIT_INTERVAL_MS, 0.1, 0.05)


def read_pinned_json(path: Path, expected_sha256: str) -> Any:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return json.loads(raw)


def coverage(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = [(row["actual"]["spike_count"], row["predicted"]["spike_count"]) for row in rows]
    return {
        "observed_spikes": sum(a for a, _ in counts),
        "predicted_spikes": sum(p for _, p in counts),
        "ordinal_matched_spikes": sum(min(a, p) for a, p in counts),
        "observed_spiking_sweeps": sum(a > 0 for a, _ in counts),
        "spiking_sweeps_with_no_prediction": sum(a > 0 and p == 0 for a, p in counts),
        "nonspiking_sweeps_with_prediction": sum(a == 0 and p > 0 for a, p in counts),
    }


def replay_fixed(manifest: dict, sweeps: dict, fit: dict) -> dict:
    specimen_id = int(manifest["specimen_id"])
    if fit["specimen_id"] != specimen_id:
        raise ValueError("fit specimen does not match source")
    selection = fit["model_selection"]
    if (selection["candidate_selected"] is not True or
            fit["parameters_applied"] is not False or
            selection["selected_parameters"] != fit["candidate_parameters"]):
        raise ValueError("only a validation-selected, unapplied frozen candidate is eligible")
    parameters = {"default": fit["baseline_default_parameters"], "candidate": fit["candidate_parameters"]}
    objective_version = fit.get("optimizer", {}).get("objective_version", LEGACY_OBJECTIVE)
    runs = []
    for interval in INTERVALS_MS:
        dataset = extract_depolarizing_sweeps(manifest, sweeps, fit_interval_ms=interval)
        partitions = {}
        for split in ("validation", "test"):
            items = [item for item in dataset if item.calibration_split == split]
            original = fit[split]
            expected = [row["sweep_number"] for row in original["default"]["sweeps"]]
            if not items or [item.sweep_number for item in items] != expected:
                raise ValueError(f"held-out sweep identities changed: {split}")
            if len({item.actual_voltage_mV.size for item in items}) != 1:
                raise ValueError(f"unequal sweep lengths would truncate replay: {split}")
            conditions = {}
            for label, config in parameters.items():
                report = _evaluate_dataset(items, config, fit_interval_ms=interval, objective_version=objective_version)
                previous = original[label]["sweeps"]
                if [r["actual"]["spike_count"] for r in report["sweeps"]] != [r["actual"]["spike_count"] for r in previous]:
                    raise ValueError(f"measured spike counts changed: {split}/{label}")
                if interval == FIT_INTERVAL_MS:
                    if ([r["predicted"]["spike_count"] for r in report["sweeps"]] != [r["predicted"]["spike_count"] for r in previous]
                            or not np.isclose(report["objective"], original[label]["objective"], rtol=1e-7, atol=1e-9)):
                        raise ValueError(f"frozen fit replay disagrees at original interval: {split}/{label}")
                report["coverage"] = coverage(report["sweeps"])
                conditions[label] = report
            partitions[split] = conditions
        runs.append({"interval_ms": interval, "partitions": partitions})
    return {
        "specimen_id": specimen_id,
        "parameters_applied": False,
        "optimization_performed": False,
        "objective_version": objective_version,
        "parameters": parameters,
        "runs": runs,
    }


def analyze(input_dir: Path, fit_path: Path, provenance_path: Path, request: dict) -> dict:
    fit_report = read_pinned_json(fit_path, request["fit_sha256"])
    provenance = read_pinned_json(provenance_path, request["provenance_sha256"])
    selected_id = request["specimen_id"]
    fits = [s for s in fit_report["specimens"] if s["specimen_id"] == selected_id]
    sources = [s for s in provenance if s["specimen_id"] == selected_id]
    if len(fits) != 1 or len(sources) != 1:
        raise ValueError("expected one pinned fit and provenance record")
    manifest, sweeps = load_specimen(
        input_dir / f"specimen_{selected_id}_derived_sweeps.npz",
        input_dir / f"specimen_{selected_id}_manifest.json",
    )
    if (manifest["specimen_id"] != selected_id or
            manifest["derived_artifact"]["sha256"] != sources[0]["derived_sha256"] or
            len(sweeps) != sources[0]["acquired_sweeps"]):
        raise ValueError("acquisition data differs from previously verified provenance")
    return {
        "schema_version": "1.0",
        "analysis": "allen_adex_fixed_candidate_numerical_replay",
        "request": request,
        "result": replay_fixed(manifest, sweeps, fits[0]),
        "limitations": [
            "Within-specimen held-out diagnostic only; no parameter selection from test results.",
            "Matched spike timing uses ordinal matching and is undefined with zero matches.",
            "Numerical resolution agreement does not establish biological fidelity.",
            "No parameters applied to live models; noncommercial research only.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.input_dir, args.fit_report, args.provenance, json.loads(args.request.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
