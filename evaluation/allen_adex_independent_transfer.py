"""Predeclared independent-cell Sst transfer: frozen source parameters only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_adex_fixed_candidate_replay import read_pinned_json
from evaluation.allen_adex_parameter_fit import (
    COVERAGE_OBJECTIVE,
    FIT_INTERVAL_MS,
    _evaluate_dataset,
    extract_depolarizing_sweeps,
    select_by_validation,
    spike_coverage_metrics,
)

SOURCE_ID = 534141324
TARGET_DONORS = {
    313862306: 313401532,
    475465708: 475196482,
    480171348: 479695219,
    502382506: 502077360,
}


def check_target(manifest: dict, specimen_id: int) -> None:
    meta = manifest["specimen_metadata"]
    if (
        manifest["specimen_id"] != specimen_id
        or int(meta["donor_id"]) != TARGET_DONORS[specimen_id]
        or meta["species"] != "Mus musculus"
        or meta["structure_area_abbrev"] != "VISp"
        or str(meta["structure_layer_name"]) != "6a"
        or meta["transgenic_line"] != "Sst-IRES-Cre"
    ):
        raise ValueError(f"target provenance does not match preregistration: {specimen_id}")


def evaluate_all_sweeps(dataset: list, parameters: dict) -> dict:
    """Group equal sample counts; never truncate longer target sweeps."""
    groups = defaultdict(list)
    for item in dataset:
        groups[item.actual_voltage_mV.size].append(item)
    rows = []
    for group in groups.values():
        rows.extend(_evaluate_dataset(
            group, parameters, objective_version=COVERAGE_OBJECTIVE,
            fit_interval_ms=FIT_INTERVAL_MS,
        )["sweeps"])
    rows.sort(key=lambda row: row["sweep_number"])

    def mean(key: str):
        values = [row[key] for row in rows if row[key] is not None]
        return float(np.mean(values)) if values else None

    return {
        "sweep_count": len(rows),
        "objective": mean("objective"),
        "mean_spike_count_absolute_error": mean("spike_count_absolute_error"),
        "mean_subthreshold_voltage_rmse_mV": mean("subthreshold_voltage_rmse_mV"),
        "mean_matched_spike_time_mae_ms": mean("matched_spike_time_mae_ms"),
        "spike_coverage": spike_coverage_metrics(rows),
        "sweeps": rows,
    }


def evaluate_target(manifest: dict, sweeps: dict, parameters: dict) -> dict:
    specimen_id = manifest["specimen_id"]
    check_target(manifest, specimen_id)
    dataset = extract_depolarizing_sweeps(manifest, sweeps)
    comparison = {
        "sweep_count": len(dataset),
        **{label: evaluate_all_sweeps(dataset, config) for label, config in parameters.items()},
    }
    decision = select_by_validation(
        comparison, parameters["default"], parameters["candidate"],
        require_spike_coverage=True,
    )
    # This is a diagnostic comparison; the selector's parameter choice is
    # intentionally not exported or applied to any model.
    return {
        "specimen_id": specimen_id,
        "donor_id": TARGET_DONORS[specimen_id],
        "acquired_sweeps": len(sweeps),
        "acquisition_counts": manifest.get("sweep_acquisition_counts"),
        "derived_sha256": manifest["derived_artifact"]["sha256"],
        "source_nwb_status": manifest.get("source_nwb", {}).get("status"),
        "source_nwb_sha256": manifest.get("source_nwb", {}).get("sha256"),
        "long_square_sweeps": sum(
            row["allen_sweep_metadata"].get("stimulus_name") == "Long Square"
            for row in manifest["sweeps"]
        ),
        "comparison": comparison,
        "comparative_metrics_passed": decision["candidate_selected"],
        "diagnostic_status": decision["status"],
        "relative_objective_improvement": decision.get("relative_improvement"),
        "metric_guards": decision.get("metric_guards", {}),
    }


def analyze(root: Path, source_path: Path, request: dict) -> dict:
    if request["source_specimen_id"] != SOURCE_ID or set(request["target_specimen_ids"]) != set(TARGET_DONORS) or len(request["target_specimen_ids"]) != 4:
        raise ValueError("request differs from locked source and target IDs")
    source_report = read_pinned_json(source_path, request["fit_sha256"])
    sources = [s for s in source_report["specimens"] if s["specimen_id"] == SOURCE_ID]
    if len(sources) != 1:
        raise ValueError("expected exactly one source fit")
    source = sources[0]
    selection = source["model_selection"]
    if (source["optimizer"]["objective_version"] != COVERAGE_OBJECTIVE
            or source["parameters_applied"] is not False
            or selection["candidate_selected"] is not True
            or selection["selected_parameters"] != source["candidate_parameters"]):
        raise ValueError("source is not the frozen eligible v2 diagnostic candidate")
    parameters = {"default": source["baseline_default_parameters"], "candidate": source["candidate_parameters"]}
    expected = {f"specimen_{i}_manifest.json" for i in TARGET_DONORS}
    if {p.name for p in root.glob("specimen_*_manifest.json")} != expected:
        raise ValueError("target cohort manifest set differs from preregistration")

    results = []
    for specimen_id in sorted(TARGET_DONORS):
        manifest, sweeps = load_specimen(
            root / f"specimen_{specimen_id}_derived_sweeps.npz",
            root / f"specimen_{specimen_id}_manifest.json",
        )
        check_target(manifest, specimen_id)
        results.append(evaluate_target(manifest, sweeps, parameters))
    return {
        "schema_version": "1.0",
        "analysis": "independent_cell_sst_visp6a_frozen_transfer",
        "request": request,
        "objective_version": COVERAGE_OBJECTIVE,
        "fit_interval_ms": FIT_INTERVAL_MS,
        "optimization_performed": False,
        "parameters_applied": False,
        "all_targets_met_comparative_metrics": all(r["comparative_metrics_passed"] for r in results),
        "targets": results,
        "limitations": [
            "Four preselected independent mouse cells, not a representative population sample.",
            "Target current and pre-stimulus measured voltage initialize replay; no target fitting.",
            "Ordinal spike matching does not establish biological spike identity.",
            "Comparative diagnostics never promote or apply parameters; noncommercial research only.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--source-fit", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.target_dir, args.source_fit, json.loads(args.request.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
