"""Post-hoc passive calibration ablation on the independent Sst cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.empirical.allen_cell_types.characterize import load_specimen
from evaluation.allen_adex_fixed_candidate_replay import read_pinned_json
from evaluation.allen_adex_independent_transfer import (
    SOURCE_ID, TARGET_DONORS, check_target, evaluate_all_sweeps,
)
from evaluation.allen_adex_parameter_fit import COVERAGE_OBJECTIVE, extract_depolarizing_sweeps
from evaluation.allen_passive_calibration import extract_passive_sweeps, fit_passive_parameters

PASSIVE_KEYS = ("capacitance_pF", "leak_conductance_nS", "resting_potential_mV")


def replace_passive(source: dict, passive: dict) -> dict:
    """Copy only the three biological passive parameters; leave spike dynamics frozen."""
    values = {key: float(passive[key]) for key in PASSIVE_KEYS}
    if not all(np.isfinite(v) for v in values.values()) or any(values[k] <= 0 for k in PASSIVE_KEYS[:2]):
        raise ValueError("invalid target passive parameters")
    return {**source, **values}


def evaluate_ablation(manifest: dict, sweeps: dict, frozen: dict, original: dict) -> dict:
    specimen = manifest["specimen_id"]
    check_target(manifest, specimen)
    if (original["specimen_id"] != specimen
            or original["derived_sha256"] != manifest["derived_artifact"]["sha256"]
            or original["acquired_sweeps"] != len(sweeps)):
        raise ValueError("target data differs from locked independent transfer")
    dataset = extract_depolarizing_sweeps(manifest, sweeps)
    ids = sorted(item.sweep_number for item in dataset)
    for c in original["comparison"]["default"], original["comparison"]["candidate"]:
        if ids != sorted(row["sweep_number"] for row in c["sweeps"]):
            raise ValueError("target depolarizing sweeps differ from original experiment")

    # Passive estimation uses only hyperpolarizing training levels.
    measurements = extract_passive_sweeps(manifest, sweeps)
    if not measurements:
        passive = {"status": "no_hyperpolarizing_records", "parameters_applied": False}
    else:
        try:
            passive = fit_passive_parameters(measurements)
        except ValueError as exc:
            passive = {"status": "invalid_passive_fit", "detail": str(exc), "parameters_applied": False}

    out = {
        "specimen_id": specimen,
        "passive_fit": passive,
        "acquired_sweeps": len(sweeps),
        "depolarizing_sweeps": len(dataset),
        "zero_shot": original["comparison"],
        "target_passive_conditions": None,
    }
    if passive["status"] != "candidate_fit_not_applied":
        return out
    # Both conditions receive identical target passive properties.
    try:
        adapted = {
            label: replace_passive(params, passive["candidate_parameters"])
            for label, params in frozen.items()
        }
    except ValueError as exc:
        out["passive_fit"] = {"status": "invalid_passive_fit", "detail": str(exc), "parameters_applied": False}
        return out
    out["target_passive_conditions"] = {
        label: evaluate_all_sweeps(dataset, params) for label, params in adapted.items()
    }
    return out


def analyze(root: Path, source_path: Path, transfer_path: Path, request: dict) -> dict:
    if (request["source_specimen_id"] != SOURCE_ID
            or set(request["target_specimen_ids"]) != set(TARGET_DONORS)
            or len(request["target_specimen_ids"]) != len(TARGET_DONORS)):
        raise ValueError("request differs from preregistered cohort")
    source = read_pinned_json(source_path, request["fit_sha256"])
    prior = read_pinned_json(transfer_path, request["transfer_sha256"])
    original_request = prior["request"]
    for key in ("source_specimen_id", "target_specimen_ids", "target_acquisition_run_id", "source_fit_run_id", "fit_sha256"):
        if original_request[key] != request[key]:
            raise ValueError("request differs from pinned transfer evidence")
    if prior["parameters_applied"] is not False or prior["optimization_performed"] is not False:
        raise ValueError("unexpected adaptive source")
    matches = [s for s in source["specimens"] if s["specimen_id"] == SOURCE_ID]
    if len(matches) != 1:
        raise ValueError("expected one source fit")
    fit = matches[0]
    if (fit["parameters_applied"] is not False
            or fit["optimizer"]["objective_version"] != COVERAGE_OBJECTIVE
            or not fit["model_selection"]["candidate_selected"]
            or fit["model_selection"]["selected_parameters"] != fit["candidate_parameters"]):
        raise ValueError("source fit is not the pinned v2 candidate")
    frozen = {"default": fit["baseline_default_parameters"], "candidate": fit["candidate_parameters"]}
    records = {x["specimen_id"]: x for x in prior["targets"]}
    if set(records) != set(TARGET_DONORS) or len(prior["targets"]) != 4:
        raise ValueError("incomplete prior transfer report")
    results = []
    for i in sorted(TARGET_DONORS):
        manifest, sweeps = load_specimen(root / f"specimen_{i}_derived_sweeps.npz", root / f"specimen_{i}_manifest.json")
        check_target(manifest, i)
        results.append(evaluate_ablation(manifest, sweeps, frozen, records[i]))
    return {
        "schema_version": "1.0",
        "analysis": "retrospective_sst_target_passive_ablation",
        "request": request,
        "parameters_applied": False,
        "depolarizing_optimization_performed": False,
        "targets": results,
        "limitations": [
            "Retrospective diagnostic on previously examined target recordings; not a fresh holdout.",
            "Only target hyperpolarizing training levels estimate C, gL and EL; all spike/adaptation parameters stay frozen.",
            "No candidate selected or applied, no population generalization demonstrated.",
            "Noncommercial research only.",
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target-dir", type=Path, required=True)
    p.add_argument("--source-fit", type=Path, required=True)
    p.add_argument("--prior-transfer", type=Path, required=True)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = analyze(a.target_dir, a.source_fit, a.prior_transfer, json.loads(a.request.read_text()))
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
