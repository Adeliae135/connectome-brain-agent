"""Unchanged held-out neuron model protocol on the verified human 000142 cohort.

Use prior prospective protocol/quality and fixed optimizer without cell-layer
assumptions. Fit only inside each cell and never promote runtime parameters.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from . import raw_000142 as source
from . import prospective_001625 as prior
from . import l1_count_distribution_experiment as distribution
from .acquire import _file_digest, _require, acquire_asset
from .calibrate_passive import evaluate_cell

QC = Path(__file__).with_name("000142_raw_qc.json")


def validate_qc(pins, report):
    _require(report["dataset_id"] == "DANDI:" + pins["dataset_id"]
             and report["version"] == pins["version"] and report["doi"] == pins["doi"]
             and report["license"] == pins["license"], "raw QC release differs")
    files = report["files"]
    _require([{k: f[k] for k in ("asset_id", "bytes", "sha256")} for f in files] == pins["assets"]
             and all(f["source_status"] == "verified" for f in files),
             "raw QC pins or source status differ")
    _require(report["totals"]["integrity_verified_files"] == 5
             and report["totals"]["bytes"] == source.SOURCE_TOTAL
             and report["model_fitted"] is False and report["model_promotion"] is False,
             "unexpected raw QC scope")
    return files


def verify_source_inventory(expected, actual):
    # The prospective fitting adapter must reproduce all raw-source counts
    # and generic waveform classes, before the first fit for this cell.
    fields = ("clamp_pair_inventory", "current_clamp_pairs", "voltage_clamp_pairs",
              "paired_samples", "candidate_count", "rejected_pair_counts",
              "waveform_classification_counts", "response_auxiliary", "stimulus_auxiliary")
    _require(all(expected[k] == actual[k] for k in fields), "source inventory differs from frozen raw QC")


def evaluate_file(path, asset, expected):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size == asset["bytes"] and _file_digest(path) == asset["sha256"],
             "pinned file integrity differs")
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        inventory, negative, positive, active, rows = prior.inspect_nwb(io.read())
    verify_source_inventory(expected["source_inventory"], inventory)
    passive = evaluate_cell(asset, negative, positive)
    preflight = prior.raw.active_preflight(active, passive["status"])
    cell = {**asset, "source_status": "verified", "source_inventory": inventory,
            "passive": passive, "active_preflight": preflight}
    # Generic prediction evaluator has no source/layer-dependent branch.
    # It freezes the heldout predictions before scoring observed counts.
    cell["active_comparison"] = distribution.evaluate(cell, rows)
    return cell


def summarize(pins, expected, cells):
    _require([{k: c[k] for k in ("asset_id", "bytes", "sha256")} for c in cells] == pins["assets"]
             and len(cells) == len(expected), "source results differ from frozen pins")
    for e, c in zip(expected, cells):
        verify_source_inventory(e["source_inventory"], c["source_inventory"])
    passive = Counter(c["passive"]["status"] for c in cells)
    active = Counter(c["active_comparison"]["status"] for c in cells)
    compared = [c["active_comparison"] for c in cells if c["active_comparison"]["status"] == "compared"]
    passed = sum(x["deterministic_fit"]["status"] == "exploratory_active_pass" for x in compared)
    _require(sum(passive.values()) == sum(active.values()) == len(cells), "model evaluation accounting differs")
    m, v = prior.m, prior.voltage
    return {
        "dataset_id": "DANDI:" + pins["dataset_id"], "version": pins["version"],
        "doi": pins["doi"], "license": pins["license"], "cells": cells,
        "summary": {
            "source_verified_files": len(cells), "source_bytes": sum(c["bytes"] for c in cells),
            "passive_statuses": dict(passive), "active_statuses": dict(active),
            "active_compared": len(compared), "deterministic_active_passing": passed,
            "heldout_positive_sweeps": sum(x["heldout_sweeps"] for x in compared),
            "repeated_heldout_levels": sum(x["distribution_scores"]["repeated_heldout_levels"]["levels"] for x in compared),
        },
        "policy": {
            "seed": m.SEED, "search_count": m.SEARCH_COUNT, "refine_count": m.REFINE_COUNT,
            "dt_ms": m.DT_MS, "voltage_weight": v.VOLTAGE_WEIGHT,
            "latency_weight": v.LATENCY_WEIGHT,
            "probabilistic_methods": list(distribution.METHODS),
            "score_weighting": "equal_command_level_then_cell",
            "residuals": "training_in_sample_only", "model_promotion": False,
        },
        "limitations": [
            "Human neocortex; exact layer and molecular identity not corroborated.",
            "Disjoint source asset pins, not established independent donors across releases.",
            "Locked within-cell current-level splits, not unseen-donor transfer.",
            "Existing engineering criteria, no threshold tuning from heldout results.",
            "No stochastic neuron mechanism or new runtime parameters; no model promotion.",
        ],
    }


def run(cache_dir):
    pins = source.resolve_manifest()
    expected = validate_qc(pins, json.loads(QC.read_text(encoding="utf-8")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cells = [evaluate_file(acquire_asset(a, cache_dir), a, e)
             for a, e in zip(pins["assets"], expected)]
    return summarize(pins, expected, cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.cache_dir:
        report = run(args.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-000142-calibration-") as d:
            report = run(Path(d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": report["summary"],
                      "cells": [{k:c[k] for k in ("asset_id","passive","active_preflight","active_comparison")}
                                for c in report["cells"]]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
