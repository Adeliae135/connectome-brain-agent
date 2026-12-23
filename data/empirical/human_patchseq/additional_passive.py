"""Exploratory within-cell held-out negative-current fitting for DANDI 000337.

Retain the exact #329 verified acquisition and #327 quality/split/fit rules.
This is not a donor-independent parameter transfer test. Invalid source pairs
remain rejected; positive steps are reserved for future active-model tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np

from .acquire import (HUMAN_SPECIES, _file_digest, _require, acquire_asset,
                      paired_arrays, square_main_pulse)
from .additional_release import (COHORT, RESPONSE, STIMULUS, clamp_inventory,
                                 resolve_release)
from .calibrate_passive import (MIN_LEVEL_IMPROVEMENT, MAX_LEVEL_RMSE_MV,
                                current_key, inspect_observation, positive_crossings,
                                evaluate_cell)

# Previously verified #329 inventory, immutable cohort; not fit outcomes.
EXPECTED = {
    "1412229e-ca1c-43b7-8a89-89c503698fab": (95, 17, 13, 65, 2604500, 16),
    "14a5bb03-94ad-4adc-aaa5-bf8c63f80326": (123, 56, 14, 53, 7434925, 0),
    "608ca70b-1b3e-4b09-9b18-a9e41330c456": (102, 51, 40, 11, 14885000, 33),
    "a68df04e-72dc-4baa-94e6-7a9489804855": (73, 65, 3, 5, 32782500, 58),
}
INVENTORY_KEYS = ("clamp_pair_inventory", "current_clamp_pairs", "voltage_clamp_pairs",
                  "rejected_pairs", "paired_samples", "candidate_count")


def inspect_nwb(nwb):
    _require(nwb.subject is not None and nwb.subject.species in HUMAN_SPECIES,
             "expected explicitly human NWB specimen")
    responses, response_aux = clamp_inventory(list(nwb.acquisition.values()), RESPONSE)
    stimuli, stimulus_aux = clamp_inventory(list(nwb.stimulus.values()), STIMULUS)
    _require(bool(responses) and responses.keys() == stimuli.keys(), "unpaired clamp inventory")
    counts, rejected, waveform = Counter(), Counter(), Counter()
    samples = 0
    negative, positive = [], []
    zero_level_candidates = 0
    for number in sorted(responses):
        try:
            a, b, rate, kind = paired_arrays(responses[number], stimuli[number])
        except (ValueError, TypeError, AttributeError) as error:
            rejected[type(error).__name__ + ": " + str(error)] += 1
            continue
        samples += len(a)
        counts[kind] += 1
        if kind != "CurrentClampSeries":
            continue
        voltage, current = a*1e3, b*1e12
        _require(np.isfinite(voltage).all() and np.isfinite(current).all(), "nonfinite converted values")
        pulse = square_main_pulse(current, rate)
        waveform[pulse["status"]] += 1
        if pulse["status"] != "candidate":
            continue
        key = current_key(pulse["step_pA"])
        if key < 0:
            negative.append(inspect_observation(voltage, current, rate, pulse, number))
        elif key > 0:
            positive.append({"sweep_number": number, "step_pA": key/1000,
                             **positive_crossings(voltage, rate, pulse)})
        else:
            zero_level_candidates += 1
    inventory = {"clamp_pair_inventory": len(responses),
                 "current_clamp_pairs": counts["CurrentClampSeries"],
                 "voltage_clamp_pairs": counts["VoltageClampSeries"],
                 "rejected_pairs": sum(rejected.values()),
                 "paired_samples": samples, "candidate_count": waveform["candidate"],
                 "rejected_pair_counts": dict(rejected), "response_auxiliary": response_aux,
                 "stimulus_auxiliary": stimulus_aux, "waveform_classification_counts": dict(waveform),
                 "zero_level_candidates": zero_level_candidates}
    _require(inventory["current_clamp_pairs"]+inventory["voltage_clamp_pairs"]+
             inventory["rejected_pairs"] == inventory["clamp_pair_inventory"], "pair accounting mismatch")
    _require(len(negative)+len(positive)+zero_level_candidates == inventory["candidate_count"],
             "candidate accounting mismatch")
    return inventory, negative, positive


def evaluate_asset(path, asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size == asset["bytes"] and _file_digest(path) == asset["sha256"],
             "NWB checksum differs before calibration")
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        inventory, negative, positive = inspect_nwb(io.read())
    _require(tuple(inventory[k] for k in INVENTORY_KEYS) == EXPECTED[asset["asset_id"]],
             "previously verified source inventory differs")
    return {**evaluate_cell(asset, negative, positive), "source_inventory": inventory}


def run(cache_dir):
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    version = resolve_release(cohort)
    _require(set(a["asset_id"] for a in cohort["assets"]) == set(EXPECTED),
             "unexpected calibration cohort")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cells = [evaluate_asset(acquire_asset(a, cache_dir), a) for a in cohort["assets"]]
    return {"dataset_id": "DANDI:000337", "version": cohort["version"], "doi": cohort["doi"],
            "license": cohort["license"], "citation": version["citation"],
            "experiment_role": "exploratory within-cell grouped negative-current calibration only",
            "split_rule": "sorted distinct negative milli-pA levels; interior 1,4,... held out; all repeats stay in same group; positive reserved; no reassignment after quality rejection",
            "engineering_acceptance": {"min_relative_rmse_gain_each_heldout_level": MIN_LEVEL_IMPROVEMENT,
                                       "max_rmse_mV_each_heldout_level": MAX_LEVEL_RMSE_MV,
                                       "all_heldout_levels_present": True, "optimizer_bound_touched": False},
            "cells": cells,
            "limitations": ["Previously inspected cells, not untouched donors or independent cross-release subjects.",
                            "Native observed baseline used as initial condition; no held-out response fitting.",
                            "Failed pairs excluded, not rescued; no spikes fitted or parameters promoted."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir is None:
        with tempfile.TemporaryDirectory(prefix="human-337-passive-") as d:
            report=run(Path(d))
    else:
        report=run(a.cache_dir)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"dataset_id": report["dataset_id"],
                      "statuses": {c["asset_id"]:c["status"] for c in report["cells"]},
                      "heldout_metrics":[{"asset_id":c["asset_id"],
                                          "default":c["heldout_default"]["level_balanced_mean_rmse_mV"],
                                          "fit":c["heldout_fitted"]["level_balanced_mean_rmse_mV"]}
                                         for c in report["cells"] if "heldout_fitted" in c]},indent=2))


if __name__ == "__main__":
    main()
