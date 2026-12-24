"""Bounded raw-source QC on frozen human DANDI 000142 pins; no fitting."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np

from . import discover_000142 as discovery
from .acquire import _file_digest, _require, acquire_asset, paired_arrays, square_main_pulse
from .additional_release import RESPONSE, STIMULUS, clamp_inventory

COHORT = Path(__file__).with_name("000142_cohort.json")
SOURCE_TOTAL = 228202999
ONE_SECOND_TOLERANCE = .005
HUMAN = {"homo sapiens", "homo sapiens - human", "human"}


def resolve_manifest():
    pins = json.loads(COHORT.read_text(encoding="utf-8"))
    _require(pins["status"] == "metadata_pins_ready" and pins["raw_bytes_downloaded"] == 0
             and pins["dataset_id"] == discovery.DATASET and pins["version"] == discovery.VERSION
             and pins["selected_groups"] == len(pins["assets"]) == 5
             and pins["planned_bytes"] == SOURCE_TOTAL
             and sum(a["bytes"] for a in pins["assets"]) == SOURCE_TOTAL,
             "unexpected frozen source scope")
    _require(discovery.discover() == pins, "immutable metadata and selection differ")
    return pins


def inspect_nwb(nwb):
    species = getattr(nwb.subject, "species", None)
    _require(isinstance(species, str) and species.casefold() in HUMAN, "expected human NWB source")
    responses, response_aux = clamp_inventory(list(nwb.acquisition.values()), RESPONSE)
    stimuli, stimulus_aux = clamp_inventory(list(nwb.stimulus.values()), STIMULUS)
    _require(bool(responses) and responses.keys() == stimuli.keys(), "unpaired clamp inventory")
    counts, rejected, waveform, candidate_bins = Counter(), Counter(), Counter(), Counter()
    samples = 0
    for number in sorted(responses):
        try:
            voltage_or_current, stimulus, rate, kind = paired_arrays(responses[number], stimuli[number])
            pulse = None
            if kind == "CurrentClampSeries":
                with np.errstate(over="ignore", invalid="ignore"):
                    current_pA = stimulus * 1e12
                _require(np.isfinite(current_pA).all(), "nonfinite pA conversion")
                pulse = square_main_pulse(current_pA, rate)
        except (ValueError, TypeError, AttributeError) as e:
            # Existing validator's exact reason, no raw samples or subject fields.
            rejected[type(e).__name__ + ": " + str(e)] += 1
            continue
        counts[kind] += 1
        samples += len(voltage_or_current)
        if pulse is not None:
            waveform[pulse["status"]] += 1
            if pulse["status"] == "candidate":
                sign = "positive" if pulse["step_pA"] > 0 else "negative"
                duration = "nominal_1s" if abs(pulse["duration_s"] - 1) <= ONE_SECOND_TOLERANCE else "other_duration"
                candidate_bins[f"{duration}_{sign}"] += 1
    _require(sum(counts.values()) + sum(rejected.values()) == len(responses)
             and sum(waveform.values()) == counts["CurrentClampSeries"]
             and sum(candidate_bins.values()) == waveform["candidate"], "pair or candidate accounting differs")
    return {
        "clamp_pair_inventory": len(responses),
        "current_clamp_pairs": counts["CurrentClampSeries"],
        "voltage_clamp_pairs": counts["VoltageClampSeries"],
        "rejected_pair_counts": dict(rejected),
        "paired_samples": samples,
        "candidate_count": waveform["candidate"],
        "waveform_classification_counts": dict(waveform),
        "candidate_duration_sign_counts": dict(candidate_bins),
        "response_auxiliary": response_aux, "stimulus_auxiliary": stimulus_aux,
    }


def inspect_file(path, asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size == asset["bytes"] and _file_digest(path) == asset["sha256"],
             "pinned raw source integrity differs")
    try:
        with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
            inventory = inspect_nwb(io.read())
    except (ValueError, TypeError, AttributeError) as e:
        return {**asset, "source_status": "invalid_source_inventory",
                "source_rejection": type(e).__name__ + ": " + str(e)}
    valid = inventory["current_clamp_pairs"] + inventory["voltage_clamp_pairs"]
    return {**asset, "source_status": "verified" if valid else "no_valid_clamp_pairs",
            "source_inventory": inventory}


def summarize(pins, files):
    _require([{k: f[k] for k in ("asset_id", "bytes", "sha256")} for f in files]
             == pins["assets"], "source result pins differ")
    states = Counter(f["source_status"] for f in files)
    _require(set(states) <= {"verified", "no_valid_clamp_pairs", "invalid_source_inventory"},
             "unexpected source status")
    inventories = [f["source_inventory"] for f in files
                   if f["source_status"] in ("verified", "no_valid_clamp_pairs")]
    keys = ("clamp_pair_inventory", "current_clamp_pairs", "voltage_clamp_pairs",
            "paired_samples", "candidate_count")
    bins = Counter()
    for inv in inventories:
        bins.update(inv["candidate_duration_sign_counts"])
    totals = {
        "bytes": sum(f["bytes"] for f in files),
        "integrity_verified_files": len(files),
        "verified_waveform_files": states["verified"],
        "no_valid_clamp_files": states["no_valid_clamp_pairs"],
        "invalid_source_inventory_files": states["invalid_source_inventory"],
        **{k: sum(i[k] for i in inventories) for k in keys},
        "rejected_pairs": sum(sum(i["rejected_pair_counts"].values()) for i in inventories),
        "candidate_duration_sign_counts": dict(bins),
    }
    _require(totals["bytes"] == pins["planned_bytes"] and
             totals["current_clamp_pairs"] + totals["voltage_clamp_pairs"] + totals["rejected_pairs"]
             == totals["clamp_pair_inventory"] and sum(bins.values()) == totals["candidate_count"],
             "aggregate source accounting differs")
    return {"dataset_id": "DANDI:" + pins["dataset_id"], "version": pins["version"],
            "doi": pins["doi"], "license": pins["license"], "files": files, "totals": totals,
            "model_fitted": False, "model_promotion": False,
            "limitations": [
                "Only source-identified clamp pairs; generic auxiliary data not interpreted.",
                "Waveform shape/sign/duration candidates are not provider protocol or layer labels.",
                "Nominal one-second candidate tolerance is 5 ms, not a fit eligibility test.",
                "No raw waveforms, clinical data or sequence data published; no donor census.",
                "File integrity and waveform validity are distinct; invalid inventories stay visible.",
            ]}


def run(cache_dir):
    pins = resolve_manifest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = [inspect_file(acquire_asset(a, cache_dir), a) for a in pins["assets"]]
    return summarize(pins, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.cache_dir:
        report = run(args.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-000142-") as d:
            report = run(Path(d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
