"""Validate an additional published human Patch-seq release (DANDI 000337).
Only source-identified clamp sweep pairs are analyzed; auxiliary TimeSeries
are counted, not interpreted. No cross-release donor independence is assumed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile

from .acquire import (
    API, HUMAN_SPECIES, HUMAN_SPECIES_ID, MAX_SWEEPS, _file_digest, _is_open,
    _read_json, _require, _series_by_sweep, acquire_asset, paired_arrays,
    square_main_pulse,
)

COHORT = Path(__file__).with_name("additional_cohort.json")
SEED = "20261223-human-000337"
MAX_ASSET_BYTES = 80_000_000
MAX_TOTAL_BYTES = 240_000_000
RESPONSE = {"CurrentClampSeries", "VoltageClampSeries"}
STIMULUS = {"CurrentClampStimulusSeries", "VoltageClampStimulusSeries"}


def select_assets(rows):
    groups = {}
    for row in rows:
        path, size = row["path"], row["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0 < size <= MAX_ASSET_BYTES:
            continue
        group = path.split("/", 1)[0]
        _require(group.startswith("sub-") and "/" in path, "invalid subject group")
        groups.setdefault(group, []).append(row)
    selected = []
    for group in sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        row = min(groups[group], key=lambda r: (r["size"], r["path"]))
        if sum(r["size"] for r in selected) + row["size"] <= MAX_TOTAL_BYTES:
            selected.append(row)
        if len(selected) == 4:
            break
    return selected


def resolve_release(cohort):
    _require((cohort["dataset_id"], cohort["version"], cohort["doi"], cohort["license"]) ==
             ("000337", "0.260917.2218", "10.48324/dandi.000337/0.260917.2218", "spdx:CC-BY-4.0"),
             "unexpected release identity")
    _require((cohort["selection_seed"], cohort["max_asset_bytes"], cohort["max_total_bytes"]) ==
             (SEED, MAX_ASSET_BYTES, MAX_TOTAL_BYTES), "selection policy changed")
    assets = cohort["assets"]
    _require(1 <= len(assets) <= 4 and len({a["asset_id"] for a in assets}) == len(assets),
             "invalid cohort asset count")
    for a in assets:
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", a["asset_id"])
                 and re.fullmatch(r"[0-9a-f]{64}", a["sha256"])
                 and type(a["bytes"]) is int and 0 < a["bytes"] <= MAX_ASSET_BYTES, "invalid pin")
    _require(sum(a["bytes"] for a in assets) <= MAX_TOTAL_BYTES, "total byte budget exceeded")
    root = f"{API}/dandisets/000337/versions/{cohort['version']}"
    version = _read_json(root + "/")
    _require(version.get("identifier") == "DANDI:000337" and version.get("version") == cohort["version"]
             and version.get("doi") == cohort["doi"] and version.get("publishedBy")
             and version.get("license") == [cohort["license"]] and _is_open(version),
             "publication, access or license mismatch")
    summary = version["assetsSummary"]
    _require({s.get("identifier") for s in summary["species"]} == {HUMAN_SPECIES_ID}
             and summary["numberOfFiles"] == 21 and summary["numberOfSubjects"] == 12,
             "release species or inventory mismatch")
    listing = _read_json(root + "/assets/?page_size=100")
    _require(listing.get("next") is None and listing["count"] == len(listing["results"]) == 21,
             "incomplete release inventory")
    chosen = select_assets(listing["results"])
    _require([(a["asset_id"], a["size"]) for a in chosen] ==
             [(a["asset_id"], a["bytes"]) for a in assets], "selection differs from pinned policy")
    return version


def clamp_inventory(series, allowed):
    _require(len(series) <= MAX_SWEEPS, "oversized series inventory")
    selected, auxiliary = [], Counter()
    for s in series:
        name = type(s).__name__
        if name in allowed:
            selected.append(s)
        else:
            # Only the observed generic auxiliary type is supported. Unknown
            # clamp variants must not be dropped as if they were auxiliary.
            _require(name == "TimeSeries", "unexpected non-clamp series type")
            auxiliary[name] += 1
    return _series_by_sweep(selected), dict(auxiliary)


def inspect_nwb(nwb):
    _require(nwb.subject is not None and nwb.subject.species in HUMAN_SPECIES,
             "NWB species is not explicitly human")
    responses, response_aux = clamp_inventory(list(nwb.acquisition.values()), RESPONSE)
    stimuli, stimulus_aux = clamp_inventory(list(nwb.stimulus.values()), STIMULUS)
    _require(bool(responses) and responses.keys() == stimuli.keys(), "unpaired clamp sweep inventory")
    counts, reasons, rejected = Counter(), Counter(), Counter()
    samples = 0
    candidates = []
    for number in sorted(responses):
        response, stimulus = responses[number], stimuli[number]
        try:
            a, b, rate, kind = paired_arrays(response, stimulus)
        except (ValueError, TypeError, AttributeError) as error:
            # Record rejected pairs; never treat invalid sweeps as verified.
            rejected[type(error).__name__ + ": " + str(error)] += 1
            continue
        counts[kind] += 1
        samples += len(a)
        if kind == "CurrentClampSeries":
            pulse = square_main_pulse(b * 1e12, rate)
            reasons[pulse["status"]] += 1
            if pulse["status"] == "candidate":
                candidates.append({"sweep_number": number, "rate_hz": rate, **pulse})
    _require(bool(counts), "no verified clamp pairs")
    return {"clamp_pair_inventory": len(responses), "response_auxiliary": response_aux,
            "stimulus_auxiliary": stimulus_aux, "rejected_pair_counts": dict(rejected),
            "current_clamp_pairs": counts["CurrentClampSeries"],
            "voltage_clamp_pairs": counts["VoltageClampSeries"], "paired_samples": samples,
            "candidate_count": len(candidates), "waveform_classification_counts": dict(reasons),
            "candidate_windows": candidates}


def inspect_file(path, asset):
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size == asset["bytes"] and _file_digest(path) == asset["sha256"],
             "NWB checksum mismatch before interpretation")
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        result = inspect_nwb(io.read())
    return {**asset, **result}


def run(directory):
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    version = resolve_release(cohort)
    directory.mkdir(parents=True, exist_ok=True)
    results = [inspect_file(acquire_asset(a, directory), a) for a in cohort["assets"]]
    fields = ("bytes", "clamp_pair_inventory", "current_clamp_pairs", "voltage_clamp_pairs",
              "paired_samples", "candidate_count")
    return {"dataset_id": "DANDI:000337", "version": cohort["version"], "doi": cohort["doi"],
            "license": cohort["license"], "citation": version["citation"],
            "source_asset_count": 21, "selected_subject_path_groups": len(results),
            "files": results, "totals": {k: sum(r[k] for r in results) for k in fields},
            "limitations": ["Selected within-release subject groups; no verified cross-release donor independence.",
                            "Auxiliary generic TimeSeries are counted but not interpreted.",
                            "Waveform candidates are not provider-verified protocol labels.",
                            "No transcriptomic or morphology data acquired; no model parameter promotion."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.cache_dir is None:
        with tempfile.TemporaryDirectory(prefix="human-patchseq-337-") as directory:
            report = run(Path(directory))
    else:
        report = run(args.cache_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
