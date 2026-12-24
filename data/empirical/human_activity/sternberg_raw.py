"""Bounded 000469 whole-file acquisition and least-privilege neural QC.

Only allowlisted HDF5 spike-time and trial-time/load paths are read.
No stimulus, subject, clinical, coordinates, waveforms, IDs or images.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from . import discover_sources as discovery
from data.empirical.human_patchseq.acquire import API, _file_digest, _is_open, _read_json, _require, acquire_asset

MANIFEST = Path(__file__).with_name("functional_source_manifest.json")
TOTAL_BYTES = 86922496
MAX_UNITS = 2048
MAX_SPIKES = 10_000_000
MAX_TRIALS = 4096
SPIKE_TIMES = "/units/spike_times"
SPIKE_INDEX = "/units/spike_times_index"
START = "/intervals/trials/start_time"
STOP = "/intervals/trials/stop_time"
LOAD = "/intervals/trials/loads"
MAINTENANCE = "/intervals/trials/timestamps_Maintenance"
PROBE = "/intervals/trials/timestamps_Probe"
ALLOWED = {SPIKE_TIMES, SPIKE_INDEX, START, STOP, LOAD, MAINTENANCE, PROBE}


def resolve_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _require(manifest["raw_bytes_downloaded"] == 0 and discovery.discover() == manifest,
             "published metadata differs from frozen manifest")
    source = next(s for s in manifest["sources"] if s["dataset_id"] == "000469")
    pins = source["pins"]
    _require(source["version"] == "0.240123.1806" and len(pins) == 2
             and all(a["candidate_access"] == "bounded_full_file_candidate"
                     and 0 < a["bytes"] <= discovery.MAX_FULL_ASSET_BYTES for a in pins)
             and sum(a["bytes"] for a in pins) == TOTAL_BYTES, "unexpected full-file scope")
    return source


def source_task(asset):
    # Path is used transiently to identify the author-documented session type;
    # the path itself and subject labels are never output.
    meta = _read_json(f"{API}/assets/{asset['asset_id']}/")
    _require(_is_open(meta) and meta.get("contentSize") == asset["bytes"]
             and meta.get("digest", {}).get("dandi:sha2-256") == asset["sha256"]
             and meta.get("encodingFormat") == "application/x-nwb", "asset metadata differs")
    path = meta.get("path")
    _require(isinstance(path, str), "missing source path")
    match = re.search(r"(?:^|[_/.-])ses-([12])(?:[_/.-]|$)", path)
    return {"1": "screening", "2": "sternberg"}.get(match.group(1), "unknown") if match else "unknown"


def read_numeric(h5, path, max_count, kinds):
    import h5py

    _require(path in ALLOWED, "path outside neural/time allowlist")
    node = h5
    for name in path.strip("/").split("/"):
        _require(isinstance(node, h5py.Group) and isinstance(node.get(name, getlink=True), h5py.HardLink),
                 "missing or nonlocal allowlisted field")
        node = node[name]
    _require(isinstance(node, h5py.Dataset) and not node.is_virtual and not node.external
             and node.ndim == 1 and 0 <= node.shape[0] <= max_count and node.dtype.kind in kinds,
             "allowlisted field has invalid shape/type/storage")
    return np.asarray(node[:])


def inspect_units(times, indices):
    _require(times.ndim == indices.ndim == 1 and times.size <= MAX_SPIKES
             and 0 < indices.size <= MAX_UNITS and indices.dtype.kind in "iu"
             and times.dtype.kind == "f", "invalid spike arrays")
    _require(np.all(indices >= 0) and np.all(indices <= times.size),
             "invalid jagged index bounds")
    idx = indices.astype(np.int64)
    _require(np.all(np.diff(idx) >= 0) and idx[-1] == times.size,
             "invalid jagged index ordering or coverage")
    valid, statuses = [], Counter()
    isi_count = isi_under_3ms = valid_spikes = 0
    offsets = np.r_[0, idx]
    for a, b in zip(offsets[:-1], offsets[1:]):
        v = times[a:b]
        if not len(v):
            statuses["empty"] += 1
        elif not np.isfinite(v).all():
            statuses["nonfinite"] += 1
        elif np.any(np.diff(v) <= 0):
            statuses["nonincreasing"] += 1
        else:
            statuses["valid"] += 1
            valid.append(v)
            valid_spikes += len(v)
            delta = np.diff(v)
            isi_count += len(delta)
            isi_under_3ms += int(np.count_nonzero(delta < .003))
    _require(sum(statuses.values()) == len(idx), "unit accounting differs")
    return {
        "declared_units": len(idx), "declared_spike_timestamps": len(times),
        "unit_status_counts": dict(statuses), "valid_units": len(valid),
        "valid_spike_timestamps": valid_spikes, "valid_isi_count": isi_count,
        "isi_under_3ms_count": isi_under_3ms,
    }, valid


def inspect_trials(start, stop):
    _require(start.ndim == stop.ndim == 1 and start.shape == stop.shape
             and 0 < start.size <= MAX_TRIALS, "invalid trial time axes")
    valid = np.isfinite(start) & np.isfinite(stop) & (stop > start)
    # Do not sort or repair source timing; retain only chronological,
    # nonoverlapping intervals relative to previous valid trial.
    last = -np.inf
    for i in range(len(start)):
        if valid[i]:
            if start[i] < last:
                valid[i] = False
            else:
                last = stop[i]
    return valid


def maintenance_stats(start, stop, valid, loads, maintenance, probe, units):
    _require(loads.shape == maintenance.shape == probe.shape == start.shape,
             "invalid task column alignment")
    load_valid = np.isfinite(loads) & np.isin(loads, [1, 2, 3])
    aligned = valid & load_valid & np.isfinite(maintenance) & np.isfinite(probe) & (
        (start <= maintenance) & (maintenance < probe) & (probe <= stop))
    rows = {}
    for level in (1, 2, 3):
        select = aligned & (loads == level)
        begins, ends = maintenance[select], probe[select]
        duration = float(np.sum(ends - begins))
        events = sum(int(np.sum(np.searchsorted(u, ends, side="left")
                               - np.searchsorted(u, begins, side="left"))) for u in units)
        exposures = duration * len(units)
        rows[str(level)] = {
            "valid_trials": len(begins), "maintenance_seconds": duration,
            "unit_trial_pairs": len(begins) * len(units), "spike_count": events,
            "exposure_seconds": exposures, "pooled_rate_hz": events / exposures if exposures else None,
        }
    return {"valid_maintenance_trials": int(aligned.sum()),
            "rejected_maintenance_trials": int(len(start) - aligned.sum()), "by_load": rows}


def inspect_hdf5(h5, task):
    times = read_numeric(h5, SPIKE_TIMES, MAX_SPIKES, "f")
    indices = read_numeric(h5, SPIKE_INDEX, MAX_UNITS, "iu")
    neurons, units = inspect_units(times, indices)
    start = read_numeric(h5, START, MAX_TRIALS, "f")
    stop = read_numeric(h5, STOP, MAX_TRIALS, "f")
    valid = inspect_trials(start, stop)
    result = {
        "task": task, "neural": neurons,
        "trials": {"declared": len(start), "valid": int(valid.sum()), "rejected": int(len(start) - valid.sum())},
        "maintenance": {"status": "not_sternberg_task"},
    }
    if task == "sternberg":
        try:
            loads = read_numeric(h5, LOAD, MAX_TRIALS, "iuf")
            maintenance = read_numeric(h5, MAINTENANCE, MAX_TRIALS, "f")
            probe = read_numeric(h5, PROBE, MAX_TRIALS, "f")
            result["maintenance"] = {"status": "verified", **maintenance_stats(
                start, stop, valid, loads, maintenance, probe, units)}
        except ValueError:
            result["maintenance"] = {"status": "invalid_or_missing_task_columns"}
    elif task == "unknown":
        result["maintenance"] = {"status": "unidentified_task"}
    return result


def inspect_file(path, asset, task):
    import h5py

    _require(path.stat().st_size == asset["bytes"] and _file_digest(path) == asset["sha256"],
             "pinned file integrity differs")
    fields = {k: asset[k] for k in ("asset_id", "bytes", "sha256")}
    try:
        with h5py.File(path, "r") as h5:
            result = inspect_hdf5(h5, task)
    except ValueError as e:
        return {**fields, "source_status": "invalid_neural_or_trial_inventory", "reason": str(e), "task": task}
    return {**fields, "source_status": "verified", **result}


def summarize(source, files):
    _require([{k: f[k] for k in ("asset_id", "bytes", "sha256")} for f in files] ==
             [{k: a[k] for k in ("asset_id", "bytes", "sha256")} for a in source["pins"]],
             "source result pins differ")
    states = Counter(f["source_status"] for f in files)
    _require(set(states) <= {"verified", "invalid_neural_or_trial_inventory"}, "unknown source status")
    valid = [f for f in files if f["source_status"] == "verified"]
    return {
        "dataset_id": "DANDI:000469", "version": source["version"],
        "doi": source["doi"], "license": source["license"], "files": files,
        "totals": {
            "integrity_verified_files": len(files), "bytes": sum(f["bytes"] for f in files),
            "source_status_counts": dict(states), "task_counts": dict(Counter(f["task"] for f in files)),
            "declared_units": sum(f["neural"]["declared_units"] for f in valid),
            "valid_units": sum(f["neural"]["valid_units"] for f in valid),
            "valid_spike_timestamps": sum(f["neural"]["valid_spike_timestamps"] for f in valid),
            "valid_trials": sum(f["trials"]["valid"] for f in valid),
            "verified_sternberg_maintenance_sessions": sum(f["maintenance"]["status"] == "verified" for f in valid),
        },
        "model_fitted": False, "model_promotion": False,
        "limitations": [
            "Units are putative sorted clusters, not a complete neural population or unique donor census.",
            "Task type is author-documented source session metadata; screening is not memory maintenance.",
            "Only strictly ordered finite nonempty spike sequences enter aggregate counts.",
            "No stimulus identity, response, demographics, electrode localization or raw waveform read or published.",
            "Pooled rates are descriptive, not causal evidence, task prediction or model validation.",
        ],
    }


def run(cache_dir):
    source = resolve_manifest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for asset in source["pins"]:
        task = source_task(asset)
        files.append(inspect_file(acquire_asset(asset, cache_dir), asset, task))
    return summarize(source, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    if args.cache_dir:
        report = run(args.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-sternberg-") as d:
            report = run(Path(d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
