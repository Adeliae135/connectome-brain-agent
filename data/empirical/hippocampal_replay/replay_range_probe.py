"""Bounded partial rat CA1 electrical source QC, not replay detection."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import discover_sources as discovery
from . import discover_processed_replay as processed
from data.empirical.human_activity.range_reader import BoundedRangeReader
from data.empirical.human_activity.ajile_range_probe import resolve_url, window_stats
from data.empirical.human_patchseq.acquire import _require

MANIFEST = Path(__file__).with_name("dandi_replay_manifest.json")
FIRST_ID = "4747ee12-4588-4dc9-a9af-cd26575f14b7"
MAX_SERIES = 64
MAX_CHANNELS = 512
MAX_RATE = 100_000
WINDOW_SECONDS = .1
CHANNELS = 4
MAX_CHUNK = 32 * 1024 * 1024


def source_pin():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _require(manifest["raw_bytes_downloaded"] == 0 and discovery.discover() == manifest,
             "frozen source metadata differs")
    s = next(x for x in manifest["sources"] if x["dataset_id"] == "000629")
    _require(s["status"] == "metadata_pins_ready" and s["version"] == "0.240627.0646"
             and len(s["pins"]) == 2 and s["pins"][0]["asset_id"] == FIRST_ID
             and all(p["candidate_access"] == "range_only_candidate" for p in s["pins"]),
             "unexpected range-only scope")
    return s, s["pins"][0]


def figshare_metadata_diagnostic():
    """Public metadata only. Do not change the original access gate."""
    try:
        meta = processed.read_json(processed.URL)
    except (OSError, ValueError):
        return {"status": "public_metadata_unavailable", "raw_bytes_downloaded": 0,
                "file_access_attempted": False}
    _require(isinstance(meta, dict), "expected public article object")
    checks = {
        "article_id_matches": meta.get("id") == processed.ARTICLE,
        "version_matches": meta.get("version") == processed.VERSION,
        "doi_matches": isinstance(meta.get("doi"), str) and meta["doi"].lower() == processed.DOI,
        "published_date_present": bool(meta.get("published_date")),
        "public_true": meta.get("is_public") is True,
        "embargo_false": meta.get("is_embargoed") is False,
        "confidential_false": meta.get("is_confidential") is False,
        "metadata_only_false": meta.get("is_metadata_record") is False,
        "eligible_license": processed.license_label(meta) is not None,
    }
    return {"checks": checks,
            "missing_visibility_fields": [k for k in ("is_public", "is_embargoed", "is_confidential",
                                                     "is_metadata_record") if k not in meta],
            "all_original_checks_pass": all(checks.values()),
            "raw_bytes_downloaded": 0, "file_access_attempted": False}


def group_at(h5, parts):
    import h5py
    node = h5
    for key in parts:
        if not isinstance(node, h5py.Group) or not isinstance(node.get(key, getlink=True), h5py.HardLink):
            return None
        node = node[key]
    return node if isinstance(node, h5py.Group) else None


def typed_series(h5):
    import h5py
    result = []
    # Search only immediate children of standard neural containers.
    for path in (("acquisition",), ("processing", "ecephys", "LFP")):
        parent = group_at(h5, path)
        if parent is None:
            continue
        _require(len(parent) <= MAX_SERIES, "neural container exceeds schema limit")
        for name in sorted(parent.keys()):
            if not isinstance(parent.get(name, getlink=True), h5py.HardLink):
                continue
            node = parent[name]
            if not isinstance(node, h5py.Group):
                continue
            kind = node.attrs.get("neurodata_type")
            if isinstance(kind, bytes):
                kind = kind.decode("ascii", errors="replace")
            if isinstance(kind, str) and kind == "ElectricalSeries":
                fingerprint = hashlib.sha256(("/".join(path)+"/"+name).encode()).hexdigest()
                result.append((fingerprint, node))
    return sorted(result, key=lambda pair: pair[0])


def numeric_dataset(group, name):
    import h5py
    _require(name in {"data", "starting_time", "timestamps", "channel_conversion"}, "non-neural field")
    link = group.get(name, getlink=True)
    if link is None:
        return None
    _require(isinstance(link, h5py.HardLink), "nonlocal neural field")
    node = group[name]
    _require(isinstance(node, h5py.Dataset) and not node.is_virtual and not node.external
             and node.dtype.kind in "fiu" and node.dtype.itemsize <= 8, "unsafe neural array storage")
    if node.chunks is not None:
        _require(math.prod(node.chunks) * node.dtype.itemsize <= MAX_CHUNK, "oversized decompression chunk")
    return node


def inspect(h5):
    candidates = typed_series(h5)
    units = group_at(h5, ("units",))
    unit_schema = {"units_group_present": units is not None,
                   "spike_times_field_present": False, "spike_times_index_field_present": False}
    if units is not None:
        import h5py
        unit_schema["spike_times_field_present"] = isinstance(units.get("spike_times", getlink=True), h5py.HardLink)
        unit_schema["spike_times_index_field_present"] = isinstance(units.get("spike_times_index", getlink=True), h5py.HardLink)
    report = {"electrical_series_candidates": len(candidates), "unit_schema": unit_schema}
    if not candidates:
        return {**report, "status": "no_supported_electrical_series"}
    # Fix a deterministic choice from names before any array values.
    fingerprint, series = candidates[0]
    report["series_path_sha256"] = fingerprint
    data = numeric_dataset(series, "data")
    if data is None or data.ndim != 2 or not 0 < data.shape[1] <= MAX_CHANNELS or data.shape[0] < 2:
        return {**report, "status": "unsupported_electrical_shape"}
    report["source_shape"] = list(data.shape)
    report["dtype"] = str(data.dtype)
    start = numeric_dataset(series, "starting_time")
    timestamps = numeric_dataset(series, "timestamps")
    if start is None or start.shape not in ((), (1,)) or timestamps is not None:
        return {**report, "status": "unsupported_or_explicit_timestamp_axis",
                "timestamp_field_present": timestamps is not None}
    try:
        rate = float(start.attrs["rate"])
        conversion = float(data.attrs["conversion"])
        offset = float(data.attrs.get("offset", 0.))
        unit = data.attrs.get("unit")
        if isinstance(unit, bytes):
            unit = unit.decode("ascii")
    except (KeyError, TypeError, ValueError):
        return {**report, "status": "unverified_rate_or_voltage_conversion"}
    if not (math.isfinite(rate) and 1 <= rate <= MAX_RATE and
            math.isfinite(conversion) and conversion != 0 and math.isfinite(offset) and
            isinstance(unit, str) and unit in {"volts", "V"}):
        return {**report, "status": "unverified_rate_or_voltage_conversion"}
    report["sampling_rate_hz"] = rate
    n = int(rate * WINDOW_SECONDS)
    if n < 1 or n > data.shape[0]:
        return {**report, "status": "insufficient_fixed_window"}
    c = min(CHANNELS, data.shape[1])
    scaling = numeric_dataset(series, "channel_conversion")
    if scaling is not None:
        if scaling.shape != (data.shape[1],):
            return {**report, "status": "unverified_channel_scaling"}
        gains = np.asarray(scaling[:c], dtype=np.float64)
        if not np.isfinite(gains).all() or np.any(gains == 0):
            return {**report, "status": "unverified_channel_scaling"}
    else:
        gains = np.ones(c)
    begin = (data.shape[0]-n)//2
    values = np.asarray(data[begin:begin+n, :c], dtype=np.float64)
    _require(values.shape == (n,c), "bounded slice shape differs")
    values = values * conversion * gains[None,:] + offset
    return {**report, "status": "partial_electrical_window_verified",
            "window": {"start_sample": begin, "samples": n, "channels": c, **window_stats(values)}}


def run():
    import h5py
    source, pin = source_pin()
    url = resolve_url(pin)
    with BoundedRangeReader(url, pin["bytes"]) as reader:
        try:
            with h5py.File(reader, mode="r") as h5:
                neural = inspect(h5)
        except ValueError as exc:
            # Only recognized validation/budget limitations become results.
            code = str(exc)
            if code in {"partial transfer budget exceeded", "oversized single read"}:
                neural = {"status": "strict_range_budget_exceeded"}
            elif code in {"neural container exceeds schema limit", "nonlocal neural field",
                          "unsafe neural array storage", "oversized decompression chunk"}:
                neural = {"status": "unsupported_neural_schema"}
            else:
                raise
        except OSError:
            neural = {"status": "hdf5_open_or_read_unverified"}
        accounting = reader.accounting()
    return {"dataset_id": "DANDI:000629", "version": source["version"],
            "asset_id": pin["asset_id"], "source_file_bytes": pin["bytes"],
            "provider_sha256_metadata": pin["sha256"], "range_accounting": accounting,
            "neural": neural, "figshare_metadata_diagnostic": figshare_metadata_diagnostic(),
            "model_fitted": False, "model_promotion": False,
            "limitations": [
                "One range-only file, at most one fixed 0.1-second four-channel neural window, no full SHA verification.",
                "No behavioral labels, individual spikes, subject fields, electrode coordinates or event detection.",
                "Path fingerprint is not an anatomical identifier; no replay or simulator mechanism validation.",
                "Author-processed alternative remains metadata only regardless of diagnostic outcome.",
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
