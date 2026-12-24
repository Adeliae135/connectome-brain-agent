"""Strictly bounded partial AJILE12 neural-array validation, no behavior."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import discover_sources as discovery
from .range_reader import BoundedRangeReader, HOSTS
from data.empirical.human_patchseq.acquire import API, _is_open, _read_json, _require, _safe_url

MANIFEST = Path(__file__).with_name("functional_source_manifest.json")
ROOT = "/acquisition/ElectricalSeries"
ALLOWED = {ROOT + "/data", ROOT + "/starting_time", ROOT + "/channel_conversion"}
WINDOW_SECONDS = 1
N_CHANNELS = 8


def source_pin(pin_index=0):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _require(discovery.discover() == manifest and manifest["raw_bytes_downloaded"] == 0,
             "frozen functional metadata differs")
    source = next(s for s in manifest["sources"] if s["dataset_id"] == "000055")
    _require(source["version"] == "0.261123.1703" and len(source["pins"]) == 2
             and all(p["candidate_access"] == "range_only_candidate" for p in source["pins"]),
             "unexpected range candidate")
    _require(type(pin_index) is int and 0 <= pin_index < len(source["pins"]), "invalid frozen pin index")
    return source, source["pins"][pin_index]


def resolve_url(pin):
    meta = _read_json(f"{API}/assets/{pin['asset_id']}/")
    _require(_is_open(meta) and meta.get("contentSize") == pin["bytes"]
             and meta.get("digest", {}).get("dandi:sha2-256") == pin["sha256"]
             and meta.get("encodingFormat") == "application/x-nwb", "source asset metadata mismatch")
    urls = [u for u in meta["contentUrl"] if urlsplit(u).hostname in HOSTS]
    _require(len(urls) == 1, "expected one public S3 object")
    return _safe_url(urls[0], HOSTS)


def dataset(h5, path, *, optional=False):
    import h5py
    _require(path in ALLOWED, "array outside neural allowlist")
    node = h5
    for i, part in enumerate(path.strip("/").split("/")):
        _require(isinstance(node, h5py.Group), "invalid source group")
        link = node.get(part, getlink=True)
        if link is None and optional and i == len(path.strip("/").split("/")) - 1:
            return None
        _require(isinstance(link, h5py.HardLink), "missing/nonlocal neural field")
        node = node[part]
    _require(isinstance(node, h5py.Dataset) and not node.is_virtual and not node.external
             and node.dtype.kind in "fiu" and node.dtype.itemsize <= 8, "invalid neural dataset storage")
    if node.chunks is not None:
        _require(math.prod(node.chunks) * node.dtype.itemsize <= 64 * 1024 * 1024,
                 "unbounded decompression chunk")
    return node


def window_stats(values):
    _require(values.ndim == 2 and values.size > 0, "invalid neural sample window")
    finite = np.isfinite(values)
    v = values[finite]
    return {
        "sample_positions": values.size, "finite_positions": int(finite.sum()),
        "nan_positions": int(np.isnan(values).sum()), "inf_positions": int(np.isinf(values).sum()),
        "zero_positions": int(np.sum(v == 0)),
        "mean_volts": float(v.mean()) if len(v) else None,
        "rms_volts": float(np.sqrt(np.mean(v*v))) if len(v) else None,
    }


def inspect(h5, *, spectral=False):
    data = dataset(h5, ROOT + "/data")
    time = dataset(h5, ROOT + "/starting_time")
    _require(data.ndim == 2 and 0 < data.shape[1] <= 512 and data.shape[0] >= 2000
             and time.shape in ((), (1,)), "unexpected ECoG data/time dimensions")
    rate = float(time.attrs["rate"])
    _require(math.isfinite(rate) and rate == 500., "expected documented 500Hz")
    unit = data.attrs.get("unit")
    if isinstance(unit, bytes):
        unit = unit.decode("ascii")
    _require(unit in {"volts", "V"}, "unverified physical voltage unit")
    conversion = float(data.attrs["conversion"])
    offset = float(data.attrs.get("offset", 0.))
    _require(math.isfinite(conversion) and conversion != 0 and math.isfinite(offset),
             "invalid voltage conversion")
    nchan = min(N_CHANNELS, data.shape[1])
    scaling = dataset(h5, ROOT + "/channel_conversion", optional=True)
    if scaling is not None:
        _require(scaling.shape == (data.shape[1],), "invalid channel conversion shape")
        gains = np.asarray(scaling[:nchan], dtype=np.float64)
        _require(np.isfinite(gains).all() and np.all(gains != 0), "invalid channel conversion")
    else:
        gains = np.ones(nchan)
    size = int(rate * WINDOW_SECONDS)
    starts = [(data.shape[0] - size) * k // 4 for k in (1, 2, 3)]
    rows = []
    for start in starts:
        value = np.asarray(data[start:start+size, :nchan], dtype=np.float64)
        _require(value.shape == (size, nchan), "unexpected bounded slice shape")
        value = value * conversion * gains[None, :] + offset
        row = {"start_sample": start, "samples": size, "channels": nchan, **window_stats(value)}
        if spectral:
            from .spectral_summary import spectral_summary
            row["spectral"] = spectral_summary(value, rate)
        rows.append(row)
    return {"sampling_rate_hz": rate, "source_shape": list(data.shape), "sampled_windows": rows,
            "finite_positions": sum(r["finite_positions"] for r in rows),
            "sample_positions": sum(r["sample_positions"] for r in rows)}


def run(pin_index=0, *, spectral=False):
    import h5py
    source, pin = source_pin(pin_index)
    url = resolve_url(pin)
    with BoundedRangeReader(url, pin["bytes"]) as reader:
        with h5py.File(reader, mode="r") as h5:
            data = inspect(h5, spectral=spectral)
        accounting = reader.accounting()
    return {"dataset_id": "DANDI:000055", "version": source["version"], "doi": source["doi"],
            "asset_id": pin["asset_id"], "source_file_bytes": pin["bytes"],
            "provider_sha256_metadata": pin["sha256"], "access": "partial_neural_windows",
            "range_accounting": accounting, "neural": data,
            "model_fitted": False, "model_promotion": False,
            "limitations": [
                "Three deterministic one-second windows from the first eight source channels; not full recording.",
                "Source channel identity/location unknown; no behavior, pose, clinical data or time-of-day accessed.",
                "HDF5 metadata/block traffic is bounded; only allowlisted neural array values decoded.",
                "Whole file SHA-256 remains provider metadata, not independently verified full bytes.",
                "Descriptive voltage/availability statistics only, not cognition or clinical interpretation.",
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
