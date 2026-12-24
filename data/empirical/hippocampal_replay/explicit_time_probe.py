"""Strict local timestamp and voltage QC on the previously verified CA1 schema."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import replay_range_probe as prior
from data.empirical.human_activity.range_reader import BoundedRangeReader
from data.empirical.human_activity.ajile_range_probe import resolve_url, window_stats
from data.empirical.human_patchseq.acquire import _require

REFERENCE = Path(__file__).with_name("first_range_schema_qc.json")
MAX_TIME_POINTS = 10_001
DURATION_SECONDS = .1
REL_INTERVAL_TOL = .01
ABS_INTERVAL_TOL = 1.e-9
MAX_RATE = 100_000


def local_time_window(values):
    """A fixed local timestamp block; never infer whole-record clock regularity."""
    t = np.asarray(values, dtype=np.float64)
    if t.ndim != 1 or not 2 <= t.size <= MAX_TIME_POINTS or not np.isfinite(t).all():
        return {"status": "invalid_local_timestamps"}
    delta = np.diff(t)
    if not np.isfinite(delta).all() or np.any(delta <= 0):
        return {"status": "nonincreasing_local_timestamps"}
    dt = float(np.median(delta))
    if not 1./MAX_RATE <= dt <= 1.:
        return {"status": "irregular_or_unbounded_local_clock"}
    rate = 1./dt
    variation = float(np.max(np.abs(delta-dt)))
    result = {"timestamp_points": int(t.size), "median_interval_seconds": dt,
              "local_rate_hz": rate, "maximum_interval_deviation_seconds": variation}
    if not math.isfinite(rate) or not 1 <= rate <= MAX_RATE or variation > max(ABS_INTERVAL_TOL, REL_INTERVAL_TOL*dt):
        return {**result, "status": "irregular_or_unbounded_local_clock"}
    n = int(round(DURATION_SECONDS*rate))
    if n < 2 or n+1 > t.size or n > MAX_TIME_POINTS-1:
        return {**result, "status": "insufficient_local_time_coverage"}
    begin = (t.size-n-1)//2
    span = float(t[begin+n]-t[begin])
    if abs(span-DURATION_SECONDS) > max(dt, REL_INTERVAL_TOL*DURATION_SECONDS):
        return {**result, "status": "local_duration_mismatch"}
    return {**result, "status": "ready", "relative_start_sample": begin, "samples": n,
            "window_interval_duration_seconds": span}


def inspect_explicit(h5, expected):
    previous = prior.inspect(h5)
    _require(previous == expected, "previous source schema not reproduced")
    candidates = prior.typed_series(h5)
    _require(len(candidates) == 1 and candidates[0][0] == expected["series_path_sha256"],
             "prior ElectricalSeries path no longer unique")
    _, series = candidates[0]
    data = prior.numeric_dataset(series, "data")
    ts = prior.numeric_dataset(series, "timestamps")
    if ts is None or ts.ndim != 1 or ts.shape[0] != data.shape[0]:
        return {"status": "timestamp_shape_mismatch"}
    unit = ts.attrs.get("unit")
    if isinstance(unit, bytes):
        unit = unit.decode("ascii", errors="replace")
    if not isinstance(unit, str) or unit not in {"seconds", "second", "s"}:
        return {"status": "timestamp_unit_not_verified"}
    count = min(MAX_TIME_POINTS, ts.shape[0])
    offset = (ts.shape[0]-count)//2
    t = np.asarray(ts[offset:offset+count], dtype=np.float64)
    timeline = local_time_window(t)
    result = {"source_shape": list(data.shape), "dtype": str(data.dtype),
              "series_path_sha256": expected["series_path_sha256"], "local_time": timeline}
    if timeline["status"] != "ready":
        return {**result, "status": "insufficient_explicit_time_axis"}
    try:
        conversion = float(data.attrs["conversion"])
        dc_offset = float(data.attrs.get("offset", 0.))
        unit = data.attrs.get("unit")
        if isinstance(unit, bytes):
            unit = unit.decode("ascii")
    except (KeyError, TypeError, ValueError):
        return {**result, "status": "unverified_voltage_conversion"}
    if not (math.isfinite(conversion) and conversion != 0 and math.isfinite(dc_offset)
            and isinstance(unit, str) and unit in {"volts", "V"}):
        return {**result, "status": "unverified_voltage_conversion"}
    c = min(prior.CHANNELS, data.shape[1])
    scaling = prior.numeric_dataset(series, "channel_conversion")
    if scaling is not None:
        if scaling.shape != (data.shape[1],):
            return {**result, "status": "unverified_channel_scaling"}
        gains = np.asarray(scaling[:c], dtype=np.float64)
        if not np.isfinite(gains).all() or np.any(gains == 0):
            return {**result, "status": "unverified_channel_scaling"}
    else:
        gains = np.ones(c)
    start = offset + timeline["relative_start_sample"]
    n = timeline["samples"]
    samples = np.asarray(data[start:start+n,:c], dtype=np.float64)
    _require(samples.shape == (n,c), "unexpected bounded electrical window")
    values = samples*conversion*gains[None,:] + dc_offset
    return {**result, "status": "partial_explicit_time_window_verified",
            "window": {"start_sample": start, "samples": n, "channels": c, **window_stats(values)}}


def run():
    import h5py
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    source,pin = prior.source_pin()
    _require(pin["asset_id"] == reference["asset_id"] and pin["bytes"] == reference["source_file_bytes"]
             and pin["sha256"] == reference["provider_sha256_metadata"]
             and reference["neural"]["status"] == "unsupported_or_explicit_timestamp_axis",
             "prior source/policy mismatch")
    url = resolve_url(pin)
    with BoundedRangeReader(url, pin["bytes"]) as reader:
        try:
            with h5py.File(reader, mode="r") as h5:
                data = inspect_explicit(h5, reference["neural"])
        except ValueError as exc:
            if str(exc) in {"partial transfer budget exceeded", "oversized single read"}:
                data = {"status": "strict_range_budget_exceeded"}
            elif str(exc) in {"nonlocal neural field", "unsafe neural array storage",
                              "oversized decompression chunk"}:
                data = {"status": "unsupported_neural_schema"}
            else:
                raise
        except OSError:
            data = {"status": "hdf5_open_or_read_unverified"}
        accounting = reader.accounting()
    return {"dataset_id":"DANDI:000629", "version":source["version"], "asset_id":pin["asset_id"],
            "provider_sha256_metadata":pin["sha256"], "source_file_bytes":pin["bytes"],
            "range_accounting":accounting, "neural":data, "model_promotion":False,
            "limitations":[
                "Local timestamp regularity evaluated only in one fixed midpoint block, no global rate inference.",
                "At most one fixed 0.1s window with four channels; no full file hash, replay event or behavioral data.",
                "No subject fields, raw samples, absolute timestamps, electrode coordinates or model fit.",
            ]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report=run()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
