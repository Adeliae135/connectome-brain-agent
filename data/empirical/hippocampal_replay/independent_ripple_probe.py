"""Apply frozen partial CA1 protocol to the independent second source pin."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import replay_range_probe as prior
from . import explicit_time_probe as explicit
from . import ripple_band_projection as projection
from data.empirical.human_activity.range_reader import BoundedRangeReader
from data.empirical.human_activity.ajile_range_probe import resolve_url
from data.empirical.human_patchseq.acquire import _require

SECOND_ID = "9db79804-1db6-4195-b870-632a66bc8625"
FIRST_REPORT = Path(__file__).with_name("first_ripple_projection_qc.json")


def source_pin():
    source, first=prior.source_pin()
    second=source["pins"][1]
    reference=json.loads(FIRST_REPORT.read_text(encoding="utf-8"))
    _require(reference["asset_id"]==first["asset_id"] and reference["provider_sha256_metadata"]==first["sha256"]
             and second["asset_id"]==SECOND_ID and second["sha256"]!=first["sha256"]
             and second["candidate_access"]=="range_only_candidate","independent frozen pin mismatch")
    return source,second


def evaluate(h5):
    schema=prior.inspect(h5)
    # Do not repeat or substitute a window if the predeclared explicit axis is absent.
    if schema["status"]!="unsupported_or_explicit_timestamp_axis" or not schema["timestamp_field_present"]:
        return {"status":"insufficient_matching_explicit_schema","schema":schema}
    if schema["electrical_series_candidates"]!=1:
        return {"status":"insufficient_unique_series","schema":schema}
    try:
        raw=explicit.inspect_explicit(h5,schema)
    except ValueError as exc:
        if str(exc) in {"partial transfer budget exceeded","oversized single read"}:
            return {"status":"strict_range_budget_exceeded_before_signal","schema":schema}
        raise
    if raw["status"]!="partial_explicit_time_window_verified":
        return {"status":"insufficient_matching_signal","schema":schema,"signal":raw}
    try:
        stats=projection.inspect(h5,raw,schema)
    except ValueError as exc:
        if str(exc) in {"partial transfer budget exceeded","oversized single read"}:
            return {"status":"strict_range_budget_exceeded_before_projection","schema":schema,"signal":raw}
        raise
    return {"status":stats["status"],"schema":schema,"signal":raw,"projection":stats}


def run():
    import h5py
    source,pin=source_pin()
    with BoundedRangeReader(resolve_url(pin),pin["bytes"]) as reader:
        try:
            with h5py.File(reader,mode="r") as h5:
                result=evaluate(h5)
        except ValueError as exc:
            if str(exc) in {"partial transfer budget exceeded","oversized single read"}:
                result={"status":"strict_range_budget_exceeded"}
            elif str(exc) in {"nonlocal neural field","unsafe neural array storage",
                             "oversized decompression chunk","neural container exceeds schema limit"}:
                result={"status":"unsupported_neural_schema"}
            else:
                raise
        except OSError:
            result={"status":"hdf5_open_or_read_unverified"}
        accounting=reader.accounting()
    return {"dataset_id":"DANDI:000629","version":source["version"],"asset_id":pin["asset_id"],
            "source_file_bytes":pin["bytes"],"provider_sha256_metadata":pin["sha256"],
            "range_accounting":accounting,"result":result,"model_promotion":False,
            "limitations":[
                "Second independently selected source path group, one fixed window only, no whole-file verification.",
                "Same existing timestamp, calibration, equal-complexity projection and permutation rules; no outcome selection.",
                "Descriptive comparison across two small windows, not SWR event or replay identification, donor or population inference.",
                "No raw signal, timestamps, subject, behavior or electrode location data published.",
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
