"""Descriptive timestamp-aware sinusoidal projections, not SWR event detection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import explicit_time_probe as explicit
from . import replay_range_probe as prior
from data.empirical.human_activity.range_reader import BoundedRangeReader
from data.empirical.human_activity.ajile_range_probe import resolve_url, window_stats
from data.empirical.human_patchseq.acquire import _require

REFERENCE = Path(__file__).with_name("first_explicit_time_qc.json")
BANDS = {"lower_flank": (50, 150), "ripple": (150, 250), "upper_flank": (250, 350)}
STEP_HZ = 10
SHUFFLES = 32
SEED = 20261224
MAX_CONDITION = 1000.


def band_summary(timestamps, samples):
    t = np.asarray(timestamps, dtype=np.float64)
    x = np.asarray(samples, dtype=np.float64)
    _require(t.ndim == 1 and x.ndim == 2 and len(t) == x.shape[0]
             and 40 <= len(t) <= 10000 and 1 <= x.shape[1] <= 4
             and np.isfinite(t).all() and np.all(np.diff(t)>0), "invalid bounded projection axes")
    t = t-t[0]
    finite = np.isfinite(x).all(axis=0)
    data = x[:,finite]
    data = data-data.mean(axis=0) if data.shape[1] else data
    var = np.mean(data*data,axis=0) if data.shape[1] else np.empty(0)
    _require(np.isfinite(var).all(), "nonfinite centered variance")
    good = var>0
    data = data[:,good]
    energy = np.sum(data*data,axis=0)
    report = {"finite_channels":int(finite.sum()), "nonfinite_channels":int((~finite).sum()),
              "zero_variance_channels":int((~good).sum()), "analyzed_channels":int(good.sum()),
              "shuffle_seed":SEED, "shuffle_count":SHUFFLES, "bands":{}}
    if not data.shape[1]:
        return {**report,"status":"insufficient_nonconstant_finite_channels"}
    # Preserve marginal values and same cross-channel correspondence while breaking time order.
    rng=np.random.default_rng(SEED)
    shuffled=[data[rng.permutation(len(t))] for _ in range(SHUFFLES)]
    for name,(lo,hi) in BANDS.items():
        frequencies = np.arange(lo,hi,STEP_HZ,dtype=np.float64)
        angle=2*np.pi*t[:,None]*frequencies[None,:]
        design=np.concatenate((np.sin(angle),np.cos(angle)),axis=1)
        design-=design.mean(axis=0)
        singular=np.linalg.svd(design,compute_uv=False)
        rank=int(np.linalg.matrix_rank(design))
        condition=float(singular[0]/singular[-1]) if singular[-1]>0 else float("inf")
        if rank!=design.shape[1] or not np.isfinite(condition) or condition>MAX_CONDITION:
            return {**report,"status":"rank_or_condition_insufficient","invalid_band":name}
        q,_=np.linalg.qr(design,mode="reduced")
        def fraction(v):
            value=np.sum((q.T@v)**2,axis=0)/energy
            _require(np.isfinite(value).all() and np.all(value>=0) and np.all(value<=1+1.e-10),
                     "projection violates energy bound")
            return np.minimum(value,1.)
        actual=fraction(data)
        controls=np.array([fraction(v).mean() for v in shuffled])
        report["bands"][name]={
            "frequency_low_hz":lo,"frequency_high_exclusive_hz":hi,"frequency_step_hz":STEP_HZ,
            "rank":rank,"condition_number":condition,
            "mean_explained_variance_fraction":float(actual.mean()),
            "mean_shuffled_explained_variance_fraction":float(controls.mean()),
            "max_shuffled_explained_variance_fraction":float(controls.max()),
            "actual_minus_shuffled_mean":float(actual.mean()-controls.mean()),
        }
    return {**report,"status":"descriptive_projection_verified"}


def inspect(h5, expected, schema):
    # Exact prior physical values and time QC must reproduce before projection.
    measured=explicit.inspect_explicit(h5,schema)
    _require(measured==expected and measured["status"]=="partial_explicit_time_window_verified",
             "previous signal/time report not reproduced")
    candidates=prior.typed_series(h5)
    _require(len(candidates)==1 and candidates[0][0]==expected["series_path_sha256"],"source series changed")
    _,series=candidates[0]
    data=prior.numeric_dataset(series,"data")
    ts=prior.numeric_dataset(series,"timestamps")
    start,n,c=(expected["window"][k] for k in ("start_sample","samples","channels"))
    _require(0<=start and 2<=n<=10000 and 1<=c<=4 and start+n<data.shape[0],"unexpected frozen window bounds")
    count=expected["local_time"]["timestamp_points"]
    offset=(ts.shape[0]-count)//2
    block=np.asarray(ts[offset:offset+count],dtype=np.float64)
    _require(explicit.local_time_window(block)==expected["local_time"]
             and offset+expected["local_time"]["relative_start_sample"]==start,"local timestamps changed")
    t=block[start-offset:start-offset+n]
    scaling=prior.numeric_dataset(series,"channel_conversion")
    gains=np.asarray(scaling[:c],dtype=np.float64) if scaling is not None else np.ones(c)
    _require(np.isfinite(gains).all() and np.all(gains!=0),"invalid channel gain")
    values=np.asarray(data[start:start+n,:c],dtype=np.float64)*float(data.attrs["conversion"])*gains[None,:]+float(data.attrs.get("offset",0.))
    _require(window_stats(values)=={k:v for k,v in expected["window"].items() if k not in {"start_sample","samples","channels"}},
             "prior voltage summary differs")
    return band_summary(t,values)


def run():
    import h5py
    reference=json.loads(REFERENCE.read_text(encoding="utf-8"))
    schema=json.loads(explicit.REFERENCE.read_text(encoding="utf-8"))
    source,pin=prior.source_pin()
    _require(pin["asset_id"]==reference["asset_id"]==schema["asset_id"]
             and pin["sha256"]==reference["provider_sha256_metadata"]==schema["provider_sha256_metadata"],
             "source pin differs")
    with BoundedRangeReader(resolve_url(pin),pin["bytes"]) as reader:
        with h5py.File(reader,mode="r") as h5:
            summary=inspect(h5,reference["neural"],schema["neural"])
        accounting=reader.accounting()
    return {"dataset_id":"DANDI:000629","version":source["version"],"asset_id":pin["asset_id"],
            "source_file_bytes":pin["bytes"],"provider_sha256_metadata":pin["sha256"],
            "range_accounting":accounting,"source_signal_qc_reproduced":True,
            "signal_window":reference["neural"]["window"],"projection":summary,
            "model_promotion":False,
            "limitations":[
                "One previously fixed 0.1-second four-channel recording window, not representative of a session or animal.",
                "Joint fixed-frequency orthogonal projection relative to centered total variance, not additive PSD or event detection.",
                "Time shuffle is a descriptive control, not a population significance test.",
                "Unknown channel location/behavior/epoch baseline; no SWR or replay identification, no raw samples or model fit.",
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
