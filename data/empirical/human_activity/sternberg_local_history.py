"""Frozen prior-neural-activity local count predictor on human Sternberg trials.

Each unit receives only its own preceding count and its own training error.
No hidden layers, backpropagation, test-time learning or task-response labels.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np

from . import sternberg_raw as raw
from . import sternberg_heldout as baseline
from data.empirical.human_patchseq.acquire import _require, acquire_asset

REFERENCE = Path(__file__).with_name("sternberg_heldout_qc.json")
ETA = .02
ERROR_CLIP = 10.
SCALE_FLOOR = .25
SLOPE_BOUND = 1.5
MIN_RATE = .001
MAX_RATE = 100.
METHODS = ("pooled_poisson", "load_conditioned_poisson", "local_bias_only", "local_history")


@dataclass(frozen=True)
class LocalRates:
    mean: np.ndarray
    scale: np.ndarray
    bias: np.ndarray
    slope: np.ndarray

def readonly(x):
    out = np.array(x, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def features(counts, mean, scale):
    x = np.asarray(counts)
    _require(x.ndim == 2 and x.shape[1] == len(mean) == len(scale)
             and x.dtype.kind in "iu" and np.all(x >= 0), "invalid history count matrix")
    return np.tanh((np.log1p(x) - mean) / scale)


def fit_local(history, targets, pooled, *, use_history):
    """One chronological training pass; local normalized error only."""
    history, targets = np.asarray(history), np.asarray(targets)
    pooled = np.asarray(pooled, dtype=np.float64)
    _require(history.shape == targets.shape and history.ndim == 2 and history.size > 0
             and targets.dtype.kind in "iu" and np.all(targets >= 0)
             and history.dtype.kind in "iu" and np.all(history >= 0)
             and pooled.shape == (history.shape[1],) and np.isfinite(pooled).all()
             and np.all(pooled > 0), "invalid local training inputs")
    logx = np.log1p(history)
    mean = logx.mean(axis=0)
    scale = np.maximum(logx.std(axis=0), SCALE_FLOOR)
    x = features(history, mean, scale)
    bias = np.log(np.clip(pooled, MIN_RATE, MAX_RATE))
    slope = np.zeros_like(bias)
    low, high = np.log(MIN_RATE), np.log(MAX_RATE)
    for activity, observed in zip(x, targets):
        z = bias + slope * activity if use_history else bias
        rate = np.exp(np.clip(z, low, high))
        # Local normalized prediction-error rule, not exact gradient descent
        # and not a claimed biological synapse mechanism.
        error = np.clip(observed - rate, -ERROR_CLIP, ERROR_CLIP)/(1.+rate)
        bias = np.clip(bias + ETA*error, low, high)
        if use_history:
            slope = np.clip(slope + ETA*error*activity, -SLOPE_BOUND, SLOPE_BOUND)
    return LocalRates(*(readonly(v) for v in (mean, scale, bias, slope)))


def predict_local(model, history):
    x = features(history, model.mean, model.scale)
    return np.exp(np.clip(model.bias + x*model.slope, np.log(MIN_RATE), np.log(MAX_RATE)))


def score_methods(predictions, observed, loads):
    scores = {}
    for method in METHODS:
        p = predictions[method]
        by_load = {str(k): baseline.metrics(p[loads == k], observed[loads == k]) for k in (1,2,3)}
        scores[method] = {"all_heldout": baseline.metrics(p, observed),
                          "by_load": by_load,
                          "equal_load_mean": {m: float(np.mean([v[m] for v in by_load.values()]))
                                              for m in next(iter(by_load.values()))}}
    return scores


def compare_arrays(units, start, stop, loads, maintenance, probe, expected):
    valid = raw.inspect_trials(start, stop)
    _require(loads.shape == maintenance.shape == probe.shape == start.shape, "invalid aligned arrays")
    valid &= np.isfinite(loads) & np.isin(loads, [1,2,3]) & np.isfinite(maintenance) & np.isfinite(probe)
    valid &= (start <= maintenance) & (maintenance + baseline.WINDOW_SECONDS <= probe) & (probe <= stop)
    train, held, split = baseline.split_trials(loads, valid)
    _require(split == expected["split"] and expected["status"] == "compared", "baseline split differs")
    # A pre-window must belong to the same trial. Do not drop or reassign
    # outcomes after seeing them. Insufficient context is an explicit result.
    if not units or not np.all(maintenance[valid] - baseline.WINDOW_SECONDS >= start[valid]):
        return {"status": "insufficient_matched_prior_context", "split": split, "fitted": False}
    hist_train = baseline.window_counts(units, maintenance[train] - baseline.WINDOW_SECONDS)
    train_target = baseline.window_counts(units, maintenance[train])
    fitted = baseline.fit(train_target, loads[train])
    pooled, _ = fitted
    bias = fit_local(hist_train, train_target, pooled, use_history=False)
    local = fit_local(hist_train, train_target, pooled, use_history=True)
    # The heldout query contains only preceding activity and task load.
    hist_held = baseline.window_counts(units, maintenance[held] - baseline.WINDOW_SECONDS)
    pred = baseline.predict(fitted, loads[held])
    pred["local_bias_only"] = predict_local(bias, hist_held)
    pred["local_history"] = predict_local(local, hist_held)
    # Freeze all predictions before observing the heldout maintenance counts.
    observed = baseline.window_counts(units, maintenance[held])
    scores = score_methods(pred, observed, loads[held])
    _require(all(scores[k] == expected["scores"][k] for k in baseline.METHODS)
             and int(observed.sum()) == expected["heldout_spike_count"]
             and observed.size == expected["heldout_unit_trial_pairs"],
             "matched control scores or heldout counts differ")
    return {"status": "compared", "split": split, "fitted": True,
            "baseline_exact_reproduced": True, "valid_units": len(units),
            "heldout_unit_trial_pairs": observed.size, "heldout_spike_count": int(observed.sum()),
            "nonzero_history_slopes": int(np.count_nonzero(local.slope)),
            "history_slopes_at_bound": int(np.count_nonzero(np.abs(local.slope) == SLOPE_BOUND)),
            "scores": scores}


def evaluate_file(path, asset, expected_raw, expected):
    import h5py
    measured = raw.inspect_file(path, asset, raw.source_task(asset))
    _require(measured == expected_raw and measured["task"] == "sternberg", "prior raw QC/task differs")
    with h5py.File(path, "r") as h5:
        _, units = raw.inspect_units(raw.read_numeric(h5, raw.SPIKE_TIMES, raw.MAX_SPIKES, "f"),
                                     raw.read_numeric(h5, raw.SPIKE_INDEX, raw.MAX_UNITS, "iu"))
        arrays = [raw.read_numeric(h5, key, raw.MAX_TRIALS, "iuf" if key == raw.LOAD else "f")
                  for key in (raw.START, raw.STOP, raw.LOAD, raw.MAINTENANCE, raw.PROBE)]
        result = compare_arrays(units, *arrays, expected)
    return {"asset_id": asset["asset_id"], "source_raw_qc_reproduced": True, **result}


def run(cache):
    source = raw.resolve_manifest()
    previous_raw = json.loads(baseline.QC.read_text(encoding="utf-8"))
    previous = json.loads(REFERENCE.read_text(encoding="utf-8"))
    _require(previous["dataset_id"] == "DANDI:000469" and previous["version"] == source["version"]
             and [s["asset_id"] for s in previous["sessions"]] == [a["asset_id"] for a in source["pins"]]
             and len(previous_raw["files"]) == len(source["pins"]) == 2, "reference source mismatch")
    cache.mkdir(parents=True, exist_ok=True)
    sessions = [evaluate_file(acquire_asset(a, cache), a, r, e)
                for a,r,e in zip(source["pins"], previous_raw["files"], previous["sessions"])]
    compared = [c for c in sessions if c["status"] == "compared"]
    return {"dataset_id": previous["dataset_id"], "version": source["version"], "sessions": sessions,
            "compared_sessions": len(compared),
            "heldout_unit_trial_pairs": sum(c["heldout_unit_trial_pairs"] for c in compared),
            "policy": {"training": "single chronological local error pass, fixed training-only normalization",
                       "history_seconds": 1., "target_seconds": 1., "eta": ETA,
                       "error_clip": ERROR_CLIP, "scale_floor": SCALE_FLOOR,
                       "slope_bound": SLOPE_BOUND, "rate_bounds": [MIN_RATE,MAX_RATE],
                       "model_promotion": False},
            "limitations": ["Within-session predictions; observed preceding neural activity is input.",
                            "Local normalized supervised error, not STDP or evidence of mechanistic synaptic fidelity.",
                            "No heldout weight/normalization update or stimulus/response/clinical fields.",
                            "No independent donor generalization, memory task performance or model promotion."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sternberg-local-history-") as d:
        report = run(Path(d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
