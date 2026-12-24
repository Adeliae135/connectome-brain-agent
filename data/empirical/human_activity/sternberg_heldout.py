"""Held-out within-session neural spike count baselines, not cognitive decoding."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from . import sternberg_raw as raw
from data.empirical.human_patchseq.acquire import _require, acquire_asset

QC = Path(__file__).with_name("sternberg_raw_qc.json")
WINDOW_SECONDS = 1.
PRIOR_COUNT = 1.
PRIOR_SECONDS = 1.
LOAD_SHRINK_TRIALS = 5.
METHODS = ("pooled_poisson", "load_conditioned_poisson")


def split_trials(loads, valid):
    """Chronological split defined by trial order, before outcome access."""
    _require(loads.ndim == valid.ndim == 1 and loads.shape == valid.shape
             and valid.dtype.kind == "b" and len(loads) >= 3, "invalid split arrays")
    _require(np.all(np.isin(loads[valid], (1, 2, 3))), "valid trial load outside protocol")
    cut = 2*len(loads)//3
    train = np.flatnonzero(valid & (np.arange(len(loads)) < cut))
    held = np.flatnonzero(valid & (np.arange(len(loads)) >= cut))
    counts = {str(k): {"train": int(np.sum(loads[train] == k)),
                       "heldout": int(np.sum(loads[held] == k))} for k in (1, 2, 3)}
    status = "ready" if all(v["train"] >= 3 and v["heldout"] >= 1 for v in counts.values()) else "insufficient_locked_load_coverage"
    return train, held, {"status": status, "cut_trial_index": cut, "load_counts": counts,
                         "train_trials": len(train), "heldout_trials": len(held),
                         "excluded_trials": int(len(loads)-len(train)-len(held))}


def window_counts(units, starts):
    starts = np.asarray(starts, dtype=np.float64)
    _require(starts.ndim == 1 and np.isfinite(starts).all() and bool(units), "invalid spike count windows")
    return np.array([np.searchsorted(u, starts + WINDOW_SECONDS, side="left")
                     - np.searchsorted(u, starts, side="left") for u in units], dtype=np.int64).T


def fit(training_counts, train_loads):
    """Training-only empirical rates; no optimizer or held-out input."""
    counts = np.asarray(training_counts)
    loads = np.asarray(train_loads)
    _require(counts.ndim == 2 and counts.shape[0] == len(loads) > 0
             and counts.shape[1] > 0 and counts.dtype.kind in "iu"
             and np.all(counts >= 0) and np.all(np.isin(loads, (1, 2, 3))), "invalid training counts")
    pooled = (counts.sum(axis=0)+PRIOR_COUNT)/(len(loads)*WINDOW_SECONDS+PRIOR_SECONDS)
    conditional = {}
    for k in (1, 2, 3):
        group = counts[loads == k]
        _require(len(group) >= 3, "insufficient training load")
        conditional[k] = (group.sum(axis=0)+LOAD_SHRINK_TRIALS*WINDOW_SECONDS*pooled)/(
            (len(group)+LOAD_SHRINK_TRIALS)*WINDOW_SECONDS)
    return pooled, conditional


def predict(fitted, query_loads):
    pooled, conditional = fitted
    query = np.asarray(query_loads)
    _require(query.ndim == 1 and np.all(np.isin(query, (1, 2, 3))), "invalid held-out load")
    return {
        "pooled_poisson": np.broadcast_to(pooled*WINDOW_SECONDS, (len(query), len(pooled))).copy(),
        "load_conditioned_poisson": np.stack([conditional[int(k)]*WINDOW_SECONDS for k in query]),
    }


def metrics(prediction, observed):
    p, y = np.asarray(prediction, dtype=np.float64), np.asarray(observed)
    _require(p.shape == y.shape and p.ndim == 2 and p.size > 0
             and np.isfinite(p).all() and np.all(p > 0) and y.dtype.kind in "iu"
             and np.all(y >= 0), "invalid score inputs")
    nll = p-y*np.log(p)+np.array([math.lgamma(int(v)+1) for v in y.ravel()]).reshape(y.shape)
    brier = (-np.expm1(-p) - (y > 0))**2
    abs_error = np.abs(p-y)
    return {"mean_poisson_nll": float(nll.mean()), "mean_any_event_brier": float(brier.mean()),
            "mean_count_mae": float(abs_error.mean())}


def score_all(predictions, observed, held_loads):
    result = {}
    for method in METHODS:
        scores = {str(k): metrics(predictions[method][held_loads == k], observed[held_loads == k])
                  for k in (1, 2, 3)}
        result[method] = {"all_heldout": metrics(predictions[method], observed),
                          "by_load": scores,
                          "equal_load_mean": {m: float(np.mean([v[m] for v in scores.values()]))
                                              for m in next(iter(scores.values()))}}
    return result


def compare_arrays(units, start, stop, loads, maintenance, probe):
    valid = raw.inspect_trials(start, stop)
    _require(loads.shape == maintenance.shape == probe.shape == start.shape, "invalid aligned arrays")
    valid &= np.isfinite(loads) & np.isin(loads, [1, 2, 3]) & np.isfinite(maintenance) & np.isfinite(probe)
    valid &= (start <= maintenance) & (maintenance + WINDOW_SECONDS <= probe) & (probe <= stop)
    train, held, split = split_trials(loads, valid)
    if split["status"] != "ready" or not units:
        return {"status": "insufficient_locked_load_or_units", "split": split, "fitted": False}
    training_counts = window_counts(units, maintenance[train])
    fitted = fit(training_counts, loads[train])
    # Freeze every prediction before computing observed held-out counts.
    predictions = predict(fitted, loads[held])
    observed = window_counts(units, maintenance[held])
    return {
        "status": "compared", "split": split, "fitted": True, "valid_units": len(units),
        "heldout_unit_trial_pairs": observed.size, "heldout_spike_count": int(observed.sum()),
        "scores": score_all(predictions, observed, loads[held]),
    }


def evaluate_file(path, asset, expected):
    import h5py
    measured = raw.inspect_file(path, asset, raw.source_task(asset))
    _require(measured == expected and measured["task"] == "sternberg"
             and measured["source_status"] == "verified", "raw QC or task differs")
    with h5py.File(path, "r") as h5:
        _, units = raw.inspect_units(raw.read_numeric(h5, raw.SPIKE_TIMES, raw.MAX_SPIKES, "f"),
                                     raw.read_numeric(h5, raw.SPIKE_INDEX, raw.MAX_UNITS, "iu"))
        arrays = [raw.read_numeric(h5, key, raw.MAX_TRIALS, "iuf" if key == raw.LOAD else "f")
                  for key in (raw.START, raw.STOP, raw.LOAD, raw.MAINTENANCE, raw.PROBE)]
        result = compare_arrays(units, *arrays)
    return {"asset_id": asset["asset_id"], "source_raw_qc_reproduced": True, **result}


def run(cache):
    source = raw.resolve_manifest()
    expected = json.loads(QC.read_text(encoding="utf-8"))
    _require(expected["dataset_id"] == "DANDI:000469" and expected["version"] == source["version"]
             and len(expected["files"]) == len(source["pins"]) == 2, "previous source report differs")
    cache.mkdir(parents=True, exist_ok=True)
    cells = [evaluate_file(acquire_asset(a, cache), a, e) for a, e in zip(source["pins"], expected["files"])]
    compared = [c for c in cells if c["status"] == "compared"]
    return {"dataset_id": expected["dataset_id"], "version": source["version"], "sessions": cells,
            "compared_sessions": len(compared),
            "heldout_unit_trial_pairs": sum(c["heldout_unit_trial_pairs"] for c in compared),
            "policy": {"window_seconds": WINDOW_SECONDS, "split": "first_two_thirds_chronological_by_trial_index",
                       "pooled_prior_count": PRIOR_COUNT, "pooled_prior_seconds": PRIOR_SECONDS,
                       "load_prior_pseudo_trials": LOAD_SHRINK_TRIALS, "model_promotion": False},
            "limitations": ["Within-session prediction from known task load, fixed first 1s maintenance interval.",
                            "Training rates are fitted separately per recorded unit, not cross-subject transfer.",
                            "No target leakage, no behavior/accuracy/stimulus identity or individual spikes published.",
                            "Simple Poisson count models are statistical controls, not biological circuit learning or cognition."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sternberg-heldout-") as d:
        report = run(Path(d))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
