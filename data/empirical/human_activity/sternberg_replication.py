"""Independent frozen Sternberg local-history replication, neural/time fields only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from . import discover_sternberg_replication as discovery
from . import sternberg_raw as raw
from . import sternberg_heldout as baseline
from . import sternberg_local_history as local
from data.empirical.human_patchseq.acquire import _require, acquire_asset

MANIFEST = Path(__file__).with_name("sternberg_replication_manifest.json")
PRIOR = Path(__file__).with_name("sternberg_local_history_qc.json")


def resolve_manifest():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    _require(manifest["raw_bytes_downloaded"] == 0 and manifest["status"] == "metadata_pins_ready"
             and manifest["dataset_id"] == discovery.DATASET and manifest["version"] == discovery.VERSION
             and len(manifest["assets"]) == 2 and manifest["planned_bytes"] == 127423640
             and sum(p["bytes"] for p in manifest["assets"]) == manifest["planned_bytes"],
             "unexpected independent frozen scope")
    _require(discovery.discover() == manifest, "published metadata differs from frozen selection")
    return manifest


def compare_arrays(units, start, stop, loads, maintenance, probe):
    valid = raw.inspect_trials(start, stop)
    _require(loads.shape == maintenance.shape == probe.shape == start.shape, "invalid aligned arrays")
    valid &= np.isfinite(loads) & np.isin(loads, [1, 2, 3]) & np.isfinite(maintenance) & np.isfinite(probe)
    valid &= (start <= maintenance) & (maintenance + baseline.WINDOW_SECONDS <= probe) & (probe <= stop)
    if len(loads) < 3:
        return {"status": "insufficient_original_trial_count", "fitted": False,
                "original_trials": len(loads)}
    train, held, split = baseline.split_trials(loads, valid)
    if split["status"] != "ready" or not units:
        return {"status": "insufficient_locked_load_or_units", "split": split, "fitted": False}
    if not np.all(maintenance[valid] - baseline.WINDOW_SECONDS >= start[valid]):
        return {"status": "insufficient_matched_prior_context", "split": split, "fitted": False}
    hist_train = baseline.window_counts(units, maintenance[train] - baseline.WINDOW_SECONDS)
    train_target = baseline.window_counts(units, maintenance[train])
    fitted = baseline.fit(train_target, loads[train])
    pooled, _ = fitted
    bias = local.fit_local(hist_train, train_target, pooled, use_history=False)
    model = local.fit_local(hist_train, train_target, pooled, use_history=True)
    hist_held = baseline.window_counts(units, maintenance[held] - baseline.WINDOW_SECONDS)
    prediction = baseline.predict(fitted, loads[held])
    prediction["local_bias_only"] = local.predict_local(bias, hist_held)
    prediction["local_history"] = local.predict_local(model, hist_held)
    observed = baseline.window_counts(units, maintenance[held])
    scores = local.score_methods(prediction, observed, loads[held])
    wins = {control: {metric: scores["local_history"]["all_heldout"][metric] <
                     scores[control]["all_heldout"][metric]
                     for metric in ("mean_poisson_nll", "mean_count_mae", "mean_any_event_brier")}
            for control in ("pooled_poisson", "load_conditioned_poisson", "local_bias_only")}
    meets = all(wins[c][k] for c in ("pooled_poisson", "local_bias_only")
                for k in ("mean_poisson_nll", "mean_count_mae"))
    return {"status": "compared", "split": split, "fitted": True, "valid_units": len(units),
            "heldout_unit_trial_pairs": observed.size, "heldout_spike_count": int(observed.sum()),
            "nonzero_history_slopes": int(np.count_nonzero(model.slope)),
            "history_slopes_at_bound": int(np.count_nonzero(np.abs(model.slope) == local.SLOPE_BOUND)),
            "scores": scores, "history_wins_overall": wins, "replication_criterion_met": meets}


def evaluate_file(path, asset):
    import h5py

    task = raw.source_task(asset)
    measured = raw.inspect_file(path, asset, task)
    if measured["source_status"] != "verified" or measured["maintenance"]["status"] != "verified":
        return measured, {"asset_id": asset["asset_id"], "status": "insufficient_source_qc", "fitted": False}
    with h5py.File(path, "r") as h5:
        _, units = raw.inspect_units(raw.read_numeric(h5, raw.SPIKE_TIMES, raw.MAX_SPIKES, "f"),
                                     raw.read_numeric(h5, raw.SPIKE_INDEX, raw.MAX_UNITS, "iu"))
        arrays = [raw.read_numeric(h5, key, raw.MAX_TRIALS, "iuf" if key == raw.LOAD else "f")
                  for key in (raw.START, raw.STOP, raw.LOAD, raw.MAINTENANCE, raw.PROBE)]
        result = compare_arrays(units, *arrays)
    return measured, {"asset_id": asset["asset_id"], **result}


def summarize(manifest, files, sessions, policy):
    _require([s["asset_id"] for s in sessions] == [a["asset_id"] for a in manifest["assets"]],
             "session identities differ")
    source = {"pins": manifest["assets"], "version": manifest["version"],
              "doi": manifest["doi"], "license": manifest["license"]}
    qc = raw.summarize(source, files)
    compared = [s for s in sessions if s["status"] == "compared"]
    passed = sum(s["replication_criterion_met"] for s in compared)
    return {"dataset_id": "DANDI:000469", "version": manifest["version"], "source_qc": qc,
            "sessions": sessions, "compared_sessions": len(compared),
            "criterion_meeting_sessions": passed,
            "replication_status": ("supported" if passed == 2 else "not_supported")
                                  if len(compared) == 2 else "insufficient_independent_comparisons",
            "heldout_trials": sum(s["split"]["heldout_trials"] for s in compared),
            "heldout_unit_trial_pairs": sum(s["heldout_unit_trial_pairs"] for s in compared),
            "heldout_spikes": sum(s["heldout_spike_count"] for s in compared),
            "policy": policy, "model_promotion": False,
            "limitations": [
                "Independent source path groups within one study, not proof of cross-study or donor generality.",
                "Same fixed local training rule, no test feedback, parameter retuning or outcome-based replacement.",
                "Preceding observed activity is an input; statistical prediction is not a brain mechanism or cognition.",
                "No stimulus, response, clinical, demographic, electrode location or individual spike data in output.",
            ]}


def run(cache):
    manifest = resolve_manifest()
    reference = json.loads(PRIOR.read_text(encoding="utf-8"))
    policy = {"training": "single chronological local error pass, fixed training-only normalization",
              "history_seconds": baseline.WINDOW_SECONDS, "target_seconds": baseline.WINDOW_SECONDS,
              "eta": local.ETA, "error_clip": local.ERROR_CLIP, "scale_floor": local.SCALE_FLOOR,
              "slope_bound": local.SLOPE_BOUND, "rate_bounds": [local.MIN_RATE, local.MAX_RATE],
              "model_promotion": False}
    _require(policy == reference["policy"] and baseline.PRIOR_COUNT == baseline.PRIOR_SECONDS == 1
             and baseline.LOAD_SHRINK_TRIALS == 5, "original controls or training policy changed")
    cache.mkdir(parents=True, exist_ok=True)
    files, sessions = [], []
    for asset in manifest["assets"]:
        qc, result = evaluate_file(acquire_asset(asset, cache), asset)
        files.append(qc)
        sessions.append(result)
    return summarize(manifest, files, sessions, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sternberg-independent-") as temp:
        report = run(Path(temp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
