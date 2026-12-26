"""Bounded, two-pass first-event validation on the preregistered L1 cohort.

Run only after the metadata and protocol are independently published.
No acquisition, waveform parsing, or writes at import time. The audit
file is private; the published report contains aggregate results only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from . import discover_l1_first_event as discovery
from . import first_event_forecast as event
from . import prospective_001625 as frozen
from .acquire import _require, acquire_asset, _file_digest
from .additional_release import RESPONSE, STIMULUS
from .calibrate_passive import evaluate_cell, current_key

m, voltage, prior, raw = frozen.m, frozen.voltage, frozen.prior, frozen.raw
COHORT = Path(__file__).with_name("l1_first_event_cohort.json")
PIN_SHA256 = "5edaa647e1bb50121aeeb7ebedc4663cfb8facf4edb93e293ce1a7766132c5e4"
METHODS = ("deterministic_adex", "nearest_command", "bracket_interpolation")
POLICY = "human-l1-first-event-20261226-v1"


def resolve_manifest():
    # Hash the logical LF-normalized file so Git checkout conversion is harmless.
    contents = COHORT.read_text(encoding="utf-8")
    _require(hashlib.sha256(contents.encode()).hexdigest() == PIN_SHA256,
             "frozen manifest differs")
    pins = json.loads(contents)
    assets = pins["assets"]
    _require(pins["status"] == "metadata_pins_ready" and pins["raw_bytes_downloaded"] == 0
             and (pins["dataset_id"], pins["version"], pins["license"])
             == (discovery.DATASET, discovery.VERSION, discovery.LICENSE)
             and len(assets) == 5 and sum(a["bytes"] for a in assets) == 230571781
             and all(0 < a["bytes"] <= discovery.MAX_ASSET_BYTES for a in assets)
             and 230571781 <= discovery.MAX_TOTAL_BYTES, "unexpected frozen source scope")
    _require(discovery.discover() == pins, "immutable metadata and source selection differ")
    return pins


def require_one_recording_electrode(nwb):
    """Conservative cell identity proxy, not a distinct-donor attestation."""
    series = [s for s in nwb.acquisition.values() if type(s).__name__ in RESPONSE]
    series += [s for s in nwb.stimulus.values() if type(s).__name__ in STIMULUS]
    electrodes = list(nwb.icephys_electrodes.values())
    _require(series and len(electrodes) == 1 and electrodes[0] is not None
             and all(getattr(s, "electrode", None) is electrodes[0] for s in series),
             "single recording electrode not attested")


def inspect_file(path, asset):
    # Integrity and cache-name mismatch abort the experiment, not just this cell.
    _require(path.name == asset["asset_id"] + ".nwb" and not path.is_symlink()
             and path.is_file() and path.stat().st_size == asset["bytes"]
             and _file_digest(path) == asset["sha256"], "pinned file integrity differs")
    from pynwb import NWBHDF5IO

    try:
        with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
            nwb = io.read()
            require_one_recording_electrode(nwb)
            inventory, neg, pos, active, rows = frozen.inspect_nwb(nwb)
    except (ValueError, TypeError, AttributeError, KeyError, OSError):
        # Do not publish free-form NWB exception messages (possible subject metadata).
        return {"source_status": "invalid_or_unattested_source"}, None
    # Parser exception details can include source labels. Keep the count and
    # broad reason type, not a free-form exception string in a public report.
    rejected = Counter()
    for reason,count in inventory["rejected_pair_counts"].items():
        rejected[reason.split(":",1)[0]] += count
    inventory["rejected_pair_counts"] = dict(rejected)
    return {"source_status": "verified", "source_inventory": inventory}, (neg, pos, active, rows)


def scope_signature(inventory, active):
    # No heldout response arrays, spike counts or event timestamps enter lock.
    # QC decisions precede fitting, using established unchanged quality rules.
    checks = [{"step_pA":r["step_pA"], "sweep_number":r["sweep_number"], "status":r["status"]}
              for r in active]
    _require(len({r["sweep_number"] for r in checks}) == len(checks), "duplicate QC sweep")
    return hashlib.sha256(json.dumps({"inventory":inventory, "active_qc":checks},
                        sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def first_observation(row):
    times = np.asarray(row.sample_times_ms)
    _require(times.ndim == 1 and len(times) > 1 and np.isfinite(times).all()
             and times[0] == 0. and times[1] > 0.
             and np.allclose(np.diff(times), times[1], rtol=1e-9, atol=1e-8)
             and abs(times[-1] + times[1] - event.HORIZON_MS) < 1e-6,
             "incomplete 1 s observation")
    spikes = np.asarray(row.spikes_ms)
    _require(spikes.ndim == 1 and np.isfinite(spikes).all()
             and (not len(spikes) or (spikes[0] >= 0. and spikes[-1] <= times[-1]))
             and np.all(np.diff(spikes) >= m.MIN_INTERVAL_MS - 1e-9),
             "invalid native event list")
    return event.TrainingFirstEvent(row.level_key, row.sweep_number,
                                    float(spikes[0]) if len(spikes) else None, event.HORIZON_MS)


def locked_rows(keys_train, keys_held, rows):
    train = sorted((r for r in rows if r.level_key in keys_train), key=lambda r:(r.level_key,r.sweep_number))
    held = sorted((r for r in rows if r.level_key in keys_held), key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held) == len(rows) == len({r.sweep_number for r in rows})
             and set(keys_train).isdisjoint(keys_held), "duplicate or unassigned observation")
    _require(tuple(sorted({r.level_key for r in train})) == tuple(keys_train)
             and tuple(sorted({r.level_key for r in held})) == tuple(keys_held), "missing locked level")
    return train, held


def forecast_dict(predictions, queries):
    lookup = {q.sweep_number:q.adex_first_ms for q in queries}
    result = []
    for i,(key,pred) in predictions.items():
        result.append({"sweep_number":i, "level_key":key, "status":pred["status"],
                       "adex_first_ms":lookup[i], "bracket_keys":pred.get("bracket_keys"),
                       "dense_near_onset_training_bracket":pred.get("dense_near_onset_training_bracket",False),
                       "forecasts":{name:{"events":dist.events, "silent_mass":dist.silent_mass}
                                    for name,dist in pred["forecasts"].items()}})
    return result


def restore_predictions(locked):
    result = {}
    for p in locked:
        i = p["sweep_number"]
        _require(i not in result, "duplicate locked forecast")
        methods = {name:event.Distribution(tuple(map(tuple,f["events"])), f["silent_mass"])
                   for name,f in p["forecasts"].items()}
        _require((p["status"]=="forecast" and set(methods)==set(METHODS))
                 or (p["status"]=="out_of_bracket" and not methods), "incomplete frozen forecasts")
        result[i] = (p["level_key"], {"status":p["status"], "forecasts":methods,
                    "dense_near_onset_training_bracket":p["dense_near_onset_training_bracket"]})
    return result


def prepare_cell(asset, source, inspected):
    base = {**asset, "source_status":source["source_status"]}
    if inspected is None:
        return {**base, "status":"not_eligible_source", "parameters_optimized":False}
    neg,pos,active,rows = inspected
    inventory = source["source_inventory"]
    # Existing passive optimizer and criteria; positive responses are not
    # parameters of that fit. Never include their characterization in the lock.
    passive = evaluate_cell(asset,neg,[])
    pre = raw.active_preflight(active,passive["status"])
    splits = pre["split_levels_pA"]
    base.update(source_inventory=inventory, qc_sha256=scope_signature(inventory,active),
                passive_status=passive["status"], active_qc_counts=dict(Counter(r["status"] for r in active)),
                split_levels_pA=splits, missing_train_levels_pA=pre["missing_train_levels_pA"],
                missing_heldout_levels_pA=pre["missing_heldout_levels_pA"])
    if pre["status"] != "eligible_for_separate_active_fit_not_fitted":
        return {**base, "status":pre["status"], "parameters_optimized":False}
    keys = tuple(current_key(k) for k in splits["train"])
    held_keys = tuple(current_key(k) for k in splits["heldout"])
    train,held = locked_rows(keys,held_keys,rows)
    if len(keys) < 3:
        return {**base, "status":"insufficient_training_levels_for_distribution", "parameters_optimized":False}
    lattice = np.arange(0,m.N_STEPS,voltage.SAMPLE_STRIDE)*m.DT_MS
    if any(voltage.training_voltage_mask(r,lattice).mean() < .5 for r in train):
        return {**base, "status":"insufficient_voltage_training_coverage", "parameters_optimized":False}
    pass_params = tuple(passive["fit"][k] for k in prior.PASSIVE_KEYS)
    fit,loss,default = voltage.fit_voltage(train,train_levels=keys,passive=pass_params)
    cal = event.fit([first_observation(r) for r in train],keys,held_keys)
    # Do not pass the heldout observations themselves even to the adapter.
    inputs = [SimpleNamespace(sweep_number=r.sweep_number,level_key=r.level_key,
                 holding_pA=r.holding_pA,initial_mV=r.initial_mV) for r in held]
    queries = event.queries_from_adex(fit,inputs,passive=pass_params)
    forecasts = event.predict_batch(cal,queries)
    return {**base, "status":"forecast_locked", "parameters_optimized":True,
            "passive_parameters":list(pass_params), "fit_parameters":list(map(float,fit)),
            "training_loss":float(loss), "default_training_loss":float(default),
            "train_sweeps":len(train), "heldout_sweeps":len(held),
            "forecast_records":forecast_dict(forecasts,queries)}


def score_cell(lock, source, inspected):
    # Public summary never contains the private forecast records or native traces.
    report = {k:v for k,v in lock.items() if k!="forecast_records"}
    if lock["status"] != "forecast_locked":
        return report, None
    _require(inspected is not None and source["source_status"] == "verified", "source no longer verified")
    _,_,active,rows = inspected
    _require(scope_signature(source["source_inventory"],active) == lock["qc_sha256"],
             "source QC or inventory changed after forecast lock")
    split = lock["split_levels_pA"]
    train_keys = tuple(current_key(k) for k in split["train"])
    held_keys = tuple(current_key(k) for k in split["heldout"])
    train,held = locked_rows(train_keys,held_keys,rows)
    _require((len(train),len(held)) == (lock["train_sweeps"],lock["heldout_sweeps"]), "locked sweep count changed")
    pred = restore_predictions(lock["forecast_records"])
    dist_scores = event.score_batch(pred,[first_observation(r) for r in held])
    # Reuse unchanged deterministic criteria on every heldout accepted sweep,
    # not just dense brackets. No optimization is called in the scoring stage.
    fit = np.array(lock["fit_parameters"])
    passive = tuple(lock["passive_parameters"])
    comparisons = {"voltage_adex":m.compare(fit,held,passive=passive),
                   "default_adex":m.compare(m.DEFAULT,held,passive=passive),
                   "frozen_passive_lif":m.compare(m.DEFAULT,held,lif=True,passive=passive)}
    actual_fit = comparisons["voltage_adex"]
    first = {r["sweep_number"]:r["adex_first_ms"] for r in lock["forecast_records"]}
    for row,obs in zip(actual_fit,held,strict=True):
        time = first[obs.sweep_number]
        expected_err = abs(float(obs.spikes_ms[0])-time) if len(obs.spikes_ms) and time is not None else None
        err = row["first_spike_abs_error_ms"]
        _require(row["sweep_number"] == obs.sweep_number and bool(row["predicted_spike_count"]) == (time is not None)
                 and (err == expected_err or (err is not None and expected_err is not None
                                               and abs(err-expected_err)<1e-9)),
                 "deterministic comparison disagrees with locked forecast")
    means = {k:prior.summarize(v) for k,v in comparisons.items()}
    criteria = [prior.acceptance(r) for r in actual_fit]
    bound = bool(np.any(fit-m.LOW<1e-6) or np.any(m.HIGH-fit<1e-6))
    gain = all(means["voltage_adex"]["mean_count_error"]<=.9*means[k]["mean_count_error"]
               and means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
    passed = all(r["pass"] for r in criteria) and gain and not bound
    report.update(status="compared", distribution_scores=dist_scores, heldout_means=means,
                  deterministic_fit={"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
                    "bound_touched":bound,"count_error_improves_vs_both_baselines":gain,
                    "criteria_sweeps":len(criteria), "criteria_passed":sum(r["pass"] for r in criteria),
                    "criteria_failures":{k:sum(not r[k] for r in criteria)
                                         for k in ("count_ok","latency_ok","event_ok","voltage_ok")},
                    "observed_spiking_sweeps":sum(bool(r["actual_spike_count"]) for r in actual_fit),
                    "missed_spiking_sweeps":sum(bool(r["actual_spike_count"]) and not r["predicted_spike_count"]
                                               for r in actual_fit)})
    return report,dist_scores


def write_new(path, value):
    data = (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    fd = os.open(path,os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,"O_BINARY",0),0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def run(cache_dir, audit_path, output_path):
    # Audit remains local and contains forecasts only. Neither path can be
    # reused; a failed/partial run is retained rather than silently overwritten.
    _require(audit_path.resolve()!=output_path.resolve()
             and not audit_path.exists() and not output_path.exists(), "refuse overwrite or shared paths")
    pins = resolve_manifest()
    cache_dir.mkdir(parents=True,exist_ok=True)
    locks,files = [],{}
    for asset in pins["assets"]:
        path = acquire_asset(asset,cache_dir)
        files[asset["asset_id"]] = path
        source,inspected = inspect_file(path,asset)
        lock = prepare_cell(asset,source,inspected)
        locks.append(lock)
        del inspected  # do not accumulate raw arrays across files
    digest = write_new(audit_path,{"policy":POLICY,"pin_sha256":PIN_SHA256,"cells":locks})
    # All forecasts exist on disk before any heldout score is computed.
    _require(_file_digest(audit_path)==digest, "forecast archive differs")
    loaded = json.loads(audit_path.read_text(encoding="utf-8"))
    _require(loaded["policy"]==POLICY and loaded["pin_sha256"]==PIN_SHA256 and
             [{k:c[k] for k in ("asset_id","bytes","sha256")} for c in loaded["cells"]]==pins["assets"],
             "forecast archive pin binding differs")
    cells,results = [],{}
    for lock in loaded["cells"]:
        aid = lock["asset_id"]
        if lock["status"] == "forecast_locked":
            source,inspected = inspect_file(files[aid],lock)
        else:
            source,inspected = None,None
        report,dist = score_cell(lock,source,inspected)
        cells.append(report)
        results[aid] = dist
        del inspected
    _require(_file_digest(audit_path)==digest, "forecast archive modified during scoring")
    result = {"dataset_id":pins["dataset_id"],"version":pins["version"],"doi":pins["doi"],
              "license":pins["license"],"policy":POLICY,"frozen_pin_sha256":PIN_SHA256,
              "forecast_archive_sha256":digest,"source_bytes_verified":sum(a["bytes"] for a in pins["assets"]),
              "cells":cells,"summary":event.summarize_cohort([a["asset_id"] for a in pins["assets"]],results),
              "model_promotion":False,"dense_near_onset_is_primary":True,
              "limitations":["Source files and paths are disjoint; donor independence unverified.",
                             "One recorded electrode is a conservative cell identity proxy.",
                             "A forecast advantage is not a mechanistic improvement or spike reproduction."]}
    write_new(output_path,result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--forecast-lock",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--after-pins-published",action="store_true",
                   help="confirm the pinned manifest and protocol have landed before waveform access")
    a = p.parse_args()
    if not a.after_pins_published:
        p.error("publish metadata and protocol before this separate raw stage")
    if a.cache_dir:
        run(a.cache_dir,a.forecast_lock,a.output)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-first-event-") as d:
            run(Path(d),a.forecast_lock,a.output)


if __name__ == "__main__":
    main()
