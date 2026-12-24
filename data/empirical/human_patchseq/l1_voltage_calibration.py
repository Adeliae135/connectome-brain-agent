"""Disjoint human L1 cohort and training-only voltage-aware AdEx comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from . import additional_active as model
from . import l1_raw_calibration as raw
from . import l1_active_calibration as previous
from .acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require, acquire_asset
from .calibrate_passive import current_key

COHORT = Path(__file__).with_name("l1_voltage_cohort.json")
SEED = "20261223-human-l1-000630-voltage-independent"
BATCH = 32
MAX_TRACE_BYTES = 64_000_000
VOLTAGE_WEIGHT = .5
VOLTAGE_SCALE_MV = 5.
LATENCY_WEIGHT = .5
LATENCY_SCALE_MS = 10.
LATENCY_CAP = 5.
SAMPLE_STRIDE = 10  # fixed 1-ms training lattice; holdout remains native

def select_assets(rows,previous_ids):
    by_id={r["asset_id"]:r for r in rows}
    _require(previous_ids<=set(by_id),"previous cohort missing from release")
    excluded={by_id[aid]["path"].split("/",1)[0] for aid in previous_ids}
    groups={}
    for r in rows:
        path,size=r["path"],r["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0<size<=raw.MAX_ASSET_BYTES:
            continue
        group=path.split("/",1)[0]
        _require(group.startswith("sub-") and "/" in path,"invalid subject-path group")
        if group not in excluded:
            groups.setdefault(group,[]).append(r)
    selected=[]
    for group in sorted(groups,key=lambda g:hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        r=min(groups[group],key=lambda r:(r["size"],r["path"]))
        if sum(x["size"] for x in selected)+r["size"]<=raw.MAX_TOTAL_BYTES:
            selected.append(r)
        if len(selected)==raw.MAX_ASSETS:
            break
    return selected


def release_inventory():
    root=f"{API}/dandisets/000630/versions/0.230915.2257"
    version=_read_json(root+"/")
    _require(version.get("identifier")=="DANDI:000630" and version.get("version")=="0.230915.2257"
             and version.get("doi")=="10.48324/dandi.000630/0.230915.2257"
             and version.get("publishedBy") and _is_open(version)
             and version.get("license")==["spdx:CC-BY-4.0"],"release identity/access/license mismatch")
    summary=version["assetsSummary"]
    _require({s.get("identifier") for s in summary["species"]}=={HUMAN_SPECIES_ID}
             and summary["numberOfFiles"]==210 and summary["numberOfSubjects"]==53,
             "release species/inventory mismatch")
    rows=[]
    for page,n in ((1,100),(2,100),(3,10)):
        data=_read_json(root+f"/assets/?page={page}&page_size=100")
        _require(data.get("count")==210 if page==1 else data.get("count") in (None,210),
                 "release count differs")
        _require(len(data["results"])==n,"incomplete release page")
        next_url=root+f"/assets/?page={page+1}&page_size=100" if page<3 else None
        _require(data.get("next")==next_url,"pagination differs")
        rows.extend(data["results"])
    _require(len({r["asset_id"] for r in rows})==210 and len({r["path"] for r in rows})==210,
             "duplicate release inventory")
    old=json.loads(raw.COHORT.read_text(encoding="utf-8"))
    old_ids={a["asset_id"] for a in old["assets"]}
    _require(old_ids==set(previous.PINS)|previous.INELIGIBLE,"prior cohort changed")
    return version,select_assets(rows,old_ids)


def create_manifest():
    """Metadata only; no waveform access. Freeze selection before fitting."""
    _,selected=release_inventory()
    assets=[]
    for r in selected:
        aid=r["asset_id"]
        meta=_read_json(f"{API}/assets/{aid}/")
        digest=meta.get("digest",{}).get("dandi:sha2-256")
        _require(_is_open(meta) and meta.get("contentSize")==r["size"]
                 and meta.get("encodingFormat")=="application/x-nwb"
                 and isinstance(digest,str) and re.fullmatch(r"[0-9a-f]{64}",digest),
                 "asset metadata/digest mismatch")
        assets.append({"asset_id":aid,"bytes":r["size"],"sha256":digest})
    _require(len(assets)==raw.MAX_ASSETS,"insufficient metadata-only cohort")
    return {"dataset_id":"000630","version":"0.230915.2257","doi":"10.48324/dandi.000630/0.230915.2257",
            "license":"spdx:CC-BY-4.0","selection_seed":SEED,"excluded_prior_cohort":"l1_raw_cohort.json",
            "max_asset_bytes":raw.MAX_ASSET_BYTES,"max_total_bytes":raw.MAX_TOTAL_BYTES,"assets":assets}


def resolve_release(cohort):
    _require((cohort["dataset_id"],cohort["version"],cohort["doi"],cohort["license"],
              cohort["selection_seed"],cohort["excluded_prior_cohort"],cohort["max_asset_bytes"],
              cohort["max_total_bytes"])==("000630","0.230915.2257","10.48324/dandi.000630/0.230915.2257",
              "spdx:CC-BY-4.0",SEED,"l1_raw_cohort.json",raw.MAX_ASSET_BYTES,raw.MAX_TOTAL_BYTES),
              "unexpected fixed cohort metadata")
    assets=cohort["assets"]
    _require(len(assets)==raw.MAX_ASSETS and len({a["asset_id"] for a in assets})==len(assets)
             and sum(a["bytes"] for a in assets)<=raw.MAX_TOTAL_BYTES,"invalid cohort budget")
    for a in assets:
        _require(re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}",a["asset_id"])
                 and re.fullmatch(r"[0-9a-f]{64}",a["sha256"])
                 and type(a["bytes"]) is int and 0<a["bytes"]<=raw.MAX_ASSET_BYTES,"invalid asset pin")
    version,selected=release_inventory()
    _require([(r["asset_id"],r["size"]) for r in selected]==[(a["asset_id"],a["bytes"]) for a in assets],
             "disjoint cohort selection differs")
    return version


def training_voltage_mask(o,lattice):
    mask=np.ones(len(lattice),dtype=bool)
    for t in o.spikes_ms:
        mask &= np.abs(lattice-t)>model.SPIKE_MASK_MS
    return mask


def weighted_level_mean(values,levels,weights):
    unique=tuple(sorted(set(levels)))
    _require(set(weights)==set(unique) and all(np.isfinite(w) and w>0 for w in weights.values()),"invalid training level weights")
    a=np.asarray(levels)
    per_level=np.stack([values[...,a==k].mean(axis=-1) for k in unique],axis=-1)
    return np.average(per_level,axis=-1,weights=[weights[k] for k in unique])


def voltage_training_loss(parameters,rows,*,train_levels,passive,steady_holding=False,level_weights=None):
    """Same count objective + fixed observed-only voltage mask + latency term.

    Retain model samples at fixed 1ms lattice. Mask cannot depend on
    candidate prediction; no candidate can hide a poor waveform by firing.
    Chunked reference replay keeps memory bounded without changing equations.
    """
    _require(rows and all(r.level_key in train_levels for r in rows),"heldout response in optimizer")
    parameters=np.asarray(parameters)
    lattice=np.arange(0,model.N_STEPS,SAMPLE_STRIDE)*model.DT_MS
    prepared=[]
    for o in rows:
        mask=training_voltage_mask(o,lattice)
        _require(mask.mean()>=.5,"insufficient fixed training voltage coverage")
        target=np.interp(lattice,o.sample_times_ms,o.response_mV)
        prepared.append((mask,target))
    actual_counts=np.array([len(o.spikes_ms) for o in rows])
    actual_first=np.array([o.spikes_ms[0] if len(o.spikes_ms) else np.nan for o in rows])
    actual_bins=np.stack([np.histogram(o.spikes_ms,bins=np.linspace(0,1000,11))[0] for o in rows],axis=1)
    denom=np.maximum(actual_counts,3)
    levels=[o.level_key for o in rows]
    losses=[]
    batch_size=min(BATCH,max(1,MAX_TRACE_BYTES//((model.N_STEPS+1)*len(rows)*8)))
    for start in range(0,len(parameters),batch_size):
        batch=parameters[start:start+batch_size]
        counts,first,bins,trace,_=model.simulate(batch,rows,record=True,passive=passive,steady_holding=steady_holding)
        count_error=np.abs(counts-actual_counts)/denom
        bin_error=np.abs(bins-actual_bins[:,None,:]).sum(axis=0)/denom
        both=np.isfinite(first)&np.isfinite(actual_first)
        same=np.isfinite(first)==np.isfinite(actual_first)
        latency=np.where(both,np.minimum(np.abs(first-actual_first)/50.,2.),np.where(same,0.,2.))
        tight=np.where(both,np.minimum(np.abs(first-actual_first)/LATENCY_SCALE_MS,LATENCY_CAP),
                       np.where(same,0.,LATENCY_CAP))
        base=count_error+.5*bin_error+.5*latency
        sampled=trace[:-1:SAMPLE_STRIDE]
        voltage=np.stack([np.sqrt(np.mean((sampled[mask,:,j]-target[mask,None])**2,axis=0))
                          for j,(mask,target) in enumerate(prepared)],axis=1)
        per_sweep=base+VOLTAGE_WEIGHT*voltage/VOLTAGE_SCALE_MV+LATENCY_WEIGHT*tight
        losses.append(model.level_balanced_mean(per_sweep,levels) if level_weights is None
                      else weighted_level_mean(per_sweep,levels,level_weights))
    return np.concatenate(losses)


def fit_voltage(rows,*,train_levels,passive,steady_holding=False,level_weights=None):
    _require(tuple(sorted({o.level_key for o in rows}))==tuple(train_levels),"missing training level; no reassignment")
    rng=np.random.default_rng(model.SEED)
    candidates=np.vstack([model.DEFAULT,rng.uniform(model.LOW,model.HIGH,(model.SEARCH_COUNT,len(model.NAMES)))])
    options={"steady_holding":True} if steady_holding else {}
    if level_weights is not None:
        options["level_weights"]=level_weights
    loss=voltage_training_loss(candidates,rows,train_levels=train_levels,passive=passive,**options)
    best=candidates[int(np.argmin(loss))]
    noise=rng.uniform(-.15,.15,(model.REFINE_COUNT,len(model.NAMES)))*(model.HIGH-model.LOW)
    local=np.clip(best+noise,model.LOW+1e-8,model.HIGH-1e-8)
    more=np.vstack([best,local])
    scores=voltage_training_loss(more,rows,train_levels=train_levels,passive=passive,**options)
    return more[int(np.argmin(scores))],float(np.min(scores)),float(loss[0])


def evaluate(cell,rows):
    pre=cell["active_preflight"]
    if pre["status"]!="eligible_for_separate_active_fit_not_fitted":
        return {"status":pre["status"],"parameters_optimized":False}
    passive=tuple(cell["passive"]["fit"][k] for k in previous.PASSIVE_KEYS)
    train_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["train"])
    held_keys=tuple(current_key(k) for k in pre["split_levels_pA"]["heldout"])
    train=sorted((r for r in rows if r.level_key in train_keys),key=lambda r:(r.level_key,r.sweep_number))
    held=sorted((r for r in rows if r.level_key in held_keys),key=lambda r:(r.level_key,r.sweep_number))
    _require(len(train)+len(held)==len(rows) and len({r.sweep_number for r in rows})==len(rows)
             and set(train_keys).isdisjoint(held_keys),"unassigned or duplicate observation")
    _require(tuple(sorted({r.level_key for r in held}))==held_keys,"missing heldout level")
    lattice=np.arange(0,model.N_STEPS,SAMPLE_STRIDE)*model.DT_MS
    if any(training_voltage_mask(r,lattice).mean()<.5 for r in train):
        return {"status":"insufficient_voltage_training_coverage","parameters_optimized":False}
    # Freeze both fits before either heldout comparison is evaluated.
    count_fit,cl,cd=model.fit_train(train,train_levels=train_keys,passive=passive)
    voltage_fit,vl,vd=fit_voltage(train,train_levels=train_keys,passive=passive)
    comparisons={"count_only":model.compare(count_fit,held,passive=passive),
                 "voltage_aware":model.compare(voltage_fit,held,passive=passive),
                 "default_adex":model.compare(model.DEFAULT,held,passive=passive),
                 "frozen_passive_lif":model.compare(model.DEFAULT,held,lif=True,passive=passive)}
    means={k:previous.summarize(v) for k,v in comparisons.items()}
    results={}
    for name,fit,loss,default_loss in (("count_only",count_fit,cl,cd),("voltage_aware",voltage_fit,vl,vd)):
        criteria=[previous.acceptance(r) for r in comparisons[name]]
        bound=bool(np.any(fit-model.LOW<1e-6) or np.any(model.HIGH-fit<1e-6))
        gain=all(means[name]["mean_count_error"]<=.9*means[k]["mean_count_error"]
                 and means[k]["mean_count_error"]>0 for k in ("default_adex","frozen_passive_lif"))
        passed=all(r["pass"] for r in criteria) and gain and not bound
        results[name]={"status":"exploratory_active_pass" if passed else "exploratory_active_fail",
                       "parameters":dict(zip(model.NAMES,map(float,fit))),"training_loss":loss,
                       "default_training_loss":default_loss,"bound_touched":bound,
                       "count_error_improves_vs_both_baselines":gain,"criteria":criteria}
    return {"status":"compared","parameters_optimized":True,"frozen_passive":dict(zip(previous.PASSIVE_KEYS,passive)),
            "train_sweeps":len(train),"heldout_sweeps":len(held),"train_levels_pA":list(pre["split_levels_pA"]["train"]),
            "heldout_levels_pA":list(pre["split_levels_pA"]["heldout"]),"fits":results,
            "heldout_means":means,"heldout_comparisons":comparisons}


def run(cache_dir):
    cohort=json.loads(COHORT.read_text(encoding="utf-8"))
    version=resolve_release(cohort)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[]
    for asset in cohort["assets"]:
        rows=[]
        cell=raw.evaluate_file(acquire_asset(asset,cache_dir),asset,active_observations=rows)
        cell["active_comparison"]=evaluate(cell,rows)
        cells.append(cell)
        print(asset["asset_id"][:8],cell["passive"]["status"],cell["active_comparison"]["status"],flush=True)
    keys=("clamp_pair_inventory","current_clamp_pairs","voltage_clamp_pairs","paired_samples","candidate_count")
    return {"dataset_id":"DANDI:000630","version":cohort["version"],"doi":cohort["doi"],
            "license":cohort["license"],"citation":version["citation"],"cells":cells,
            "totals":{"bytes":sum(a["bytes"] for a in cells),**{k:sum(a["source_inventory"][k] for a in cells) for k in keys},
                      "rejected_pairs":sum(sum(a["source_inventory"]["rejected_pair_counts"].values()) for a in cells)},
            "policy":{"selection_seed":SEED,"search_seed":model.SEED,"global_candidates":model.SEARCH_COUNT,
                      "refine_candidates":model.REFINE_COUNT,"voltage_weight":VOLTAGE_WEIGHT,
                      "voltage_scale_mV":VOLTAGE_SCALE_MV,"latency_weight":LATENCY_WEIGHT,
                      "latency_scale_ms":LATENCY_SCALE_MS,"latency_cap":LATENCY_CAP,
                      "sample_stride":SAMPLE_STRIDE,"voltage_mask":"observed_only","model_promotion":False},
            "limitations":["Disjoint source subject-path groups from original six, not established cross-release donor independence.",
                           "Within-cell heldout current levels; exploratory point-neuron fits, not model promotion."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pin-metadata",action="store_true")
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.pin_metadata:
        manifest=create_manifest()
        with COHORT.open("x",encoding="utf-8") as out:
            json.dump(manifest,out,indent=2)
            out.write("\n")
        return
    _require(a.output is not None,"output required")
    if a.cache_dir:
        result=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-voltage-") as d:
            result=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({c["asset_id"]:c["active_comparison"] for c in result["cells"]},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
