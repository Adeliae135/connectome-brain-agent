"""Descriptive waveform diagnosis of the already-disclosed seven L1 fits.

No optimization, quality reclassification, or new test set. Replay immutable
previous candidate parameters, compare native pulse morphology outside the
existing spike mask, and retain both original split roles.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from . import additional_active as model
from . import l1_active_calibration as prior
from . import l1_raw_calibration as raw
from . import l1_voltage_calibration as voltage
from .acquire import _file_digest, _require, acquire_asset, paired_arrays, square_main_pulse
from .additional_release import RESPONSE, STIMULUS, clamp_inventory
from .calibrate_passive import current_key

# Exact parameters previously reported from local / independent CI runs.
# Values ordered as additional_active.NAMES, frozen before diagnosis.
EARLIER = {
    "21709aac": (-56.894391130295865,1.010240090531251,-59.05728504186412,2.079366804408329,150.35805112265103,8.406900469796799),
    "08c455ea": (-53.0071974316636,3.2508007941052814,-61.33274407732686,2.280281213614343,92.17589876975664,28.408774819085693),
    "1c443fec": (-56.158069846359446,3.582176218546027,-71.00620208330498,2.179876394051427,20.00000001,91.98236075929614),
    "0f28edea": (-53.600866933072005,3.5859716717766146,-60.207369545858064,4.657072171359901,279.78820910535956,13.036447946535533),
}
LATER = {
    "e140f25f-9f14-4b50-99a8-fdaa79d9cae9": (
        (39.68948326053347,4.067227278322312,-67.56473625088952),
        (30,60,80,100),(40,),
        (-60.38807767558893,1.398942106171426,-62.67471611632911,1.9209721570762015,54.08331945113238,99.41984379327586),
        (-53.041156053825276,2.6933150528576366,-58.800571416097604,2.558233955272743,308.7426130997071,8.062138314683029)),
    "c8557b91-5cf0-491e-9eda-3e2578069d60": (
        (37.28736741935814,2.788350808406226,-64.7605727999569),
        (10,30,40,80),(20,60),
        (-54.571435356466914,3.99999999,-71.58949517361451,1.3706214019682785,37.33271363316786,93.49801193577159),
        (-53.9789367993976,2.9607123609210255,-54.190669695057906,3.489837995420599,200.78069249010423,5.571030970739246)),
    "a8da4540-c0fb-4e67-ad31-a725db27d75d": (
        (25.17847249847688,2.8130188163795578,-62.444916292540796),
        (20,50,70,90),(30,),
        (-52.687535799087556,3.0304001329002084,-57.89702534573072,3.132013295770145,236.12698778064083,3.3540347024728954),
        (-48.27397125899738,3.1310615243739686,-55.497747675567986,0.773113237395465,170.61058780207264,6.230898568115465)),
}


def longest_run_ms(mask,dt):
    z=np.flatnonzero(np.diff(np.asarray(mask,dtype=np.int8),prepend=0,append=0))
    return float(np.max(z[1::2]-z[::2])*dt) if len(z) else 0.


def summarize_observation(o):
    t=np.asarray(o.sample_times_ms)
    v=np.asarray(o.response_mV)
    spikes=np.asarray(o.spikes_ms)
    dt=float(t[1]-t[0])
    mask=np.ones(len(v),dtype=bool)
    for s in spikes:
        mask &= np.abs(t-s)>model.SPIKE_MASK_MS
    _require(mask.any(),"no non-event voltage samples")
    quiet=v[mask]
    q=np.quantile(quiet,[0,.05,.5,.95,1])
    early=mask&(t<250)
    late=mask&(t>=750)
    first=float(spikes[0]) if len(spikes) else None
    last=float(spikes[-1]) if len(spikes) else None
    peaks=[]
    for s in spikes:
        win=(t>=s)&(t<=s+2.)
        if win.any():
            peaks.append(float(v[win].max()))
    # Descriptive thresholds, not additional QC or biological labels.
    above40=mask&(v>=-40.)
    above20=mask&(v>=-20.)
    below100=mask&(v<=-100.)
    return {"sweep_number":o.sweep_number,"step_pA":o.level_key/1000,
            "initial_mV":o.initial_mV,"holding_pA":o.holding_pA,"native_dt_ms":dt,
            "qualified_spikes":len(spikes),"first_spike_ms":first,"last_spike_ms":last,
            "median_isi_ms":float(np.median(np.diff(spikes))) if len(spikes)>1 else None,
            "mean_event_peak_mV":float(np.mean(peaks)) if peaks else None,
            "observed_only_mask_coverage":float(mask.mean()),
            "voltage_non_event_quantiles_mV":dict(zip(("min","p05","median","p95","max"),map(float,q))),
            "early_non_event_median_mV":float(np.median(v[early])) if early.any() else None,
            "late_non_event_median_mV":float(np.median(v[late])) if late.any() else None,
            "fraction_non_event_ge_minus40_mV":float(above40.sum()/mask.sum()),
            "fraction_non_event_ge_minus20_mV":float(above20.sum()/mask.sum()),
            "fraction_non_event_le_minus100_mV":float(below100.sum()/mask.sum()),
            "longest_ge_minus40_ms":longest_run_ms(above40,dt),
            "longest_ge_minus20_ms":longest_run_ms(above20,dt),
            "longest_le_minus100_ms":longest_run_ms(below100,dt)}


def source_window_diagnostics(path,rows):
    """Verify delivered step/holding and inspect only retained sweep recovery."""
    from pynwb import NWBHDF5IO
    by_number={o.sweep_number:o for o in rows}
    _require(len(by_number)==len(rows),"duplicate retained sweep")
    result={}
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        n=io.read()
        responses,_=clamp_inventory(list(n.acquisition.values()),RESPONSE)
        stimuli,_=clamp_inventory(list(n.stimulus.values()),STIMULUS)
        _require(by_number.keys()<=responses.keys() and responses.keys()==stimuli.keys(),"source inventory changed")
        for number,o in by_number.items():
            v,i,rate,kind=paired_arrays(responses[number],stimuli[number])
            _require(kind=="CurrentClampSeries","retained sweep not current clamp")
            v,i=v*1e3,i*1e12
            pulse=square_main_pulse(i,rate)
            _require(pulse["status"]=="candidate" and current_key(pulse["step_pA"])==o.level_key,
                     "retained current command differs")
            a,b=pulse["start_sample"],pulse["end_sample_exclusive"]
            quiet=math.ceil(.1*rate)
            _require(a>=quiet and b+quiet<=len(v) and np.array_equal(v[a:b],o.response_mV),
                     "retained waveform differs")
            pre=v[a-quiet:a];post=v[b:b+quiet]
            holding=float(np.median(i[a-quiet:a]))
            _require(holding==o.holding_pA,"holding changed")
            main=float(np.median(i[a:b]))
            result[number]={"pre_median_mV":float(np.median(pre)),
                "post_first_25ms_median_mV":float(np.median(post[:math.ceil(.025*rate)])),
                "post_last_25ms_median_mV":float(np.median(post[-math.ceil(.025*rate):])),
                "command_holding_pA":holding,"command_main_median_pA":main,
                "command_step_from_measured_holding_pA":main-holding,
                "command_flat_max_deviation_pA":float(np.max(np.abs(i[a:b]-main))),
                "command_post_holding_median_pA":float(np.median(i[b:b+quiet]))}
    return result


def replay_diagnostics(parameters,rows,passive):
    # Fixed parameter replay ONLY; no fit_train or fit_voltage.
    reports=model.compare(parameters,rows,passive=passive)
    _,_,_,trace,events=model.simulate(np.asarray(parameters)[None,:],rows,record=True,passive=passive)
    for j,o in enumerate(rows):
        pred=(np.flatnonzero(events[:,0,j])+1)*model.DT_MS
        mask=np.ones(len(o.response_mV),dtype=bool)
        for t in np.concatenate((o.spikes_ms,pred)):
            mask &= np.abs(o.sample_times_ms-t)>model.SPIKE_MASK_MS
        reconstructed=np.interp(o.sample_times_ms,np.arange(model.N_STEPS+1)*model.DT_MS,trace[:,0,j])
        residual=reconstructed-o.response_mV
        if mask.any():
            # Signed bias and residual magnitude at extreme observed voltage.
            high=mask&(o.response_mV>=-40.)
            low=mask&(o.response_mV<=-100.)
            power=(residual[mask]**2).sum()
            reports[j].update({"mean_signed_residual_mV":float(residual[mask].mean()),
                "fraction_squared_error_observed_ge_minus40_mV":float((residual[high]**2).sum()/power) if power>0 else None,
                "fraction_squared_error_observed_le_minus100_mV":float((residual[low]**2).sum()/power) if power>0 else None})
    return reports


def diagnose_cell(asset,path):
    asset_id=asset["asset_id"]
    if asset_id in prior.PINS:
        passive,train_pa,held_pa,expected=prior.PINS[asset_id]
        fits={"original_count_only":EARLIER[asset_id[:8]]}
    else:
        passive,train_pa,held_pa,cfit,vfit=LATER[asset_id]
        fits={"original_count_only":cfit,"original_voltage_aware":vfit}
        expected=None
    rows=[]
    from pynwb import NWBHDF5IO
    _require(path.stat().st_size==asset["bytes"] and _file_digest(path)==asset["sha256"],"pinned source differs")
    with NWBHDF5IO(str(path),"r",load_namespaces=True) as io:
        inventory,_,_,active=raw.inspect_nwb(io.read(),active_observations=rows)
    # Passive pass is the recorded prior outcome, not a new estimate.
    preflight=raw.active_preflight(active,"exploratory_criteria_pass")
    _require(preflight["status"]=="eligible_for_separate_active_fit_not_fitted","prior active eligibility differs")
    _require(preflight["split_levels_pA"]=={"train":list(train_pa),"heldout":list(held_pa),"unassigned":[]},
             "locked groups changed")
    train_keys,held_keys={k*1000 for k in train_pa},{k*1000 for k in held_pa}
    _require({o.level_key for o in rows}==train_keys|held_keys and train_keys.isdisjoint(held_keys),
             "retained roles differ")
    if expected is not None:
        observed={}
        for o in rows:
            observed.setdefault(o.level_key/1000,[]).append(len(o.spikes_ms))
        _require({k:sorted(v) for k,v in observed.items()}==expected,"previous qualified spikes differ")
    rows=sorted(rows,key=lambda o:(o.level_key,o.sweep_number))
    windows=source_window_diagnostics(path,rows)
    summaries=[{**summarize_observation(o),**windows[o.sweep_number],
               "role":"train" if o.level_key in train_keys else "heldout"} for o in rows]
    replays={name:replay_diagnostics(params,rows,passive) for name,params in fits.items()}
    for j,r in enumerate(summaries):
        r["frozen_replays"]={name:v[j] for name,v in replays.items()}
    return {"asset_id":asset_id,"bytes":asset["bytes"],"pair_inventory":inventory,
            "frozen_passive":dict(zip(prior.PASSIVE_KEYS,passive)),
            "frozen_models":{k:dict(zip(model.NAMES,p)) for k,p in fits.items()},
            "train_levels_pA":list(train_pa),"heldout_levels_pA":list(held_pa),"sweeps":summaries}


def run(cache_dir):
    old=json.loads(raw.COHORT.read_text(encoding="utf-8"))
    new=json.loads(voltage.COHORT.read_text(encoding="utf-8"))
    # New release validation also verifies all prior asset IDs and disjoint
    # metadata selection; each reused file still validates its original hash.
    version=voltage.resolve_release(new)
    assets=[a for a in old["assets"]+new["assets"] if a["asset_id"] in set(prior.PINS)|set(LATER)]
    _require(len(assets)==7 and sum(a["bytes"] for a in assets)<240_000_000,"diagnostic source scope differs")
    cache_dir.mkdir(parents=True,exist_ok=True)
    cells=[diagnose_cell(a,acquire_asset(a,cache_dir)) for a in assets]
    return {"dataset_id":"DANDI:000630","version":old["version"],"doi":old["doi"],
            "license":old["license"],"citation":version["citation"],"cells":cells,
            "totals":{"assets":len(cells),"bytes":sum(c["bytes"] for c in cells),
                      "train_sweeps":sum(r["role"]=="train" for c in cells for r in c["sweeps"]),
                      "heldout_sweeps":sum(r["role"]=="heldout" for c in cells for r in c["sweeps"])},
            "limitations":["Previously disclosed outcomes only, no independent test or optimization.",
                           "Descriptive thresholds indicate excursions, not a diagnosis of biological mechanism or recording failure.",
                           "No QC change, parameter promotion or raw waveform redistribution."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.cache_dir:
        report=run(a.cache_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="human-l1-diagnostic-") as d:
            report=run(Path(d))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"totals":report["totals"],
        "heldout":{c["asset_id"][:8]:[r for r in c["sweeps"] if r["role"]=="heldout"] for c in report["cells"]}},indent=2))


if __name__=="__main__":
    main()
