"""Validate only a complete prospective chunk/preparation receipt, no Torch."""
import math
import re
from evaluation.prepared_delay_max_cache_chunk_plan import (
    N,E,PREFIX,H,W,R,ROWS,ARMS,PHASES,MAIN,SCHEMA,INTERNAL,EXTERNAL,MAX_RSS,TOTAL,
    PINS,ENV_LOCK,STORAGE,NEW_FILES,REWARD_POS,REWARD_VAL,boundaries,row_steps,order,
    phase_order,positive_ns,distribution,require,
)
from evaluation.prepared_delay_max_cache_measurement_receipt import parse_receipt,validate_runtime_metadata
from evaluation.prepared_delay_max_cache_measurement_plan import exact_equal

def keys(v,expected):
    require(type(v) is dict and set(v)==set(expected),"receipt keys differ")

def same(v,w):
    require(exact_equal(v,w),"receipt frozen value differs")

def sha(v):
    require(type(v) is str and re.fullmatch("[0-9a-f]{64}",v) is not None,"digest malformed")

def configuration():
    return {"neurons":N,"edges":E,"prefix":PREFIX,"horizon":H,"warmups":W,"repeats":R,
            "rows":[list(x) for x in ROWS],"total_outer_steps":TOTAL,
            "internal_seconds":INTERNAL,"outer_seconds":EXTERNAL,"rss_cap_bytes":MAX_RSS,
            "spike_positions":len(ROWS)*N*H,"analog_positions":len(ROWS)*4*N*H,
            "fresh_constructors":len(ROWS)*2*(W+R)}

def validate(raw,expected_hashes):
    d=parse_receipt(raw)
    keys(d,("schema","status","source_main","source_pins","new_hashes","environment_lock_sha256",
            "runtime","configuration","elapsed_ns","peak_rss_bytes","rows"))
    same(d["schema"],SCHEMA);same(d["status"],"completed");same(d["source_main"],MAIN)
    same(d["source_pins"],PINS);same(d["new_hashes"],expected_hashes)
    keys(expected_hashes,NEW_FILES)
    for v in expected_hashes.values():sha(v)
    same(d["environment_lock_sha256"],ENV_LOCK)
    validate_runtime_metadata(d["runtime"],"screen")
    same(d["runtime"]["torch_interop_threads"],4)
    same(d["configuration"],configuration())
    require(positive_ns(d["elapsed_ns"]) and type(d["peak_rss_bytes"]) is int and
            0<d["peak_rss_bytes"]<=MAX_RSS,"resource bound")
    require(type(d["rows"]) is list and len(d["rows"])==len(ROWS),"incomplete rows")
    totals=0; by={}
    for i,(row,(reg,c)) in enumerate(zip(d["rows"],ROWS,strict=True)):
        keys(row,("regime","chunk","steps","input_pins","graph_digest","storage","parity","diagnostics","phase_order","timing"))
        same(row["regime"],reg);same(row["chunk"],c);same(row["steps"],row_steps())
        pins=row["input_pins"]
        keys(pins,("configuration_fingerprint","full_stimulus_sha256","full_reward_sha256",
                   "timed_stimulus_sha256","timed_reward_sha256","start_checkpoint_sha256"))
        for v in pins.values():sha(v)
        sha(row["graph_digest"])
        same(row["storage"],{a:STORAGE for a in ARMS})
        p=row["parity"]
        flags=("full_exact","reference_tolerances","cross_restore","inhibitory_unchanged","every_sample_final_and_start_checkpoint_exact")
        keys(p,(*flags,"boundary_hashes","activity","spikes_compared","analogs_compared"))
        require(all(p[f] is True for f in flags),"parity failed")
        same(p["spikes_compared"],N*H);same(p["analogs_compared"],4*N*H)
        bh=p["boundary_hashes"];keys(bh,[str(k) for k in boundaries(c)])
        for v in bh.values():sha(v)
        act=p["activity"]
        limits={"emitted_spikes":N*H,"changed_edges":E,"arrival_nonzero":E,"post_nonzero":N,"eligibility_nonzero":E}
        keys(act,(*limits,"incoming_max","budget_nS","reward_indices","reward_values"))
        for k,limit in limits.items():
            require(type(act[k]) is int and 0<act[k]<=limit,"nonvacuous activity missing")
        require(type(act["incoming_max"]) is int and 0<act["incoming_max"]<=E,"incoming degree")
        same(act["budget_nS"],.25*act["incoming_max"]);same(act["reward_indices"],REWARD_POS)
        same(act["reward_values"],REWARD_VAL)
        diag=row["diagnostics"];keys(diag,ARMS)
        for arm in ARMS:
            x=diag[arm];keys(x,("scans","hits","maxima","entries","boundary_hashes","graph_unchanged"))
            k=H//c
            same(x["scans"],[6 if arm==ARMS[0] else 0]*k)
            same(x["hits"],[0 if arm==ARMS[0] else 6]*k)
            same(x["maxima"],[4]*(6*k));same(x["entries"],sum(x["scans"])*E)
            same(x["boundary_hashes"],bh);require(x["graph_unchanged"] is True,"diagnostic guard")
        same(row["phase_order"],phase_order(i));keys(row["timing"],PHASES)
        for phase in PHASES:
            t=row["timing"][phase];keys(t,("warmup_order","retained_order","warmups","retained","distribution"))
            same(t["warmup_order"],order(i,phase,W));same(t["retained_order"],order(i,phase,R))
            durations={}
            for block,count in (("warmups",W),("retained",R)):
                keys(t[block],ARMS)
                for arm in ARMS:
                    samples=t[block][arm]
                    require(type(samples) is list and len(samples)==count,"sample cardinality")
                    a=[]
                    for s in samples:
                        if phase=="warmed":
                            keys(s,("stream_ns","total_ns"));same(s["total_ns"],s["stream_ns"])
                        else:
                            keys(s,("prep_ns","restore_ns","stream_ns","total_ns"))
                            same(s["total_ns"],s["prep_ns"]+s["restore_ns"]+s["stream_ns"])
                        require(all(positive_ns(v) for v in s.values()),"nonpositive timing")
                        a.append(s["total_ns"]);totals+=s["total_ns"]
                    if block=="retained":durations[arm]=a
            same(t["distribution"],distribution(durations[ARMS[0]],durations[ARMS[1]]))
        prev=by.get(reg)
        if prev:
            same(row["input_pins"],prev["input_pins"]);same(row["graph_digest"],prev["graph_digest"])
            same(act,prev["parity"]["activity"])
            for k,v in bh.items():
                if k in prev["parity"]["boundary_hashes"]:same(v,prev["parity"]["boundary_hashes"][k])
        else:by[reg]=row
    require(totals<=d["elapsed_ns"],"timing exceeds internal elapsed")
    a,b=by["stress"],by["sparse"]
    same(a["graph_digest"],b["graph_digest"])
    for k in ("configuration_fingerprint","full_reward_sha256","timed_reward_sha256"):
        same(a["input_pins"][k],b["input_pins"][k])
    require(a["input_pins"]["full_stimulus_sha256"]!=b["input_pins"]["full_stimulus_sha256"] and
            a["input_pins"]["timed_stimulus_sha256"]!=b["input_pins"]["timed_stimulus_sha256"] and
            b["parity"]["activity"]["emitted_spikes"]<a["parity"]["activity"]["emitted_spikes"],"regime contrast absent")
    same(a["parity"]["activity"]["incoming_max"],b["parity"]["activity"]["incoming_max"])
    return d
