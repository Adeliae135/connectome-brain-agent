"""Predeclared matched directed topology control for a pinned Drosophila model.

No data acquisition or actual biological firing. Control graphs are internal
engineering nulls, not measured or inferred anatomical relationships.
"""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from core.memory import context_sequence_memory as memory
from data.empirical.flywire import shiu_subset_lif as lif
from evaluation import flywire_context as context
from evaluation import flywire_episode_transfer as episode
from evaluation import flywire_timing_transfer as timing

BASE="6c23a882e99c24d4b82d63f1c4cfb56942c0768e"
AUDIT_SHA="902aa254eab8297391cf3d83e31b3dcb774315b829c47c2ac9245d20a7941c4c"
PROTOCOL_SHA="63d9873332a507f58b8a41a2eb20f3a582be9a624ea285dd1c524d897b300dcb"
SOURCE_BLOBS={
    "subset_lif":(lif,"40ea3833b0ceff98580d20afb5ad2aeb403c526e"),
    "context":(context,"f4c7c6afd0f5463543204b2d5b467c7b1d612b2f"),
    "episode":(episode,"ff6886ae1446770147cfe2178275d783e54d67eb"),
    "timing":(timing,"61cb8ae63a76c81a7670460f4a36f6b56361da8b"),
    "memory":(memory,"ba877ee72996ed7ed0b2014a7d0edca12f2814c2"),
}
CONTROL_SEEDS=tuple(range(2026122701,2026122706))
JITTER_SEEDS=(202612271,202612272,202612273)
ATTEMPTS=4000
MIN_ACCEPTED=100
MIN_CHANGED=.25


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def normalized_sha(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def blob(path):
    b=Path(path).read_text(encoding="utf-8").encode()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()


def verify_pins(audit,protocol_path):
    if normalized_sha(audit)!=AUDIT_SHA or normalized_sha(protocol_path)!=PROTOCOL_SHA:
        raise ValueError("frozen audit or protocol digest mismatch")
    if any(blob(m.__file__)!=sha for m,sha in SOURCE_BLOBS.values()):
        raise ValueError("frozen observer/simulator source differs")
    source=lif.load_actual(audit)
    if source["node_count"]!=33 or len(source["model_rows"])!=190:
        raise ValueError("frozen subgraph extent mismatch")
    return source


def edge_profiles(rows):
    # Exact per-vertex sign/count histogram is stronger than weighted
    # in/out degree or global weight preservation alone.
    return (Counter((u,c,s) for u,v,c,s,w in rows),
            Counter((v,c,s) for u,v,c,s,w in rows))


def incident(rows,readout):
    return {tuple(r) for r in rows if r[0] in readout or r[1] in readout}


def match_graph(n,original,control,groups,readout):
    lif.validate_graph(n,control)
    return (len(original)==len(control)
            and edge_profiles(original)==edge_profiles(control)
            and incident(original,set(readout))==incident(control,set(readout))
            and not any(u==v for u,v,_,_,_ in control)
            and context.stimuli(n,control)==(groups,readout))


def rewire(n,rows,groups,readout,seed):
    data=[list(r) for r in rows]
    pairs={(u,v) for u,v,c,s,w in data}
    frozen=set(readout)
    classes=defaultdict(list)
    for i,(u,v,c,s,w) in enumerate(data):
        if u not in frozen and v not in frozen:
            classes[(s,c)].append(i)
    choices=[v for k,v in sorted(classes.items()) if len(v)>1]
    rng=np.random.default_rng(seed)
    accepted=0
    for _ in range(ATTEMPTS):
        if not choices:
            break
        choice=choices[int(rng.integers(len(choices)))]
        i,j=map(int,rng.choice(choice,2,replace=False))
        u,v,c,s,w=data[i]
        p,q,_,_,_=data[j]
        if u==p or v==q or u==q or p==v or (u,q) in pairs or (p,v) in pairs:
            continue
        pairs.remove((u,v));pairs.remove((p,q))
        pairs.add((u,q));pairs.add((p,v))
        data[i][1]=q;data[j][1]=v
        accepted+=1
    control=sorted(data,key=lambda r:(r[0],r[1]))
    original_movable={(u,v) for u,v,c,s,w in rows if u not in frozen and v not in frozen}
    changed=len(original_movable-pairs)
    fraction=changed/len(original_movable) if original_movable else 0.
    matched=match_graph(n,rows,control,groups,readout)
    qualified=(matched and accepted>=MIN_ACCEPTED and fraction>=MIN_CHANGED and control!=rows)
    return control,{"seed":seed,"proposals":ATTEMPTS,"accepted_swaps":accepted,
                    "changed_original_movable_pairs":changed,"original_movable_pairs":len(original_movable),
                    "changed_fraction":fraction,"exact_degree_sign_count_incidence_match":matched,
                    "graph_digest":digest(control),"qualified":qualified}


def protocol():
    result={}
    for definition,seed in zip(timing.SPLITS,JITTER_SEEDS,strict=True):
        name,orders,repeats,_,lo,hi=definition
        rng=np.random.default_rng(seed)
        result[name]=[(tuple(x for i in order for x in episode.MOTIFS[i]),
                       tuple(map(int,rng.integers(lo,hi,size=12))))
                      for order in orders for _ in range(repeats)]
    return result


def build_design(source):
    n=source["node_count"]
    rows=source["model_rows"]
    lif.validate_graph(n,rows)
    if any(u==v for u,v,_,_,_ in rows):
        raise ValueError("unexpected source self-loop")
    groups,readout=context.stimuli(n,rows)
    controls=[rewire(n,rows,groups,readout,seed) for seed in CONTROL_SEEDS]
    graph_digests=[digest(rows),*(d["graph_digest"] for _,d in controls)]
    distinct=len(set(graph_digests))==len(graph_digests)
    # Seal stimulus sequence/jitter digest before any simulation.
    design={"base":BASE,"source_subset_sha256":lif.SUBSET_SHA,"private_audit_sha256":AUDIT_SHA,
            "protocol_sha256":PROTOCOL_SHA,"source_code_blobs":{k:v[1] for k,v in SOURCE_BLOBS.items()},
            "source_graph_digest":graph_digests[0],"source_vertices":n,"source_pairs":len(rows),
            "readout_vertices":len(readout),"fixed_readout_incident_edges":len(incident(rows,set(readout))),
            "stimulus_group_sizes":list(map(len,groups)),"jitter_seeds":list(JITTER_SEEDS),
            "schedule_digest":digest(protocol()),"split_sizes":{k:len(v) for k,v in protocol().items()},
            "control_seeds":list(CONTROL_SEEDS),"fixed_proposals_per_control":ATTEMPTS,
            "required_swaps":MIN_ACCEPTED,"required_movable_change":MIN_CHANGED,
            "controls":[d for _,d in controls],
            "all_graphs_distinct":distinct,"structural_controls_qualified":distinct and all(d["qualified"] for _,d in controls)}
    return design,groups,readout,[(rows,graph_digests[0]),*((r,d["graph_digest"]) for r,d in controls)]


def simulate(n,rows,groups,readout,schedules):
    split={}
    parity_positions=0
    for name,episodes in schedules.items():
        out=[]
        for schedule,jitters in episodes:
            pulses=[(t*context.BIN_STEPS+j,i) for t,(g,j) in enumerate(zip(schedule,jitters,strict=True)) for i in groups[g]]
            steps=len(schedule)*context.BIN_STEPS
            a=lif.run(n,rows,pulses,steps=steps)
            b=lif.run(n,rows,pulses,steps=steps,dense=True)
            if not all(np.array_equal(x,y) for x,y in zip(a,b,strict=True)):
                raise ValueError("dense/sparse trajectory mismatch")
            parity_positions+=sum(x.size for x in a)
            out.append({"schedule":schedule,"patterns":context.observe_patterns(a[0],readout),
                        "timing":timing.timing_patterns(a[0],readout),
                        "undriven_spikes":int(a[0][:,readout].sum())})
        split[name]=out
    return split,parity_positions


def marginal_brier(prior,episodes):
    den=sum(prior.values())
    dist={p:v/den for p,v in prior.items()}
    loss=[]
    for ep in episodes:
        for p in ep["patterns"][2:]:
            loss.append(sum((q-float(k==p))**2 for k,q in dist.items())+(0 if p in dist else 1.))
    return sum(loss)/len(loss)


def score(splits,readout):
    tr,va,te=(splits[k] for k in ("train","validation","test"))
    state=timing.fit(tr)
    locked=repr(state)
    selection=timing.select(state,va)
    alpha,selected,th=selection["alpha"],selection["timed"],selection["threshold"]
    comparison=timing.evaluate(state,te,alpha,selected,th)
    coarse=timing.evaluate(state,te,alpha,False,th)
    timed=timing.evaluate(state,te,alpha,True,th)
    baseline=marginal_brier(state[0],te)
    if repr(state)!=locked:
        raise ValueError("held-out or validation changed training count state")
    targets=Counter(p for ep in te for p in ep["patterns"][2:])
    N=sum(targets.values())
    active=N-targets.get((len(readout),),0)
    minority=N-max(targets.values())
    if N!=120 or comparison["scored_bins"]!=N:
        raise ValueError("unexpected heldout bin count")
    nondegenerate=(len(state[0])>=2 and len(targets)>=2 and minority>=10 and active>=10 and baseline>0.)
    skill=1-comparison["brier"]/baseline if baseline>0. else None
    acceptance=(comparison["accepted"]>=.2*N and comparison["accepted_correct"]>=.8*comparison["accepted"])
    return {"train_episodes":len(tr),"validation_episodes":len(va),"test_episodes":len(te),
            "train_distinct":len(state[0]),"test_distinct":len(targets),
            "test_minority_bins":minority,"test_active_bins":active,"test_undriven_spikes":sum(ep["undriven_spikes"] for ep in te),
            "train_only_marginal_brier":baseline,"selected_brier_skill":skill,"selection":selection,
            "selected":comparison,"matched_coarse":coarse,"matched_timed":timed,
            "heldout_acceptance_qualified":acceptance,"nondegenerate":nondegenerate,"training_state_frozen_exact":True}


def decision(design,arms):
    if not design["structural_controls_qualified"]:
        return "insufficient_matched_controls"
    if len(arms)!=len(CONTROL_SEEDS)+1 or not all(a["nondegenerate"] for a in arms):
        return "insufficient_nondegenerate_controls"
    observed=arms[0]["selected_brier_skill"]
    passes=(observed is not None and observed>=.05 and arms[0]["heldout_acceptance_qualified"]
            and all(observed-a["selected_brier_skill"]>=.05 for a in arms[1:]))
    return "exploratory_topology_advantage_gate_met" if passes else "topology_advantage_not_established"


def write_new(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(value,out,indent=2,sort_keys=True,allow_nan=False);out.write("\n")


def run(audit,protocol_path,checkpoint,output):
    if output.exists():
        raise FileExistsError("refuse overwrite")
    source=verify_pins(audit,protocol_path)
    design,groups,readout,graphs=build_design(source)
    checkpoint.mkdir(parents=True,exist_ok=True)
    design_path=checkpoint/"design.json"
    # Exclusive design checkpoint exists before any dynamics; on an
    # interrupted run, require exact equality, never replace controls.
    if design_path.exists():
        if json.loads(design_path.read_text())!=design:
            raise ValueError("checkpoint design differs")
    else:
        write_new(design_path,design)
    design_sha=digest(design)
    completed=[]
    if design["structural_controls_qualified"]:
        schedules=protocol()
        for i,(rows,graph_sha) in enumerate(graphs):
            path=checkpoint/f"arm-{i}.json"
            binding={"design_digest":design_sha,"graph_digest":graph_sha,"arm":i,
                     "implementation_blob":blob(Path(__file__))}
            if path.exists():
                saved=json.loads(path.read_text())
                if saved["binding"]!=binding or saved["result_digest"]!=digest(saved["result"]):
                    raise ValueError("checkpoint arm binding or result digest differs")
                result=saved["result"]
            else:
                split,positions=simulate(source["node_count"],rows,groups,readout,schedules)
                result={**score(split,readout),"dense_sparse_exact":True,"compared_state_positions":positions}
                write_new(path,{"binding":binding,"result":result,"result_digest":digest(result)})
            completed.append(result)
            print(f"arm {i}: complete; nondegenerate={result['nondegenerate']}",flush=True)
    result={"kind":"flywire_matched_topology_control_v1","design":design,"design_digest":design_sha,
            "arms":completed,"decision":decision(design,completed),
            "qualification":{"species":"Drosophila melanogaster","source_signs":"author-model predictions",
                             "measured_neural_activity":False,"control_edges_are_anatomy":False,
                             "model_promotion":False,"fully_randomized_control":False},
            "limitations":["Controls rewire only driven-to-driven edges; all readout incident edges are fixed.",
                           "Graph-specific targets; normalized prior-relative skill, not raw correctness alone.",
                           "Fresh synthetic jitters, same motif families and source; no independent animals or cognition claim."]}
    write_new(output,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("audit","protocol","checkpoint","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.audit,a.protocol,a.checkpoint,a.output)


if __name__=="__main__":
    main()
