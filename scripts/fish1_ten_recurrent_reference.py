"""Bounded source-verified TEN recurrent dynamics, explicit unknown signs.

Private source archive only; no source IDs, edge list or traces exported.
Integer dimensionless reference (not the Adelie Torch/AdEx runtime).
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile

from scripts import fish1_static_qc as qc
from scripts import fish1_ten_pair_crosscheck as cross

BASE = "a815f95eea764206be98bd0edefc26538930a90c"
QC_SHA = "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421"
CROSS_SHA = "6d1a4bf3fd64526301647744e69c4072ec54c6c6ebcbb8d414b0ec39f4fa5405"
PRIOR_SHA = "166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d"
PRIOR_BLOB = "40d68256df21dcb337cb0edfd584d3008261474f"
DEFAULT_PRIOR = Path(__file__).resolve().parents[1] / "data/empirical/fish1_static/ten_pair_crosscheck_actual.json"
MAX_QUERY = 2048
MAX_N = 64
STEPS = 64
SPLIT = 32
THRESHOLD = 2
CURRENT = 2  # synthetic modeled magnitude, never the source row multiplicity
LEAK = 1
REFRACTORY = 1
MAX_CHECKPOINT = 64 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def strict_pairs(out, eligible, sizes):
    require(len(eligible) <= MAX_QUERY, "query scope cap")
    return {(i, j): count for (i, j), count in out.items()
            if i in eligible and j in eligible and count > 0 and sizes.get((i, j)) == count}


def adjacency(vertices, pairs):
    a = {i: [] for i in vertices}
    b = {i: [] for i in vertices}
    for i, j in sorted(pairs):
        require(i in a and j in a, "edge outside vertex domain")
        a[i].append(j)
        b[j].append(i)
    return {i: tuple(v) for i, v in a.items()}, {i: tuple(sorted(v)) for i,v in b.items()}


def reachable(start, adj):
    seen, stack = {start}, [start]
    while stack:
        i = stack.pop()
        for j in adj[i]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


def components(vertices, pairs):
    """Iterative Kosaraju plus independent reachability/condensation checks."""
    vertices = tuple(sorted(vertices))
    require(len(vertices) == len(set(vertices)) <= MAX_QUERY, "vertex domain")
    adj, rev = adjacency(vertices, pairs)
    seen, finish = set(), []
    for i in vertices:
        if i in seen:
            continue
        seen.add(i)
        stack = [(i, iter(adj[i]))]
        while stack:
            node, children = stack[-1]
            nxt = next(children, None)
            if nxt is None:
                stack.pop()
                finish.append(node)
            elif nxt not in seen:
                seen.add(nxt)
                stack.append((nxt, iter(adj[nxt])))
    assigned = set()
    groups = []
    for i in reversed(finish):
        if i not in assigned:
            group = reachable(i, {v: tuple(w for w in rev[v] if w not in assigned)
                                  for v in vertices if v not in assigned})
            require(not (assigned & group), "SCC overlap")
            assigned |= group
            groups.append(tuple(sorted(group)))
    require(assigned == set(vertices), "SCC partition incomplete")
    # Independently verify each partition by within-group forward/backward
    # traversal and verify that its condensation is a DAG.
    owner = {v: k for k, g in enumerate(groups) for v in g}
    for g in groups:
        subset = set(g)
        f = {i: tuple(j for j in adj[i] if j in subset) for i in g}
        r = {i: tuple(j for j in rev[i] if j in subset) for i in g}
        require(reachable(g[0], f) == subset and reachable(g[0], r) == subset,
                "component not strongly connected")
    condensed = {(owner[i], owner[j]) for i,j in pairs if owner[i] != owner[j]}
    c_adj, c_rev = adjacency(range(len(groups)), condensed)
    incoming = {i: len(c_rev[i]) for i in c_rev}
    queue = [i for i in incoming if not incoming[i]]
    count = 0
    while queue:
        i = queue.pop()
        count += 1
        for j in c_adj[i]:
            incoming[j] -= 1
            if not incoming[j]:
                queue.append(j)
    require(count == len(groups), "condensation has unexpected cycle")
    return tuple(sorted(groups))


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple[tuple[int, int, int], ...]  # anonymous src, dst, source multiplicity


def validate_graph(g):
    require(type(g.n) is int and 2 <= g.n <= MAX_N, "bounded graph extent")
    require(type(g.edges) is tuple, "immutable edge tuple required")
    seen = set()
    for e in g.edges:
        require(type(e) is tuple and len(e)==3 and all(type(v) is int for v in e),
                "nonexact edge record")
        i,j,count = e
        require(0 <= i < g.n and 0 <= j < g.n and 1 <= count <= qc.MAX_LIST_ITEMS,
                "edge bounds")
        require((i,j) not in seen, "duplicate edge identity; no implicit merge")
        seen.add((i,j))
    require(tuple(sorted(g.edges)) == g.edges, "noncanonical anonymous edge order")


def select(out, eligible, sizes):
    pairs = strict_pairs(out, eligible, sizes)
    groups = components(eligible, pairs)
    bounded = [g for g in groups if 2 <= len(g) <= MAX_N]
    hist = Counter(len(g) for g in groups)
    topology = {
        "eligible_query_vertices": len(eligible),
        "strict_pair_positive_edges": len(pairs),
        "strict_pair_source_list_entries": sum(pairs.values()),
        "strong_components": len(groups),
        "component_size_histogram": {str(k): hist[k] for k in sorted(hist)},
        "nontrivial_components": sum(len(g) >= 2 for g in groups),
        "components_above_vertex_cap": sum(len(g) > MAX_N for g in groups),
    }
    if not bounded:
        return None, {**topology, "selection_status": "no_nontrivial_component_within_cap"}
    chosen = min(bounded, key=lambda g: (-len(g),g))
    slot = {v:i for i,v in enumerate(chosen)}
    edges = tuple(sorted((slot[i], slot[j], c) for (i,j),c in pairs.items() if i in slot and j in slot))
    g = Graph(len(chosen), edges)
    validate_graph(g)
    require(components(range(g.n), [(i,j) for i,j,_ in g.edges]) == (tuple(range(g.n)),),
            "selected strict induced graph lost recurrence")
    edge_pairs={(i,j) for i,j,_ in g.edges}
    topology.update({
        "selection_status": "largest_nontrivial_component_within_cap",
        "selected_vertices": g.n,
        "selected_directed_edges": len(g.edges),
        "selected_source_list_entries": sum(c for _,_,c in g.edges),
        "selected_self_edges": sum(i==j for i,j,_ in g.edges),
        "selected_reciprocal_directed_edges": sum((j,i) in edge_pairs for i,j,_ in g.edges),
        "selected_induced_observed_strong_connectivity": True,
        "selected_other_pairs_are_not_anatomical_negatives": True,
        # Anonymous graph digest only. No source ID map or edges in receipt.
        "anonymous_topology_sha256": digest(canonical({"n":g.n,"edges":g.edges})),
    })
    return g, topology


def source_graph(archive, prior_report):
    require(digest(Path(qc.__file__).read_bytes()) == QC_SHA, "QC helper source pin")
    require(digest(Path(cross.__file__).read_bytes()) == CROSS_SHA, "crosscheck helper source pin")
    previous = prior_report.read_bytes()
    require(len(previous)==5148 and digest(previous)==PRIOR_SHA, "prior aggregate byte pin")
    # Admission replay only: not a second claim or experiment on pair agreement.
    replay = json.dumps(cross.run(archive), indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    require(replay == previous, "exact #548 crosscheck replay mismatch")
    raw = qc.read_pinned(archive, "TEN")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = qc.safe_zip(z)
        o = qc.resolve_member(names, cross.OUT)
        s = qc.resolve_member(names, cross.SIZE)
        out, eligible, _ = cross.outgoing_pairs(qc.csv_rows(
            z,o,("query_neuron","outgoing_synapses","outgoing_with_soma")))
        sizes, _ = cross.size_pairs(qc.csv_rows(
            z,s,("pre_neuron_id","post_id","bbx","bby","bbz")))
    return select(out, eligible, sizes)


@dataclass(frozen=True)
class State:
    step: int
    voltage: tuple[int, ...]
    refractory: tuple[int, ...]
    spikes: tuple[int, ...]
    pending: tuple[int, ...]


def initial(n):
    z=(0,)*n
    return State(0,z,z,z,z)


def dense_projector(g, sign):
    # Independent destination-by-source materialized matrix.
    matrix = [[0]*g.n for _ in range(g.n)]
    for i,j,_ in g.edges:
        matrix[j][i] = sign * CURRENT
    def project(spikes):
        return tuple(sum(w*b for w,b in zip(row,spikes)) for row in matrix)
    return project


def sparse_projector(g, sign):
    # Independent source-indexed adjacency, visit only active source rows.
    adj = [[] for _ in range(g.n)]
    for i,j,_ in g.edges:
        adj[i].append(j)
    def project(spikes):
        pending = [0]*g.n
        for i,b in enumerate(spikes):
            if b:
                for j in adj[i]:
                    pending[j] += sign * CURRENT
        return tuple(pending)
    return project


def fingerprint(g, sign, seed):
    return digest(canonical({
        "schema":1,"n":g.n,"edges":g.edges,"sign":sign,"seed_slot":seed,
        "threshold":THRESHOLD,"current":CURRENT,"leak":LEAK,
        "refractory":REFRACTORY,"delay_steps":1,"steps":STEPS,
    }))


def advance(state, project, seed):
    v=[];r=[];sp=[]
    for i,(old,ref,arrival) in enumerate(zip(state.voltage,state.refractory,state.pending)):
        if ref:
            v.append(0);r.append(ref-1);sp.append(0)
            continue
        leak = old - min(LEAK,old) if old > 0 else old + min(LEAK,-old)
        value = leak + arrival + (THRESHOLD if state.step==0 and i==seed else 0)
        if value >= THRESHOLD:
            v.append(0);r.append(REFRACTORY);sp.append(1)
        else:
            v.append(value);r.append(0);sp.append(0)
    spikes=tuple(sp)
    return State(state.step+1,tuple(v),tuple(r),spikes,project(spikes))


def checkpoint(state, fp):
    body = {"schema":1,"fingerprint":fp,"state":{
        "step":state.step,"voltage":state.voltage,"refractory":state.refractory,
        "spikes":state.spikes,"pending":state.pending}}
    return canonical({"body":body,"sha256":digest(canonical(body))})


def no_duplicate_keys(items):
    d={}
    for k,v in items:
        require(k not in d, "duplicate checkpoint key")
        d[k]=v
    return d


def restore(raw, g, fp, project):
    require(type(raw) is bytes and len(raw)<=MAX_CHECKPOINT, "checkpoint cap or type")
    envelope=json.loads(raw,object_pairs_hook=no_duplicate_keys)
    require(type(envelope) is dict and set(envelope)=={"body","sha256"}
            and digest(canonical(envelope["body"]))==envelope["sha256"],"checkpoint digest/schema")
    body=envelope["body"]
    require(type(body) is dict and set(body)=={"schema","fingerprint","state"}
            and body["schema"]==1 and body["fingerprint"]==fp, "checkpoint configuration mismatch")
    s=body["state"]
    require(type(s) is dict and set(s)=={"step","voltage","refractory","spikes","pending"}
            and type(s["step"]) is int and 0<=s["step"]<=STEPS, "checkpoint state schema")
    for k in ("voltage","refractory","spikes","pending"):
        require(type(s[k]) is list and len(s[k])==g.n and all(type(x) is int for x in s[k]),
                "checkpoint vector shape/exact type")
    state=State(s["step"],*(tuple(s[k]) for k in ("voltage","refractory","spikes","pending")))
    require(all(-CURRENT*g.n*STEPS<=x<THRESHOLD for x in state.voltage)
            and all(x in (0,1) for x in state.spikes)
            and all(r==sp*REFRACTORY for r,sp in zip(state.refractory,state.spikes))
            and all(not sp or v==0 for sp,v in zip(state.spikes,state.voltage))
            and project(state.spikes)==state.pending
            and (state.step!=0 or state==initial(g.n)),
            "checkpoint state invariant")
    require(checkpoint(state,fp)==raw, "checkpoint noncanonical bytes")
    return state


def experiment(g, sign):
    validate_graph(g)
    require(type(sign) is int and sign in (-1,1), "explicit unknown-sign model scenario")
    dense, sparse=dense_projector(g,sign),sparse_projector(g,sign)
    c=Counter()
    for seed in tuple(range(g.n)) + (None,):
        ds=ss=initial(g.n)
        fp=fingerprint(g,sign,seed)
        returned=False; final=False; post=0; late=0; after_n=0
        for step in range(STEPS):
            ds,ss=advance(ds,dense,seed),advance(ss,sparse,seed)
            require(ds==ss,"dense/sparse full state divergence")
            c["dense_sparse_full_state_checks"]+=1
            if step+1==SPLIT:
                d_raw,s_raw=checkpoint(ds,fp),checkpoint(ss,fp)
                require(d_raw==s_raw,"dense/sparse checkpoint bytes differ")
                dr,sr=restore(d_raw,g,fp,dense),restore(s_raw,g,fp,sparse)
                require(dr==ds and sr==ss,"checkpoint restore mismatch")
                c["checkpoint_roundtrips"]+=2
            elif step+1>SPLIT:
                dr,sr=advance(dr,dense,seed),advance(sr,sparse,seed)
                require(dr==ds and sr==ss,"split continuation mismatch")
                c["restored_full_state_checks"]+=2
            if seed is None:
                require(not any(ds.voltage+ds.refractory+ds.spikes+ds.pending),
                        "unforced silent control diverged from zero")
                continue
            spikes=sum(ds.spikes)
            if step==0:
                require(spikes==1 and ds.spikes[seed]==1,"initial pulse mismatch")
            else:
                post+=spikes;returned|=bool(ds.spikes[seed])
            if step>=STEPS-16:
                late+=spikes
            if step+1>g.n:
                after_n+=spikes
            if step+1==STEPS:
                final=bool(spikes)
        if seed is None:
            c["silent_control_steps"]+=STEPS
        else:
            c["pulsed_starts"]+=1
            c["post_initial_modeled_spikes"]+=post
            c["starts_with_post_initial_spikes"]+=bool(post)
            c["starts_with_return_to_seed"]+=returned
            c["last_16_step_modeled_spikes"]+=late
            c["starts_active_final_step"]+=final
            c["spikes_after_vertex_count_steps"]+=after_n
    require(c["dense_sparse_full_state_checks"]==(g.n+1)*STEPS
            and c["checkpoint_roundtrips"]==2*(g.n+1)
            and c["restored_full_state_checks"]==2*(g.n+1)*(STEPS-SPLIT),
            "full state comparison coverage")
    return {**c, "after_vertex_count_window_available":g.n<STEPS}


def model_experiments(g):
    cut = Graph(g.n, tuple(e for e in g.edges if e[0]<e[1]))
    empty = Graph(g.n, ())
    require(all(len(c)==1 for c in components(range(g.n),[(i,j) for i,j,_ in cut.edges])),
            "feedback-removal control not acyclic")
    results={}
    for name, graph in (("observed_induced",g),("feedback_cut_dag",cut),("disconnected",empty)):
        variants={}
        for label, sign in (("all_positive_modeled",1),("all_negative_modeled",-1)):
            r=experiment(graph,sign)
            if name=="disconnected" or sign<0:
                require(r["post_initial_modeled_spikes"]==0,"disconnected/negative scenario control failed")
            if name=="feedback_cut_dag":
                require(r["starts_with_return_to_seed"]==0
                        and r["spikes_after_vertex_count_steps"]==0,"DAG recurrence control failed")
            variants[label]=r
        results[name]={
            "vertices":graph.n,"directed_edges":len(graph.edges),
            "source_list_entries_metadata_only":sum(c for _,_,c in graph.edges),
            "scenarios":variants,
        }
    return results


def run(archive, prior_report):
    g, topology=source_graph(archive,prior_report)
    return {
        "schema_version":1,
        "status":"bounded_source_topology_model_experiment_completed" if g else "no_admissible_recurrent_subgraph",
        "base_commit":BASE,
        "source_archive":qc.PINS["TEN"],
        "prior_crosscheck":{"git_blob":PRIOR_BLOB,"sha256":PRIOR_SHA,
                            "helper_sha256":CROSS_SHA,"qc_helper_sha256":QC_SHA,
                            "exact_admission_replay":True},
        "source":qc.SOURCE,"policy":qc.POLICY,"paper":qc.PAPER,
        "topology":topology,
        "model_contract":{"threshold":THRESHOLD,"unit_connection_current":CURRENT,
                          "leak_toward_zero":LEAK,"delay_steps":1,"refractory_steps":REFRACTORY,
                          "abstract_steps":STEPS,"checkpoint_after_steps":SPLIT,
                          "sign":"two explicit modeled scenarios, all-positive and all-negative; unknown source sign",
                          "pulse":"one threshold-unit input at step zero, each anonymous vertex separately, plus silent control",
                          "feedback_cut":"retain source slot < target slot, not matched edge count",
                          "current_magnitude_is_not_source_multiplicity":True},
        "model_experiments":None if g is None else model_experiments(g),
        "actual_adex_runtime_executed":False,
        "physiological_sign_weight_delay_established":False,
        "biological_validation_established":False,
        "functional_integration_ready":False,
        "runtime_changed":False,
        "scope":"Observed strict same-TEN source subgraph; dimensionless integer LIF-like modeled dynamics only. No neural activity, whole-brain, human, or efficacy claim.",
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ten",type=Path,required=True)
    p.add_argument("--prior-report",type=Path,default=DEFAULT_PRIOR)
    a=p.parse_args()
    try:
        r=run(a.ten,a.prior_report)
    except (OSError,ValueError,zipfile.BadZipFile) as exc:
        p.exit(2,"TEN recurrent proof refused: "+str(exc)+"\n")
    print(json.dumps(r,indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
