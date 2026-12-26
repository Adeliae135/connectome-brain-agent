"""Replay the pinned H01 evidence locally, then test unsigned structural pulses.

The only dynamics are synthetic, synchronous binary edge traversal. No
physiological sign/weight, geometry, raw identifiers, or unknown edges enter
the propagation. No new network access, data acquisition or graph export.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from data.microconnectome import h01_network_reconciliation as rec

PROOF = Path(__file__).parents[1] / "empirical/h01/h01_network_reconciliation_summary.json"
PROOF_SHA256 = "c2949aa31de8f135d28248189c1d1c5665925912d41aee7c9f9d437f8c273555"
BASE_REF = "dac4015"
STEPS = 30


def load_proof():
    # Read the exact merged evidence, allowing only Git line-ending conversion.
    text = PROOF.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != PROOF_SHA256:
        raise ValueError("merged proof differs")
    proof = json.loads(text)
    if (proof["kind"] != "h01_partial_network_reconciliation_v1"
            or proof["source_pins"] != json.loads(json.dumps(rec.PINS)) or proof["complete_network"]
            or proof["physiological_sign_qualified"]):
        raise ValueError("unexpected reconciliation scope")
    return proof


def strict_geometry_rows(rows, chunks, known):
    """Only unique raw centroids with identical IDs in both expected indexes."""
    by_geometry = Counter(g for _,_,g,_ in rows)
    pairs, ids = set(), set()
    for i,j,g,_ in rows:
        if g is None or by_geometry[g] != 1 or (i,j) not in known:
            continue
        left = chunks[i,rec.KEYS[0]]
        right = chunks[j,rec.KEYS[1]]
        common = [a for a in left.keys() & right.keys() if left[a][0]==g and right[a]==left[a]]
        if len(common) != 1:
            continue
        aid = common[0]
        if aid in ids:
            raise ValueError("ambiguous geometry-backed identity")
        ids.add(aid)
        pairs.add((i,j))
    return pairs,len(ids)


def read_with_geometry(path, pin, hinted_vertices):
    """One-pass equivalent of pinned read_sites + selected extract_rows.

    The private previous component only bounds which geometry to retain.
    It does not determine the component: recompute that from every endpoint
    and require exact equality before use.
    """
    from fastavro import reader

    if path.stat().st_size != pin["size"]:
        raise ValueError("raw extent")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=pin["sha256"]:
            raise ValueError("raw hash")
    n=0
    data=np.empty((pin["records"],4),dtype=np.int64)
    slots={v:i for i,v in enumerate(hinted_vertices)}
    selected=[]
    with path.open("rb") as f:
        for row in reader(f):
            if n>=len(data):
                raise ValueError("raw row extent exceeded")
            pre=row.get("pre_synaptic_site") or {}
            post=row.get("post_synaptic_partner") or {}
            site=(pre.get("id"),post.get("id"))
            if any(type(x) is not int or not 0<x<2**63 for x in site):
                raise ValueError("invalid or missing synaptic site ID")
            endpoints=(pre.get("neuron_id"),post.get("neuron_id"))
            if any(x is not None and (type(x) is not int or not 0<x<2**63) for x in endpoints):
                raise ValueError("invalid segmentation endpoint")
            data[n]=(*site,*(x if x is not None else 0 for x in endpoints))
            n+=1
            i,j=map(slots.get,endpoints)
            if i is not None and j is not None:
                # Frozen proof has only 14 selected rows; fail closed on extra
                # before retaining any large unexpected geometry inventory.
                if len(selected)>=14:
                    raise ValueError("bounded raw geometry extent exceeded")
                selected.append((i,j,rec.geometry(row),row.get("type")))
    if n!=len(data):
        raise ValueError("raw row count")
    return data,selected


def replay(paths, somas, info, local, previous):
    """Repeat every relevant #525 check, then recover anonymous graph slots.

    Reader is strictly offline; unavailable lists are intentionally preserved.
    The reconstructed proof, including receipt digests and by-ID checks, must
    equal the merged aggregate before any structural result is produced.
    """
    proof = load_proof()
    hint=local/"target-local.json"
    if hint.stat().st_size>16384:
        raise ValueError("private component hint extent")
    hinted=json.loads(hint.read_text(encoding="utf-8"))["vertices"]
    if len(hinted)!=15 or len(set(hinted))!=15 or any(type(v) is not int or not 0<v<2**63 for v in hinted):
        raise ValueError("invalid private component hint")
    a,rows_a=read_with_geometry(paths[0],rec.PINS[0],hinted)
    b,rows_b=read_with_geometry(paths[1],rec.PINS[1],hinted)
    matched,_=rec.load_somas(somas)
    vertices,prior=rec.select_component(a,b,matched)
    if vertices!=hinted:
        raise ValueError("recomputed component differs from private bounded hint")
    pair,_,size,_=rec.choose_pair(a,b,matched)
    if size!=len(vertices) or not set(pair)<=set(vertices):
        raise ValueError("pair component mismatch")
    configs=rec.load_info(info)
    chunks,status,receipts,readers=rec.read_relationships(vertices,pair,configs,local,previous)
    known,unknown,counts=rec.compare_relationships(vertices,prior,chunks,status)
    rows=rows_a+rows_b
    geometry_counts=rec.compare_geometry(rows,prior,chunks,known,unknown)
    i,j=map(vertices.index,pair)
    common=sorted(chunks[i,rec.KEYS[0]].keys() & chunks[j,rec.KEYS[1]].keys())
    checks=[]
    for index,aid in enumerate(common):
        payload,receipt=readers[1].get("by_id",aid,f"byid_A_B_{index}")
        geo,code,relations=rec.decode_annotation(payload)
        if (geo,code)!=chunks[i,rec.KEYS[0]][aid] or relations!=[(pair[0],),(pair[1],)]:
            raise ValueError("independent pair identity")
        checks.append(receipt)
    validated=[dict(vertex_slot=i,relationship=key,status=status[i,key],source=receipts.get((i,key)))
               for i,key in sorted(status)]
    replayed=dict(kind="h01_partial_network_reconciliation_v1",source_pins=rec.PINS,relationship=counts,
                  geometry=geometry_counts,relation_receipts=validated,independent_pair_by_id_receipts=checks,
                  independent_pair_by_id_count=len(checks),complete_network=False,physiological_sign_qualified=False)
    # The published JSON uses lists; normalize the ordinary Python receipt types.
    if json.loads(json.dumps(replayed,sort_keys=True))!=proof:
        raise ValueError("local evidence does not reproduce merged proof")
    strict,strict_ids=strict_geometry_rows(rows,chunks,known)
    expected=geometry_counts["all_raw_geometry_results"].get("both_expected_indexes_exact_unique",0)
    if strict_ids!=expected or len(strict)>strict_ids or not strict<=set(known):
        raise ValueError("strict corroboration scope differs")
    discrepant=set(prior)-set(known)-unknown
    return len(vertices),known,unknown,discrepant,strict,strict_ids,counts


def validate_partition(n,known,unknown,discrepant,strict,strict_ids):
    if not 2<=n<=rec.MAX_VERTICES:
        raise ValueError("invalid bounded component")
    all_pairs={(i,j) for i in range(n) for j in range(n)}
    k=set(known)
    if not (k<=all_pairs and unknown<=all_pairs and discrepant<=all_pairs and strict<=k
            and not (k&unknown or k&discrepant or unknown&discrepant)):
        raise ValueError("invalid overlap or unknown edge")
    if any(type(v) is not int or v<=0 for v in known.values()) or not len(strict)<=strict_ids<=sum(known.values()):
        raise ValueError("invalid corroborated annotation count")
    remaining=all_pairs-k-unknown-discrepant
    return {"segments":n,"ordered_pairs":n*n,"cross_index_positive_pairs":len(k),
            "cross_index_matched_annotation_ids":sum(known.values()),"unavailable_pairs":len(unknown),
            "raw_export_discrepant_observable_pairs":len(discrepant),
            "observable_other_without_verified_intersection":len(remaining),
            "strict_raw_centroid_and_index_pairs":len(strict),"strict_raw_centroid_matched_ids":strict_ids,
            "index_positive_without_strict_raw_centroid_pair":len(k-strict)}


def propagate(n,pairs,steps=STEPS):
    """Vectorized Boolean pulse replay and independent explicit-set reference.

    All input starts are tested, step zero is identity, one unit edge delay,
    no hidden persistence or weights. Traversal may revisit vertices.
    """
    if not 2<=n<=rec.MAX_VERTICES or not 1<=steps<=128:
        raise ValueError("invalid synthetic experiment scope")
    if any(not 0<=u<n or not 0<=v<n for u,v in pairs):
        raise ValueError("invalid pair")
    edges=set(pairs)
    adj=np.zeros((n,n),dtype=np.int16)
    for u,v in edges:
        adj[u,v]=1
    state=np.eye(n,dtype=bool)
    frontier=[{i} for i in range(n)]
    first=np.zeros((n,n),dtype=np.int16)
    reached=np.zeros((n,n),dtype=bool)
    pulse_by_step=[]
    reference_mismatches=0
    survivors_after_n=0 if steps>=n else None
    for t in range(1,steps+1):
        # The binary mask prevents path multiplicity from becoming amplitude.
        state=(state.astype(np.int16) @ adj)>0
        frontier=[{v for u,v in edges if u in s} for s in frontier]
        reference=np.array([[j in s for j in range(n)] for s in frontier],dtype=bool)
        reference_mismatches+=int(np.count_nonzero(state!=reference))
        first[(first==0)&state]=t
        reached|=state
        pulse_by_step.append(int(state.sum()))
        if t==n:
            survivors_after_n=int(state.any(axis=1).sum())
    if reference_mismatches:
        raise ValueError("structural pulse reference mismatch")

    # Independent SCC check: sparse-graph algorithm vs transitive closure.
    # A reachable vertex is recurrent only if it belongs to a directed cycle.
    closure=adj.astype(bool)
    for k in range(n):
        closure |= closure[:,k,None] & closure[None,k,:]
    _,labels=connected_components(adj,directed=True,connection="strong")
    components=[np.flatnonzero(labels==i) for i in np.unique(labels)]
    cyclic=[c for c in components if len(c)>1 or adj[c[0],c[0]]]
    cyclic_vertices=sum(len(c) for c in cyclic)
    if cyclic_vertices!=np.trace(closure):
        raise ValueError("cycle reference mismatch")
    if steps>=n and not np.array_equal(closure,reached):
        raise ValueError("reachability reference mismatch")
    cycle_reachable=closure[:,np.diag(closure)].any(axis=1)
    if steps>=n and survivors_after_n!=int(cycle_reachable.sum()):
        raise ValueError("long pulse reference mismatch")
    return {
        "edges":len(edges),"starts":n,"steps":steps,"reference_boolean_checks":n*n*steps,
        "reference_mismatches":reference_mismatches,
        "cyclic_strong_components":len(cyclic),"vertices_on_observed_directed_cycles":cyclic_vertices,
        "max_cyclic_component_size":max(map(len,cyclic),default=0),
        "reachable_ordered_pairs":int(closure.sum()),"reachable_nonself_pairs":int(closure.sum()-np.trace(closure)),
        "starts_reaching_an_observed_cycle":int(cycle_reachable.sum()),
        "starts_with_nonzero_step_n":survivors_after_n,
        "starts_with_return_to_self_within_horizon":int(np.trace(reached)),
        "max_first_positive_walk_length_within_horizon":int(first.max()),
        "pulse_count_by_step_all_starts":pulse_by_step,
        "total_pulse_events_over_horizon":sum(pulse_by_step),
        "starts_with_nonzero_final_step":int(state.any(axis=1).sum())
    }


def run(paths,somas,info,local,previous):
    n,known,unknown,discrepant,strict,strict_ids,counts=replay(paths,somas,info,local,previous)
    coverage=validate_partition(n,known,unknown,discrepant,strict,strict_ids)
    if (n,coverage["cross_index_positive_pairs"],coverage["cross_index_matched_annotation_ids"],
        coverage["unavailable_pairs"],coverage["raw_export_discrepant_observable_pairs"])!=(15,13,35,15,3):
        raise ValueError("unexpected pinned topology scope")
    return {"kind":"h01_observed_structural_pulse_v1","source_reconciliation_commit":BASE_REF,
            "source_reconciliation_sha256":PROOF_SHA256,"coverage":coverage,
            "cross_index_relationships_only":propagate(n,set(known)),
            "strict_raw_centroid_and_index_corroboration":propagate(n,strict),
            "qualification":{"complete_network":False,"physiological_sign_or_weight_qualified":False,
                             "anatomical_missingness_imputed":False,"model_promotion":False,
                             "dynamics":"synthetic binary directed traversal, one edge per step; no amplitude or physical time"},
            "source_receipts_replayed":counts["relationship_coverage"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("first","second","somas","info","local","previous","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError("refuse overwrite")
    result=run((a.first,a.second),a.somas,a.info,a.local,a.previous)
    with a.output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
