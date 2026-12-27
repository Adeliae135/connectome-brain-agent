"""Diagnostic of the previously disclosed H01 layer contrast, in CSV-axis units only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

PROTOCOL_SHA = '9b738b3b35f7c0ae09b88ab323cd9cbfb0e6625c5934ed2d7b301cb8c99cb8e3'
PREVIOUS_SHA = '6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae'
PREVIOUS_CODE_SHA = 'd60f71bdff298d2f4895cd853d291b863ddca0f95125c593f1f9eb653b59063b'
VIEWER_SHA = 'e77db7b5e2454062a8161563632e6a7b780fed88bac3e188fa8095fb4f53ccea'
SYN_INFO_SHA = '3b81ffe96235db87df8c906cce615a386342fa28a8bc4d9b8ab18068d30cdd35'
NUM = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',re.ASCII)


def pinned_json(path, digest):
    raw=path.read_text(encoding='utf-8').encode()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('pinned aggregate/metadata mismatch')
    return json.loads(raw)


def coordinate(value):
    if not isinstance(value,str) or len(value)>64 or not NUM.fullmatch(value.strip()):
        return None
    try:
        d=Decimal(value.strip())
        if not d.is_finite() or abs(d.as_tuple().exponent)>64 or abs(d.adjusted())>64:
            return None
        return Fraction(d)
    except (InvalidOperation,ValueError,OverflowError):
        return None


def load_coordinates(path, matched, *, require_pin=True):
    from data.microconnectome import h01_soma_link_proof as so
    # Run original source QC again; coordinate join cannot reinterpret identity.
    verified,_=so.load_somas(path,require_pin=require_pin)
    if verified!=matched:
        raise ValueError('soma identity map changed')
    out={}
    with path.open(encoding='utf-8',newline='') as f:
        r=csv.DictReader(f)
        if tuple(r.fieldnames)!=so.FIELDS:
            raise ValueError('soma header changed')
        for row in r:
            rep=so.integer(row['c3_rep_strict'])
            if rep not in matched:
                continue
            if matched[rep]!=(so.integer(row['soma_id']), row['celltype'],row['layer']) or so.integer(row['c3_rep_manual'])!=rep or rep in out:
                raise ValueError('coordinate to soma identity mismatch')
            xyz=tuple(coordinate(row[a]) for a in ('x','y','z'))
            out[rep]=xyz if all(x is not None for x in xyz) else None
    if out.keys()!=matched.keys():
        raise ValueError('missing/mismatched exact coordinate join')
    return out


def separation(a,b):
    if a is None or b is None:
        return None
    d=tuple(abs(x-y) for x,y in zip(a,b,strict=True))
    return d if any(d) else None


def within_ratio(d,c):
    # Exact rational comparison; no epsilon that changes units or zero semantics.
    return d is not None and c is not None and all(3*v<=4*u and 3*u<=4*v for u,v in zip(d,c,strict=True))


def logs(d,c):
    if not within_ratio(d,c):
        raise ValueError('unmatched separations')
    return tuple(float(math.log(float(v/u))) if u else 0.0 for u,v in zip(d,c,strict=True))


def key(prefix,arm,*ids):
    return hashlib.sha256(':'.join([prefix,arm,*map(str,ids)]).encode('ascii')).digest()


def match(edges,whole_raw,types,layers,coords,arm):
    vs={v for e in edges for v in e}
    if set(types)!=vs or set(layers)!=vs or set(coords)!=vs or not set(edges)<=set(whole_raw):
        raise ValueError('fold context mismatch')
    if any(l is not None and (type(l) is not int or not 1<=l<=6) for l in layers.values()):
        raise ValueError('invalid layer label')
    cases=sorted((u,v) for u,v in edges if u!=v and layers[u] is not None and layers[v] is not None)
    valid_cases={}; malformed=coincident=0
    for u,v in cases:
        if coords[u] is None or coords[v] is None:
            malformed+=1;continue
        d=separation(coords[u],coords[v])
        if d is None:
            coincident+=1;continue
        valid_cases[u,v]=d
    if not cases or 100*len(valid_cases)<95*len(cases):
        return [],{'eligible_prior_labeled_nonself_directions':len(cases),'invalid_coordinate_case_directions':malformed,
            'coincident_soma_case_directions':coincident,'coordinate_complete_noncoincident':len(valid_cases),
            'not_attempted_due_to_coordinate_coverage':len(valid_cases),'no_geometric_candidate':0,
            'candidate_consumed_by_prior_assignment':0,'matched':0}
    candidate_rows={}
    for (u,v),d in valid_cases.items():
        choices=[]
        for w in vs:
            if w==u or w==v or types[w]!=types[v] or layers[w] is None or coords[w] is None or (u,w) in whole_raw:
                continue
            c=separation(coords[u],coords[w])
            if within_ratio(d,c):
                costs=logs(d,c)
                choices.append((sum(abs(x) for x in costs),key('h01-spatial-control-v1',arm,u,v,w),w))
        candidate_rows[u,v]=sorted(choices)
    order=sorted(candidate_rows,key=lambda q:(len(candidate_rows[q]),key('h01-spatial-match-v1',arm,*q),q))
    used=set(); assignments=[]; exhausted=0
    for u,v in order:
        choices=candidate_rows[u,v]
        w=next((w for _,_,w in choices if (u,w) not in used),None)
        if w is None:
            exhausted+=bool(choices);continue
        used.add((u,w));assignments.append((u,v,w))
    no_candidates=sum(not v for v in candidate_rows.values())
    if len(assignments)+exhausted+no_candidates!=len(candidate_rows) or len(candidate_rows)+malformed+coincident!=len(cases):
        raise ValueError('matching counts not conserved')
    matchup={'eligible_prior_labeled_nonself_directions':len(cases),'invalid_coordinate_case_directions':malformed,
        'coincident_soma_case_directions':coincident,'coordinate_complete_noncoincident':len(candidate_rows),
        'not_attempted_due_to_coordinate_coverage':0,'no_geometric_candidate':no_candidates,'candidate_consumed_by_prior_assignment':exhausted,'matched':len(assignments)}
    verify_matches(assignments,cases,whole_raw,types,layers,coords)
    return assignments,matchup


def verify_matches(assignments,cases,whole_raw,types,layers,coords):
    known_cases=set(cases); seen_cases=set(); seen_controls=set()
    for u,v,w in assignments:
        if ((u,v) in seen_cases or (u,v) not in known_cases or (u,w) in seen_controls or (u,w) in whole_raw or w==u or w==v
                or w not in coords or layers[w] is None or types[w]!=types[v] or not within_ratio(separation(coords[u],coords[v]),separation(coords[u],coords[w]))):
            raise ValueError('matching invariant failed')
        seen_cases.add((u,v));seen_controls.add((u,w))


def evaluate(assignments,coverage,layers,coords):
    n=len(assignments); eligible=coverage['eligible_prior_labeled_nonself_directions']; complete=coverage['coordinate_complete_noncoincident']
    if n!=coverage['matched']:
        raise ValueError('match report count mismatch')
    outcomes=Counter((layers[u]==layers[v],layers[u]==layers[w]) for u,v,w in assignments)
    vals=[logs(separation(coords[u],coords[v]),separation(coords[u],coords[w])) for u,v,w in assignments]
    mean=[math.fsum(axis)/n for axis in zip(*vals,strict=True)] if n else None
    median=[statistics.median(abs(x) for x in axis) for axis in zip(*vals,strict=True)] if n else None
    balance_ok=bool(n and all(abs(x)<=math.log(1.05) for x in mean) and all(x<=math.log(1.20) for x in median))
    coordinate_ok=bool(eligible and 100*complete>=95*eligible)
    enough=bool(n>=100 and 2*n>=eligible)
    effect=(outcomes[True,False]-outcomes[False,True])/n if n else None
    positive=bool(coordinate_ok and enough and balance_ok and effect is not None and 10*(outcomes[True,False]-outcomes[False,True])>=n)
    return {**coverage,'balance':{'axis_order':['x','y','z'],'mean_signed_log_separation_ratio':mean,'median_absolute_log_separation_ratio':median,
                                  'passed':balance_ok},'coordinate_coverage_passed':coordinate_ok,'match_coverage_passed':enough,
        'matched_outcomes':{'both_same':outcomes[True,True],'case_only_same':outcomes[True,False],
                            'control_only_same':outcomes[False,True],'both_cross_layer':outcomes[False,False]},
        'case_minus_control_same_layer_fraction':effect,'descriptive_residual_excess_supported':positive,
        'status':'qualified_for_conditional_diagnostic' if coordinate_ok and enough and balance_ok else 'insufficient_for_matched_contrast'}


def run(first,second,somas,previous_selection,previous_replay,viewer,syn_info,protocol):
    from data.microconnectome import h01_disjoint_soma_layers as prior
    from data.microconnectome import h01_soma_link_proof as so
    from data.microconnectome import h01_two_shard as tw
    from data.microconnectome import h01_network_reconciliation as rec

    if hashlib.sha256(protocol.read_text(encoding='utf-8').encode()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError('locked spatial protocol mismatch')
    base=Path(prior.__file__).resolve().parent
    if hashlib.sha256(Path(prior.__file__).read_text(encoding='utf-8').encode()).hexdigest()!=PREVIOUS_CODE_SHA:
        raise ValueError('prior implementation mismatch')
    prior.verify_sources(base,base.parents[1]/'docs/H01_DISJOINT_SOMA_LAYER_PROTOCOL.md')
    if hashlib.sha256((base.parents[1]/'docs/H01_DISJOINT_SOMA_LAYER_AMENDMENT.md').read_text(encoding='utf-8').encode()).hexdigest()!=prior.AMENDMENT_SHA:
        raise ValueError('prior amendment mismatch')
    # The caller first runs the original raw-source CLI; replay must byte-match its public record.
    previous=pinned_json(previous_replay,PREVIOUS_SHA)
    if previous!=pinned_json(base.parent/'empirical/h01/h01_disjoint_soma_layer_summary.json',PREVIOUS_SHA):
        raise ValueError('historical report replay differs')
    dims=pinned_json(viewer,VIEWER_SHA)['dimensions']; sd=pinned_json(syn_info,SYN_INFO_SHA)['dimensions']
    if dims!=sd or dims!={'x':[8e-9,'m'],'y':[8e-9,'m'],'z':[3.3e-8,'m']}:
        raise ValueError('unexpected viewer/annotation coordinate metadata')
    # Independently reconstruct raw union and the exact prior split; no processed caches are loaded.
    a,ma=tw.read_sites(first,tw.PINS[0]);b,mb=tw.read_sites(second,tw.PINS[1]);ms,_=so.load_somas(somas)
    if [ma,mb]!=previous['source_endpoint_qc']:
        raise ValueError('previous source endpoint QC mismatch')
    named={v for v,(_,t,_) in ms.items() if t in prior.NAMES}
    raw=prior.named_edges(a,named)+prior.named_edges(b,named)
    if prior.counts(raw)!=previous['named_raw_union']:
        raise ValueError('previous raw directed union mismatch')
    old_vs,old_pairs=rec.select_component(a,b,ms) # unique raw site pairs checked within/cross shards
    old,other=prior.corrected_prior(raw,old_vs,old_pairs,previous_selection)
    arms=prior.partition(raw,old,other)
    for arm in ('A','B'):
        if prior.summarize_fold(arms[arm],ms,arm)!=previous['folds'][arm]:
            raise ValueError('previous fold aggregate mismatch')
    # No layer contrast is tested until the earlier evidence is revalidated.
    coords=load_coordinates(somas,ms)
    result={}
    for arm in ('A','B'):
        edges=arms[arm]; vs={v for uv in edges for v in uv}
        ts={v:ms[v][1] for v in vs}; ls={v:prior.source_layer(ms[v][2]) for v in vs}
        xy={v:coords[v] for v in vs}
        assignments,cover=match(edges,raw,ts,ls,xy,arm)
        if cover['eligible_prior_labeled_nonself_directions']!=previous['folds'][arm]['secondary_null']['eligible_nonself_fully_labeled_directions']:
            raise ValueError('filtered case count changed')
        # Re-run with reversed ordering and a label bijection before any outcome.
        reversed_xy=dict(reversed(list(xy.items()))); reversed_ls={v:(7-l if l is not None else None) for v,l in reversed(list(ls.items()))}
        alt,alt_counts=match(dict(reversed(list(edges.items()))),raw,ts,reversed_ls,reversed_xy,arm)
        if assignments!=alt or cover!=alt_counts:
            raise ValueError('outcome-blind matching invariance failed')
        z=evaluate(assignments,cover,ls,xy)
        z['match_order_and_layer_renaming_invariance']=True
        z['case_vertex_coordinate_missing']=sum(s is None for s in xy.values())
        result[arm]=z
    return {'kind':'h01_previous_soma_layer_spatial_diagnostic_v1','protocol_sha256':PROTOCOL_SHA,
        'previous_report_replay_sha256':PREVIOUS_SHA,'previous_implementation_sha256':PREVIOUS_CODE_SHA,
        'sources': previous['sources'],'source_endpoint_qc':previous['source_endpoint_qc'],
        'viewer_sha256':VIEWER_SHA,'synapse_metadata_sha256':SYN_INFO_SHA,
        'viewer_and_synapse_dimensions_agree':True,'viewer_dimensions_not_assigned_to_csv':True,
        'distance_metric':'coordinate-axis absolute separations; no physical unit conversion',
        'folds':result,'both_folds_support_conditional_residual_excess':all(z['descriptive_residual_excess_supported'] for z in result.values()),
        'qualification':{'fresh_evidence':False,'independent_biological_replication':False,'physical_distances_verified':False,
            'nonobserved_controls_are_confirmed_disconnected':False,'biological_connection_probability_inferred':False,
            'inferential_significance_claimed':False,'region_registered':False,'runtime_or_model_promoted':False}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('first','second','somas','previous-selection','previous-replay','viewer','syn-info','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--protocol',type=Path,default=Path(__file__).resolve().parents[2]/'docs/H01_SOMA_SPATIAL_CONTROL_PROTOCOL.md')
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError('refuse overwrite')
    report=run(a.first,a.second,a.somas,a.previous_selection,a.previous_replay,a.viewer,a.syn_info,a.protocol)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
