"""Exact-role raw H01 site-token consistency, not anatomical ground truth."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

PROTOCOL_SHA='5db12bba18340025ef8b3d245c0a2178fc613d9f633dcbd2ed856528bd09f66c'
PREVIOUS_SHA='6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae'
SOURCE_BLOBS={'h01_unsigned_proof.py':'a3717f90ad22f2b95611f7d6bdbe42cdc8d84056',
 'h01_two_shard.py':'1b19a4978837de6a18685d8d477cffecf46e56fa','h01_soma_link_proof.py':'e156e1347c0a8bd1d0ad3f2445b08774f3892481'}
CLASSES=('SPINY_ATYPICAL','SPINY_STELLATE','UNCLASSIFIED_NEURON')
NAMED=('PYRAMIDAL','INTERNEURON')
TOKENS=('AXON','AIS','DENDRITE','SOMA','CILIA','source_UNKNOWN','null','empty','unsupported')
RECOGNIZED={t:i for i,t in enumerate(TOKENS[:5])}
ROLES=('pre_synaptic_site','post_synaptic_partner')
ENDPOINT=('endpoint_consistent','endpoint_missing','endpoint_conflict')
LABEL=('consistent_known_token','not_fully_labeled','known_label_conflict')


def token(value):
    if value is None: return 6
    if type(value) is not str: raise ValueError('invalid source token type')
    if value=='':return 7
    if value=='UNKNOWN':return 5
    return RECOGNIZED.get(value,8)


def source_verify(base,digest_doc,prior_path):
    if hashlib.sha256(digest_doc.read_text(encoding='utf-8').encode()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError('frozen protocol mismatch')
    for name,sha in SOURCE_BLOBS.items():
        b=(base/name).read_text(encoding='utf-8').encode()
        if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=sha: raise ValueError('merged source changed')
    b=prior_path.read_text(encoding='utf-8').encode()
    if hashlib.sha256(b).hexdigest()!=PREVIOUS_SHA: raise ValueError('prior aggregate mismatch')
    return json.loads(b)


def schema_check(schema):
    fields={v['name']:v['type'] for v in schema['fields']}
    for role in ROLES:
        parts=fields[role]
        records=[v for v in parts if isinstance(v,dict) and v.get('type')=='record'] if isinstance(parts,list) else [parts]
        if len(records)!=1:raise ValueError('unsupported role schema')
        fs={v['name']:v['type'] for v in records[0]['fields']}
        if fs.get('id')!=['null','long'] or fs.get('neuron_id')!=['null','long'] or fs.get('class_label')!=['null','string']:
            raise ValueError('unsupported site/segment/label schema')


def read(path,pin):
    from fastavro import reader
    if path.stat().st_size!=pin['size']:raise ValueError('source extent')
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=pin['sha256']:raise ValueError('source hash')
    rows=np.empty((pin['records'],6),dtype=np.int64); count=mpre=mpost=both=0
    with path.open('rb') as f:
        r=reader(f);schema_check(r.writer_schema)
        for rec in r:
            if count>=len(rows):raise ValueError('source record bound')
            p,q=(rec.get(k) or {} for k in ROLES)
            ids=(p.get('id'),q.get('id')); seg=(p.get('neuron_id'),q.get('neuron_id'))
            if any(type(x) is not int or not 0<x<2**63 for x in ids):raise ValueError('invalid site identity')
            if any(x is not None and (type(x) is not int or not 0<x<2**63) for x in seg):raise ValueError('invalid endpoint identity')
            mpre+=seg[0] is None;mpost+=seg[1] is None;both+=seg[0] is None and seg[1] is None
            rows[count]=(*ids,*(x if x is not None else 0 for x in seg),token(p.get('class_label')),token(q.get('class_label')))
            count+=1
    if count!=len(rows):raise ValueError('source record extent')
    return rows,{'records':count,'missing_pre':mpre,'missing_post':mpost,'both_missing':both}


def select(matched):
    rare={v:t for v,(_,t,_) in matched.items() if t in CLASSES}
    named={v for v,(_,t,_) in matched.items() if t in NAMED}
    if rare.keys()&named:raise ValueError('prior named overlap')
    return rare


def bins(counter,names):return {k:counter[k] for k in names}


def summarize_role(a,b,rare,role):
    # The role/site key becomes eligible if ANY occurrence is rare-linked.
    # Subsequently include all other occurrences, even missing or conflicting.
    keys=np.fromiter(rare,dtype=np.int64,count=len(rare))
    relevant=np.union1d(a[np.isin(a[:,role+2],keys),role],b[np.isin(b[:,role+2],keys),role])
    groups=[]
    for shard,arr in enumerate((a,b)):
        sub=arr[np.isin(arr[:,role],relevant)][:,[role,role+2,role+4]]
        groups.append(np.column_stack((sub,np.full(len(sub),shard,dtype=np.int64))))
    all_rows=np.concatenate(groups,axis=0);all_rows=all_rows[np.argsort(all_rows[:,0],kind='stable')]
    # Format: site ID, endpoint ID, original exact token class, shard index.
    bounds=np.r_[0,np.flatnonzero(all_rows[1:,0]!=all_rows[:-1,0])+1,len(all_rows)] if len(all_rows) else np.array([0])
    endpoint_counts=Counter();label_counts=Counter();joint=Counter();ost=Counter();cross=Counter();repeat=Counter();status_by_type={t:Counter() for t in CLASSES}
    by_type_occ={t:Counter() for t in CLASSES}; by_type_keys={t:Counter() for t in CLASSES}; participating={t:set() for t in CLASSES};stable={};within=[0,0]; total_occ=0; cross_stable=0; cross_conflict=0; unique_cross=0
    for start,stop in zip(bounds[:-1],bounds[1:],strict=True):
        block=all_rows[start:stop];sid=int(block[0,0]); seg={int(i) for i in block[:,1]};ls={int(i) for i in block[:,2]};sh=Counter(map(int,block[:,3]));
        if not any(v in rare for v in seg) or any(not 0<=k<len(TOKENS) for k in ls):raise ValueError('invalid eligible group')
        for row in block:
            rep=int(row[1]);code=int(row[2]);ost[TOKENS[code]]+=1
            if rep in rare:
                by_type_occ[rare[rep]][TOKENS[code]]+=1;participating[rare[rep]].add(rep)
        ekh='endpoint_conflict' if len(seg-{0})>1 else ('endpoint_missing' if 0 in seg else 'endpoint_consistent')
        known=ls&set(RECOGNIZED.values());lkh='known_label_conflict' if len(known)>1 else ('not_fully_labeled' if ls-set(RECOGNIZED.values()) else 'consistent_known_token')
        ok=ekh==ENDPOINT[0] and lkh==LABEL[0]
        endpoint_counts[ekh]+=1;label_counts[lkh]+=1;joint[(ekh,lkh)]+=1;total_occ+=len(block)
        if ekh==ENDPOINT[0]:
            rep=next(iter(seg));t=rare[rep];status_by_type[t][lkh]+=1
            if ok:
                code=next(iter(known));stable[sid]=(rep,code);by_type_keys[t][TOKENS[code]]+=1
        if len(block)>1:
            repeat['site_keys']+=1;repeat[(ekh,lkh)]+=1
        for i in (0,1):within[i]+=sh[i]>=2
        if len(sh)==2:
            unique_cross+=1;cross[(ekh,lkh)]+=1;cross_stable+=ok;cross_conflict+=(ekh=='endpoint_conflict' or lkh=='known_label_conflict')
    n=len(relevant)
    if sum(endpoint_counts.values())!=n or sum(label_counts.values())!=n or sum(joint.values())!=n or sum(ost.values())!=len(all_rows) or total_occ!=len(all_rows) or sum(cross.values())!=unique_cross:
        raise ValueError('site label counts not conserved')
    mat=lambda ct:[[ct[x,y] for y in LABEL] for x in ENDPOINT]
    result={'eligible_role_site_keys':n,'occurrences_all_source_rows_for_keys':total_occ,'occurrence_source_token_counts':bins(ost,TOKENS),
        'endpoint_status':bins(endpoint_counts,ENDPOINT),'source_token_status':bins(label_counts,LABEL),'endpoint_by_token_status':mat(joint),
        'endpoint_status_row_order':list(ENDPOINT),'token_status_column_order':list(LABEL),'repeat_keys':repeat['site_keys'],
        'repeat_endpoint_by_token_status':mat(repeat),'within_shard_repeated_keys':within,
        'cross_shard_repeated_keys':unique_cross,'cross_shard_endpoint_by_token_status':mat(cross),'cross_shard_stable_endpoint_and_recognized_token':cross_stable,
        'cross_shard_keys_with_endpoint_or_known_token_conflict':cross_conflict,
        'cross_shard_internal_stability_gate':bool(unique_cross>=20 and 10*cross_stable>=9*unique_cross and cross_conflict==0),
        'stable_endpoint_and_recognized_token_keys':len(stable),
        'by_source_soma_morphology':{t:{'participating_selected_segments':len(participating[t]),
            'rare_endpoint_occurrence_source_tokens':bins(by_type_occ[t],TOKENS),'consistent_endpoint_site_key_token_status':bins(status_by_type[t],LABEL),
            'consistent_endpoint_stable_recognized_site_tokens':bins(by_type_keys[t],TOKENS[:5])} for t in CLASSES}}
    return result,stable,participating,set(map(int,relevant))


def pair_summary(a,b,rare,pre_stable,post_stable):
    keys=np.fromiter(rare,dtype=np.int64,count=len(rare));counts=Counter();tcounts=Counter(); stable_directions=set();both=0; self_records=0; one=0
    for arr in (a,b):
        chosen=arr[np.isin(arr[:,2],keys)&np.isin(arr[:,3],keys)]
        for row in chosen:
            i,j,u,v,code,post=map(int,row);counts[u,v]+=1;self_records+=u==v
            p=pre_stable.get(i)==(u,code);q=post_stable.get(j)==(v,post)
            if p and q:
                tcounts[TOKENS[code],TOKENS[post]]+=1;stable_directions.add((u,v));both+=1
            elif p or q:one+=1
    if tcounts.total()!=both or both+one>counts.total():raise ValueError('pair label counts not conserved')
    return {'distinct_directed_segment_pairs':len(counts),'site_pair_records':counts.total(),
            'self_site_pair_records':self_records,'self_directed_segment_pairs':sum(u==v for u,v in counts),
            'site_pair_records_both_endpoints_stable_and_recognized':both,
            'site_pair_records_one_endpoint_stable_and_recognized':one,
            'site_pair_records_neither_endpoint_stable_and_recognized':counts.total()-one-both,
            'directions_with_at_least_one_both_stable_site_pair_record':len(stable_directions),
            'stable_recognized_source_tokens_axis_order':list(TOKENS[:5]),
            'stable_site_pair_token_matrix_pre_rows_post_columns':[[tcounts[u,v] for v in TOKENS[:5]] for u in TOKENS[:5]]}


def run(first,second,somas,protocol,prior_path):
    from data.microconnectome import h01_two_shard as tw
    from data.microconnectome import h01_soma_link_proof as so
    prior=source_verify(Path(tw.__file__).resolve().parent,protocol,prior_path)
    ms,_=so.load_somas(somas);rare=select(ms)
    a,ma=read(first,tw.PINS[0]);b,mb=read(second,tw.PINS[1]);
    if [ma,mb]!=prior['source_endpoint_qc']:raise ValueError('prior source missingness changed')
    # Use unmodified exact merged site-pair uniqueness checks, prior to group interpretation.
    ua,ub=(tw.unique_sites(np.ascontiguousarray(arr[:,:4])) for arr in (a,b))
    if len(np.intersect1d(ua,ub,assume_unique=True)): raise ValueError('cross-shard duplicate raw site pair')
    pre,ps,pp,pk=summarize_role(a,b,rare,0);post,qs,qp,qk=summarize_role(a,b,rare,1)
    paired=pair_summary(a,b,rare,ps,qs)
    return {'kind':'h01_disjoint_raw_site_class_consistency_v1','protocol_sha256':PROTOCOL_SHA,'previous_named_soma_layer_aggregate_sha256':PREVIOUS_SHA,
        'sources':prior['sources'],'merged_source_git_blobs':SOURCE_BLOBS,'source_endpoint_qc':[ma,mb],'distinct_original_site_pair_records':int(len(ua)+len(ub)),
        'duplicate_original_site_pair_records':0,'selected_source_soma_morphology_counts':bins(Counter(rare.values()),CLASSES),
        'selected_segments_overlap_with_previous_named_population':0,
        'selected_segments_participating_in_any_raw_role':{t:len(pp[t]|qp[t]) for t in CLASSES},
        'role_summaries':{ROLES[0]:pre,ROLES[1]:post},'selected_eligible_numeric_site_ids_observed_in_both_role_namespaces_not_merged':len(pk&qk),
        'both_selected_endpoint_raw_pairs':paired,
        'both_roles_internal_cross_shard_stability_gate':pre['cross_shard_internal_stability_gate'] and post['cross_shard_internal_stability_gate'],
        'qualification':{'source_tokens_are_nullable_literal_strings':True,'biological_compartments_verified':False,
            'true_cell_subtypes_verified':False,'independent_annotation_validation':False,'complete_cell_or_connectome':False,
            'physiological_polarity_or_weight_assigned':False,'runtime_activated':False,'model_promotion':False}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('first','second','somas','output'):
        p.add_argument('--'+n,type=Path,required=True)
    base=Path(__file__).resolve().parents[2]
    p.add_argument('--protocol',type=Path,default=base/'docs/H01_DISJOINT_SITE_CLASS_PROTOCOL.md')
    p.add_argument('--prior',type=Path,default=base/'data/empirical/h01/h01_disjoint_soma_layer_summary.json')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('refuse overwrite')
    r=run(a.first,a.second,a.somas,a.protocol,a.prior)
    with a.output.open('x',encoding='utf-8',newline='\n') as f:json.dump(r,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
