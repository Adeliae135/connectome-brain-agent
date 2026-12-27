from collections import Counter
from pathlib import Path
import hashlib,json
import numpy as np
import pytest
from data.microconnectome import h01_disjoint_site_class as x
from data.microconnectome import h01_two_shard as tw


def arr(*rows):return np.array(rows,dtype=np.int64).reshape(-1,6)


@pytest.mark.parametrize('value,code',[('AXON',0),('AIS',1),('DENDRITE',2),('SOMA',3),('CILIA',4),('UNKNOWN',5),(None,6),('',7),('axon',8),('AXON ',8),('NEW',8)])
def test_only_exact_tokens(value,code):assert x.token(value)==code


def test_schema_declared_nullable_string_and_ids():
    site=dict(type='record',fields=[dict(name=n,type=['null',typ]) for n,typ in [('id','long'),('neuron_id','long'),('class_label','string')]])
    schema={'fields':[{'name':r,'type':['null',site]} for r in x.ROLES]};x.schema_check(schema)
    site['fields'][-1]['type']=['null','long']
    with pytest.raises(ValueError,match='schema'):x.schema_check(schema)
    with pytest.raises(ValueError,match='token'):x.token(11)


def test_disjoint_soma_class_selection():
    assert x.select({1:(11,'PYRAMIDAL','L2'),2:(12,'SPINY_ATYPICAL','L4'),3:(13,'UNCLASSIFIED_NEURON',''),4:(14,'INTERNEURON','L5'),5:(15,'SPINY_STELLATE','L4'),6:(16,'OTHER','')})=={2:'SPINY_ATYPICAL',3:'UNCLASSIFIED_NEURON',5:'SPINY_STELLATE'}


def test_grouping_all_occurrences_conflicts_and_namespaces():
    a=arr((1,10,100,200,0,2), (2,11,100,201,0,0), (3,12,100,201,1,2), (4,1,100,201,0,2),
          (5,13,100,201,0,2), (6,14,100,201,5,2), (7,15,100,201,0,2), (7,16,100,201,0,2))
    b=arr((1,20,100,202,0,2),(2,21,0,202,0,2),(3,22,999,202,1,2),(4,23,100,202,2,2),(5,24,100,202,5,2), (8,25,999,202,0,2))
    rare={100:'SPINY_ATYPICAL',200:'UNCLASSIFIED_NEURON'}
    pre,p,_,pk=x.summarize_role(a,b,rare,0);post,q,_,qk=x.summarize_role(a,b,rare,1)
    assert pre['eligible_role_site_keys']==7 and pre['occurrences_all_source_rows_for_keys']==13
    assert pre['cross_shard_repeated_keys']==5 and pre['cross_shard_stable_endpoint_and_recognized_token']==1
    assert pre['cross_shard_keys_with_endpoint_or_known_token_conflict']==2 and not pre['cross_shard_internal_stability_gate']
    assert pre['endpoint_status']=={'endpoint_consistent':5,'endpoint_missing':1,'endpoint_conflict':1}
    assert pre['source_token_status']=={'consistent_known_token':4,'not_fully_labeled':2,'known_label_conflict':1}
    assert pre['within_shard_repeated_keys']==[1,0] and pre['repeat_keys']==6
    assert p=={1:(100,0),7:(100,0)} and q=={10:(200,2)}
    assert pk&qk==set() and post['eligible_role_site_keys']==1
    pairs=x.pair_summary(a,b,rare,p,q);assert pairs['site_pair_records']==1 and pairs['site_pair_records_both_endpoints_stable_and_recognized']==1
    assert pairs['stable_site_pair_token_matrix_pre_rows_post_columns'][0][2]==1
    # Numeric ID 1 appearing in both roles must remain separate and not be pooled.
    c=arr((1,1,100,200,0,2));z=arr((1,99,100,999,0,0))
    _,pre_s,_,pre_k=x.summarize_role(c,z,rare,0);_,post_s,_,post_k=x.summarize_role(c,z,rare,1)
    assert pre_k&post_k=={1} and pre_s[1]!=(post_s[1])


def test_gate_does_not_discard_missing_or_conflicting_keys():
    a=arr(*[(i,1000+i,100,200,0,2) for i in range(1,23)])
    b=arr(*[(i,2000+i,100,201,0,3) for i in range(1,23)])
    c={100:'SPINY_STELLATE'}
    z,*_=x.summarize_role(a,b,c,0);assert z['cross_shard_repeated_keys']==22 and z['cross_shard_internal_stability_gate']
    b[0,4]=2;z,*_=x.summarize_role(a,b,c,0);assert z['cross_shard_keys_with_endpoint_or_known_token_conflict']==1 and not z['cross_shard_internal_stability_gate']
    b[0,4]=5;z,*_=x.summarize_role(a,b,c,0);assert z['cross_shard_stable_endpoint_and_recognized_token']==21 and z['cross_shard_internal_stability_gate']
    b[:3,4]=5;z,*_=x.summarize_role(a,b,c,0);assert z['cross_shard_stable_endpoint_and_recognized_token']==19 and not z['cross_shard_internal_stability_gate']
    z,*_=x.summarize_role(a[:19],b[:19],c,0);assert not z['cross_shard_internal_stability_gate']


def test_original_site_pair_duplicate_is_distinct_from_repeat_site():
    data=arr((1,2,100,200,0,2),(1,3,100,200,0,2));assert len(tw.unique_sites(data[:,:4]))==2
    with pytest.raises(ValueError,match='duplicate'):tw.unique_sites(np.vstack((data[:,:4],data[:1,:4])))
    z,*_=x.summarize_role(data,arr(),{100:'SPINY_ATYPICAL'},0);assert z['repeat_keys']==1 and z['eligible_role_site_keys']==1
    zero,*_=x.summarize_role(data,arr(),{},0);assert zero['eligible_role_site_keys']==0 and not zero['cross_shard_internal_stability_gate']


def test_actual_aggregate_exact_pins_and_negative_gate():
    root=Path(__file__).resolve().parents[1]
    p=root/'data/empirical/h01/h01_disjoint_site_class_summary.json';raw=p.read_text(encoding='utf-8').encode()
    assert hashlib.sha256(raw).hexdigest()=='437f7b27d18861e5bc5cd60842f6ffb140f4fce08bbfc51eea6a9028d183411d'
    r=json.loads(raw)
    assert r['protocol_sha256']==x.PROTOCOL_SHA and r['previous_named_soma_layer_aggregate_sha256']==x.PREVIOUS_SHA
    assert not r['both_roles_internal_cross_shard_stability_gate'] and r['selected_segments_overlap_with_previous_named_population']==0
    assert r['distinct_original_site_pair_records']==1996929 and r['duplicate_original_site_pair_records']==0
    assert sum(r['selected_source_soma_morphology_counts'].values())==2312 and sum(r['selected_segments_participating_in_any_raw_role'].values())==2029
    role=r['role_summaries']
    for key,sites,known,repeat,cross in [(x.ROLES[0],987,886,1,0),(x.ROLES[1],30346,29777,3,2)]:
        f=role[key];assert f['eligible_role_site_keys']==sites and f['stable_endpoint_and_recognized_token_keys']==known
        assert sum(f['endpoint_status'].values())==sites and sum(f['source_token_status'].values())==sites
        assert f['source_token_status']['not_fully_labeled']==sites-known and f['source_token_status']['known_label_conflict']==0
        assert f['repeat_keys']==repeat and f['cross_shard_repeated_keys']==cross and f['cross_shard_stable_endpoint_and_recognized_token']==cross
        assert not f['cross_shard_internal_stability_gate'] and f['cross_shard_keys_with_endpoint_or_known_token_conflict']==0
        assert sum(f['occurrence_source_token_counts'].values())==f['occurrences_all_source_rows_for_keys']
        assert sum(map(sum,f['repeat_endpoint_by_token_status']))==repeat and sum(map(sum,f['cross_shard_endpoint_by_token_status']))==cross
    a=r['both_selected_endpoint_raw_pairs'];assert a['distinct_directed_segment_pairs']==27 and a['site_pair_records']==28
    assert sum(map(sum,a['stable_site_pair_token_matrix_pre_rows_post_columns']))==a['site_pair_records_both_endpoints_stable_and_recognized']==23
    assert all(v is False for k,v in r['qualification'].items() if k!='source_tokens_are_nullable_literal_strings')
    def keys(o):
        if isinstance(o,dict):
            for k,v in o.items():yield k;yield from keys(v)
        if isinstance(o,list):
            for v in o:yield from keys(v)
    assert not set(keys(r)).intersection({'site_id','segment_id','soma_id','coordinates','raw_tokens','source_rows','per_site','per_segment','site_keys','vertices'})
