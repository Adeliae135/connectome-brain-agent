"""Small offline, synthetic controls; no real source, network or GPU is required."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from data.microconnectome import h01_disjoint_soma_layers as x
from data.microconnectome import h01_network_reconciliation as rec
from data.microconnectome import h01_soma_link_proof as soma
from data.microconnectome import h01_two_shard as tw


@pytest.mark.parametrize('raw, expected', [('L2',2),('layer_III',3),('LAYER VI',6),('   iv ',4),('1',1),('L-5',5),
    ('',None),('L2/3',None),('L2-L3',None),('L0',None),('Layer 10',None),('white matter',None),('unknown',None),
    ('V?',None),('VII',None),('２',None),(2,None), (None,None)])
def test_only_unambiguous_single_literal_layer(raw, expected):
    assert x.source_layer(raw) == expected


def test_pinned_source_identity_rule_rejects_ambiguous(tmp_path):
    p = tmp_path / 'table.csv'
    with p.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=soma.FIELDS); w.writeheader()
        for sid, strict, manual, layer in [(1, 11, 11, 'L3'), (2, 22, 22, 'L2'), (3, 22, 22, 'L6'), (4, 33, 44, 'L1')]:
            r = dict.fromkeys(soma.FIELDS,''); r.update(soma_id=sid,c3_rep_strict=strict,c3_rep_manual=manual,
                celltype='PYRAMIDAL', layer=layer); w.writerow(r)
    matched, _ = soma.load_somas(p, require_pin=False)
    assert matched == {11: (1, 'PYRAMIDAL', 'L3')}


def test_named_edges_never_creates_reverse_or_infers_missing():
    a = np.array([[1,2,30,20],[3,4,30,20],[5,6,20,0],[7,8,10,20],[9,10,77,20]], dtype=np.int64)
    assert x.named_edges(a, {10,20,30}) == Counter({(30,20):2,(10,20):1})
    assert not x.named_edges(a,set())


def test_original_site_duplicates_rejected_not_anatomy_multiplied():
    a = np.array([[1,2,30,20],[1,2,30,20]], dtype=np.int64)
    with pytest.raises(ValueError, match='duplicate'):
        tw.unique_sites(a)
    b = np.array([[1,2,99,20]], dtype=np.int64)
    with pytest.raises(ValueError, match='duplicate'):
        rec.select_component(a[:1], b, {})
    # Different site identities on the same directed segment pair are admissible.
    assert len(tw.unique_sites(np.array([[1,2,30,20],[3,4,30,20]],dtype=np.int64))) == 2


def test_folds_deterministic_vertex_disjoint_and_offfold_conserved():
    v = {k:[i for i in range(1,101) if x.fold(i)==k] for k in 'AB'}
    a,b=v['A'][:3],v['B'][:3]
    assert all(x.fold(i) == 'AB'[hashlib.sha256(f'h01-soma-layer-fold-v1:{i}'.encode()).digest()[0]%2] for i in range(1,101))
    edges=Counter({(a[0],a[1]):1,(b[1],b[0]):2,(b[1],a[1]):3,(a[1],a[2]):4,(a[2],b[0]):5})
    s=x.partition(edges,{a[2]})
    assert x.counts(s['old_component'])['site_pair_records']==9
    assert list(s['A']) == [(a[0],a[1])]; assert list(s['B']) == [(b[1],b[0])]
    assert x.counts(s['cross_fold'])['site_pair_records']==3
    assert sum(v.total() for v in s.values()) == 15
    with pytest.raises(ValueError,match='vertex'):
        x.fold(True)
    with pytest.raises(ValueError,match='multiplicity'):
        x.partition(Counter({(1,2):0}),set())


def test_independent_prior_component_reconstruction_rejects_ties_or_wrong_map():
    edges=Counter({(2,1):2,(1,3):1,(6,7):1})
    assert x.reconcile_prior(edges,[1,2,3],{(1,0):2,(0,2):1}) == {1,2,3}
    with pytest.raises(ValueError, match='multiplicity'):
        x.reconcile_prior(edges,[1,2,3],{(1,0):1,(0,2):1})
    with pytest.raises(ValueError, match='mismatch'):
        x.reconcile_prior(edges,[1,2,4],{(1,0):2,(0,2):1})
    with pytest.raises(ValueError,match='unique largest'):
        x.unique_largest(Counter({(1,2):1,(3,4):1}))


def test_directed_layer_matrices_multiplicity_and_missingness():
    m={1:(101,'PYRAMIDAL','L2'),2:(102,'INTERNEURON','L5'),3:(103,'PYRAMIDAL','L2/3'),4:(104,'INTERNEURON','')}
    c=Counter({(1,2):3,(2,1):1,(3,2):2,(4,3):1,(2,4):4,(2,2):1})
    r=x.summarize_fold(c,m,'A'); M=r['directions_matrix_pre_rows_post_columns_L1_to_L6']; W=r['records_matrix_pre_rows_post_columns_L1_to_L6']
    assert (M[1][4],M[4][1],W[1][4],W[4][1],W[4][4])==(1,1,3,1,1)
    assert r['layer_coverage']=={'both_known':{'directions':3,'records':5},'pre_only_known':{'directions':1,'records':4},
        'post_only_known':{'directions':1,'records':2},'neither_known':{'directions':1,'records':1}}
    assert r['segments_without_single_source_soma_layer']==2 and r['secondary_null']['self_directions_excluded']==1
    trans=x.summarize_fold(Counter({(v,u):n for (u,v),n in c.items()}),m,'B')
    assert [list(t) for t in zip(*W)] == trans['records_matrix_pre_rows_post_columns_L1_to_L6']
    assert not r['secondary_null']['positive']; assert x.summarize_fold(Counter(),{},'A')['secondary_null']['status']=='insufficient'
    with pytest.raises(ValueError,match='morphology'):
        x.summarize_fold(Counter({(1,2):1}),{1:(1,'OTHER','L2'),2:m[2]},'A')


def test_permutation_preserves_morphology_margins_and_unknown_slots():
    ls={v:(None if v%7==0 else v%5+1) for v in range(1,61)}
    types={v:'INTERNEURON' if v%3==0 else 'PYRAMIDAL' for v in ls}
    changed=False
    for idx in [0,1,50,998]:
        out=x.permuted_layers(ls,types,'A',idx)
        assert {k for k,v in out.items() if v is None} == {k for k,v in ls.items() if v is None}
        assert out == x.permuted_layers(dict(reversed(list(ls.items()))),types,'A',idx)
        assert Counter((types[k],v) for k,v in out.items()) == Counter((types[k],v) for k,v in ls.items())
        changed |= out!=ls
    assert changed


def test_contrast_scored_and_constant_control():
    # 30 vertices, edges connecting only within each of two artificial layers.
    ls={i:(1 if i<16 else 2) for i in range(1,31)}; ts={i:'PYRAMIDAL' for i in ls}
    c=Counter({(i,1+i%15 if i<16 else 16+(i-15)%15):1 for i in ls})
    r=x.contrast(c,ls,ts,'B'); assert r['status']=='scored' and r['eligible_nonself_fully_labeled_directions']==30
    assert r['same_soma_layer_directions']==30 and r['upper_tail_p']==(1+r['null_ge_observed'])/1000
    assert r['positive'] and x.contrast(Counter(dict(reversed(list(c.items())))),ls,ts,'B')==r
    ts={i:('PYRAMIDAL' if v==1 else 'INTERNEURON') for i,v in ls.items()}
    r=x.contrast(c,ls,ts,'B'); assert r['status']=='insufficient' and r['reason']=='constant_null' and not r['positive']


def test_tampering_protocol_and_source_blocks_before_replay(tmp_path):
    doc=tmp_path/'protocol'; doc.write_text('mutated')
    with pytest.raises(ValueError,match='protocol'):
        x.verify_sources(tmp_path,doc)
    orig=Path(__file__).resolve().parents[1]/'docs/H01_DISJOINT_SOMA_LAYER_PROTOCOL.md'
    (tmp_path/'h01_unsigned_proof.py').write_text('# changed')
    with pytest.raises(ValueError,match='source hash'):
        x.verify_sources(tmp_path,orig)


def test_amendment_requires_both_maxima_historical_identity_and_zero_overlap(tmp_path):
    c=Counter({(1,3):2,(3,4):1, (2,5):1,(5,6):1, (20,21):1}); vs=[1,3,4]; pairs={(0,1):2,(1,2):1}
    file=tmp_path/'receipt'; file.write_text(json.dumps({'vertices':vs,'prior_edges':[[0,1,2],[1,2,1]]}))
    old, other=x.corrected_prior(c,vs,pairs,file,max_size=3)
    assert old=={1,3,4} and other=={2,5,6}
    with pytest.raises(ValueError,match='unique largest'):
        x.unique_largest(c)
    arms=x.partition(c,old,other); assert arms['old_component'].total()==3 and arms['other_tied_maximum'].total()==2
    assert all(v not in old|other for key in ('A','B','cross_fold') for edge in arms[key] for v in edge)
    with pytest.raises(ValueError,match='equally maximal'):
        x.corrected_prior(Counter({(1,3):2,(3,4):1,(2,5):1}),vs,pairs,file,max_size=3)
    file.write_text(json.dumps({'vertices':[2,5,6],'prior_edges':[[0,1,1],[1,2,1]]}))
    with pytest.raises(ValueError,match='tie break'):
        x.corrected_prior(c,[2,5,6],{(0,1):1,(1,2):1},file,max_size=3)
    with pytest.raises(ValueError,match='vertex mismatch'):
        x.corrected_prior(c,vs,pairs,file,max_size=3)
    file.write_text(json.dumps({'vertices':vs,'prior_edges':[[0,1,2],[0,1,2]]}))
    with pytest.raises(ValueError,match='identity/multiplicity'):
        x.corrected_prior(c,vs,pairs,file,max_size=3)
    file.write_text('{"vertices":null,"vertices":null}')
    with pytest.raises(ValueError,match='duplicate'):
        x.corrected_prior(c,vs,pairs,file,max_size=3)
    with pytest.raises(ValueError,match='missing'):
        x.corrected_prior(c,vs,pairs,tmp_path/'missing',max_size=3)


def test_pinned_real_aggregate_and_no_private_identifiers():
    root=Path(__file__).resolve().parents[1]
    path=root/'data/empirical/h01/h01_disjoint_soma_layer_summary.json'
    raw=path.read_text(encoding='utf-8').encode()
    assert hashlib.sha256(raw).hexdigest() == '6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae'
    r=json.loads(raw)
    assert r['protocol_sha256']==x.PROTOCOL_SHA and r['prescore_amendment_sha256']==x.AMENDMENT_SHA
    assert r['v1_gate']['status']=='stopped_before_layer_scoring' and r['v1_gate']['tied_maxima']==2
    assert r['previous_vertex_overlap_in_folds']==r['between_fold_vertex_overlap']==r['all_excluded_vertex_overlap_in_folds']==0
    assert r['historical_raw_selection_receipt_matched'] and r['duplicate_raw_site_pairs']==0
    assert r['old_component_excluded']['participating_segments']==r['other_tied_maximum_excluded']['participating_segments']==15
    groups=[*r['folds'].values(),r['old_component_excluded'],r['other_tied_maximum_excluded'],r['cross_fold_excluded']]
    for k in ('directed_segment_pairs','site_pair_records'):
        assert sum(g[k] for g in groups)==r['named_raw_union'][k]
    for f in r['folds'].values():
        for key,unit in [('directions_matrix_pre_rows_post_columns_L1_to_L6','directions'),('records_matrix_pre_rows_post_columns_L1_to_L6','records')]:
            matrix=f[key]; assert len(matrix)==6 and all(len(row)==6 and all(type(v) is int and v>=0 for v in row) for row in matrix)
            assert sum(map(sum,matrix))==f['layer_coverage']['both_known'][unit]
        assert sum(f['segments_by_source_soma_layer_L1_to_L6'])+f['segments_without_single_source_soma_layer']==f['participating_segments']
    assert r['previous_component_discrepant_raw_pairs_not_reconciled']==3 and r['previous_component_unavailable_ordered_pairs_not_reconciled']==15
    assert all(v is False for k,v in r['qualification'].items() if k not in ('scope','raw_site_pairs_independently_matched_in_relationship_indexes_for_this_study'))
    def keys(o):
        if isinstance(o,dict):
            for k,v in o.items():
                yield k; yield from keys(v)
        elif isinstance(o,list):
            for v in o: yield from keys(v)
    assert not set(keys(r)).intersection({'vertex','vertices','segment_id','soma_id','sites','site_id','target','coordinate','source_rows','slot_id','layer_labels_for_ids'})
