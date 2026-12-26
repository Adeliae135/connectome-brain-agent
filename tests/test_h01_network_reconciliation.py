from collections import Counter
import json
from pathlib import Path
import pytest

from data.microconnectome.h01_network_reconciliation import (
    KEYS, compare_relationships, compare_geometry,
)


def test_partial_relationships_distinguish_missing_from_empty():
    p,q=KEYS; a=(1.,2.,3.,4.,5.,6.);b=(6.,5.,4.,3.,2.,1.)
    chunks={(0,p):{7:(a,1),8:(b,2)},(0,q):{},(1,p):{},(1,q):{7:(a,1)},(2,p):{}}
    status={k:'present' for k in chunks};status[1,p]='index_entry_absent';status[2,q]='unavailable'
    prior={(0,1):1,(0,2):1,(1,0):1}
    known,unknown,result=compare_relationships([100,200,300],prior,chunks,status)
    assert known=={(0,1):1} and len(unknown)==3
    assert result['prior_pairs_recovered']==1 and result['prior_pairs_unavailable']==1
    assert result['prior_pairs_not_recovered_despite_available_index']==1
    rows=[(0,1,a,2),(0,2,b,1),(1,0,b,1)]
    # Same geometry appears twice, so both rows must be marked ambiguous, not rescued.
    geom=compare_geometry(rows,prior,chunks,known,unknown)
    assert geom['all_raw_geometry_results']=={'both_expected_indexes_exact_unique':1,'raw_geometry_ambiguous':2}
    assert geom['unique_exact_code_comparisons']=={'2->1':1}


def test_conflicting_cross_index_geometry_fails_closed():
    p,q=KEYS;a=(1.,)*6;b=(2.,)*6
    chunks={(0,p):{7:(a,1)},(1,q):{7:(b,1)}}
    with pytest.raises(ValueError,match='inconsistent'):
        compare_relationships([1,2],{(0,1):1},chunks,{k:'present' for k in chunks})


def test_duplicate_annotation_endpoint_identity_fails_closed():
    p,q=KEYS;a=(1.,)*6
    chunks={(0,p):{7:(a,1)},(1,q):{7:(a,1)},(2,q):{7:(a,1)}}
    with pytest.raises(ValueError,match='ambiguous'):
        compare_relationships([1,2,3],{(0,1):1},chunks,{k:'present' for k in chunks})


def test_geometry_requires_exact_raw_count():
    with pytest.raises(ValueError,match='raw rows'):
        compare_geometry([], {(0,1):1}, {}, {}, set())


def test_pinned_report():
    import hashlib
    path=Path(__file__).resolve().parents[1]/'data/empirical/h01/h01_network_reconciliation_summary.json'
    # Local draft execution uses the exact offline result before publication.
    if not path.is_file():
        path=Path(__file__).with_name('network-proof.json')
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='c2949aa31de8f135d28248189c1d1c5665925912d41aee7c9f9d437f8c273555'
    report=json.loads(raw);r=report['relationship'];g=report['geometry']
    assert r['relationship_coverage']=={'present':27,'index_entry_absent':2,'unavailable':1}
    assert r['observable_ordered_pairs']==210 and r['unavailable_ordered_pairs']==15
    assert r['observed_positive_directed_pairs']==13 and r['observed_annotation_ids']==35
    assert (r['prior_pairs_recovered'],r['prior_pairs_unavailable'],r['prior_pairs_not_recovered_despite_available_index'])==(10,1,3)
    assert g['all_raw_geometry_results']=={'both_expected_indexes_exact_unique':9,'expected_index_unavailable':1,'geometry_not_in_available_selected_indexes':4}
    assert report['independent_pair_by_id_count']==2 and not report['complete_network'] and not report['physiological_sign_qualified']
    assert len(report['relation_receipts'])==30
    assert Counter(x['status'] for x in report['relation_receipts'])==Counter(r['relationship_coverage'])
    for receipt in report['relation_receipts']:
        assert set(receipt)=={'vertex_slot','relationship','status','source'}
        if receipt['status']=='unavailable':assert receipt['source'] is None
        else:assert set(receipt['source'])=={'generation','sizes','sha256'}
