from collections import Counter
import csv
from fractions import Fraction as F
import json
from pathlib import Path

import pytest

from data.microconnectome import h01_soma_spatial_control as x
from data.microconnectome import h01_soma_link_proof as so


def p(*xyz): return tuple(F(v) for v in xyz)


@pytest.mark.parametrize('s,want',[('12',F(12)),(' 0.125 ',F(1,8)),('-1.5e2',F(-150)),('NaN',None),('Inf',None),('1e99999',None),('1e-999',None),('1,2',None),('',None),('１',None),('1_1',None)])
def test_exact_coordinate(s,want): assert x.coordinate(s)==want


def test_coordinate_same_row_strict_join(tmp_path):
    path=tmp_path/'fixture.csv'
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=so.FIELDS);writer.writeheader()
        for sid, rep, man, xyz in [(1,11,11,('1','2','3')),(2,22,22,('NaN','2','3')),(3,33,44,('1','2','3'))]:
            row=dict.fromkeys(so.FIELDS,'');row.update(soma_id=sid,c3_rep_strict=rep,c3_rep_manual=man,celltype='PYRAMIDAL',layer='L2',x=xyz[0],y=xyz[1],z=xyz[2]);writer.writerow(row)
    m,_=so.load_somas(path,require_pin=False)
    assert x.load_coordinates(path,m,require_pin=False)=={11:p(1,2,3),22:None}
    with pytest.raises(ValueError,match='identity'):
        x.load_coordinates(path,{11:(99,'PYRAMIDAL','L2')},require_pin=False)


def test_axis_ratio_guarantees_positive_diagonal_norm_bound_and_zero_rule():
    a,b,c=p(0,0,0),p(3,4,0),p(4,3,0)
    assert x.within_ratio(x.separation(a,b),x.separation(a,c))
    assert x.separation(b,b) is None
    assert not x.within_ratio(x.separation(a,b),x.separation(a,p(3,4,1)))
    assert not x.within_ratio(x.separation(a,b),x.separation(a,p(5,4,0)))
    for weights in ((1,1,1),(10,0.5,120),(0.01,90,40)):
        scale=lambda v:tuple(q*F(w) for q,w in zip(v,weights))
        d,c2=x.separation(scale(a),scale(b)),x.separation(scale(a),scale(c))
        assert x.within_ratio(d,c2)
        assert 9*sum(q*q for q in d)<=16*sum(q*q for q in c2) and 9*sum(q*q for q in c2)<=16*sum(q*q for q in d)


def fixture():
    # Two observed directions from one pre slot compete for one candidate.
    e={(1,2):1,(1,3):1,(4,5):1,(6,7):1,(8,9):1}
    coords={1:p(0,0,0),2:p(100,100,100),3:p(101,101,101),4:p(100,100,100),5:p(200,200,200),
            6:p(102,102,102),7:p(1000,1000,1000),8:p(100,100,100),9:p(2000,2000,2000)}
    types={i:'INTERNEURON' for i in coords}; types[8]='PYRAMIDAL'
    labels={i:1 if i%2==0 else 2 for i in coords}
    # 4 is geometric but already observed in the full raw union; 8 is wrong morphology; 6 is the one eligible candidate for the first two cases.
    raw=dict(e);raw[1,4]=1
    return e,raw,types,labels,coords


def test_assignment_independent_of_label_values_and_order_and_observed_exclusion():
    e,raw,ts,ls,xy=fixture();a,b=x.match(e,raw,ts,ls,xy,'A'); inv,inv_b=x.match(dict(reversed(list(e.items()))),raw,ts,{v:7-l for v,l in ls.items()},dict(reversed(list(xy.items()))),'A')
    assert (a,b)==(inv,inv_b)
    selected=[q for q in a if q[0]==1]
    assert len(selected)==1 and selected[0][2]==6
    assert b['candidate_consumed_by_prior_assignment']>=1
    with pytest.raises(ValueError,match='invariant'):
        x.verify_matches([(1,2,4)],list(e),raw,ts,ls,xy)
    with pytest.raises(ValueError,match='invariant'):
        x.verify_matches([(1,2,8)],list(e),raw,ts,ls,xy)
    with pytest.raises(ValueError,match='invariant'):
        x.verify_matches([(1,2,6),(1,3,6)],list(e),raw,ts,ls,xy)


def test_missing_case_fail_closed_before_matching():
    e,raw,ts,ls,xy=fixture();xy[2]=None
    pairs,r=x.match(e,raw,ts,ls,xy,'B'); assert not pairs and r['not_attempted_due_to_coordinate_coverage']==4 and r['invalid_coordinate_case_directions']==1
    result=x.evaluate(pairs,r,ls,xy);assert result['case_minus_control_same_layer_fraction'] is None and not result['coordinate_coverage_passed'] and not result['descriptive_residual_excess_supported']


def synthetic_evaluation(n=100,scale=F(1),case_l=1,control_l=2,eligible=None):
    coordinates={}; layers={}; a=[]
    for i in range(n):
        u,v,w=i*3+1,i*3+2,i*3+3;a.append((u,v,w));coordinates.update({u:p(0,0,0),v:p(100,100,0),w:p(scale*100,scale*100,0)});layers.update({u:1,v:case_l,w:control_l})
    count=n if eligible is None else eligible
    cov={'eligible_prior_labeled_nonself_directions':count,'coordinate_complete_noncoincident':count,'matched':n}
    return x.evaluate(a,cov,layers,coordinates)


def test_effect_balance_and_coverage_all_must_pass():
    r=synthetic_evaluation();assert r['descriptive_residual_excess_supported'] and r['case_minus_control_same_layer_fraction']==1
    assert not synthetic_evaluation(n=99)['descriptive_residual_excess_supported']
    assert not synthetic_evaluation(eligible=201)['match_coverage_passed']
    r=synthetic_evaluation(scale=F(5,4));assert not r['balance']['passed'] and not r['descriptive_residual_excess_supported']
    r=synthetic_evaluation(case_l=2,control_l=1);assert r['status']=='qualified_for_conditional_diagnostic' and not r['descriptive_residual_excess_supported'] and r['case_minus_control_same_layer_fraction']==-1
    assert sum(r['matched_outcomes'].values())==100
    with pytest.raises(ValueError,match='pinned'):
        x.pinned_json(Path(__file__), '0'*64)


def test_actual_aggregate_preserves_failed_qualification_and_private_boundary():
    path=Path(__file__).resolve().parents[1]/'data/empirical/h01/h01_previous_soma_spatial_summary.json'
    r=x.pinned_json(path,'bdaeafa70dec4f911862c78d160c46c71f053d17a873f551787bf8250bbe7d87')
    assert r['previous_report_replay_sha256']==x.PREVIOUS_SHA and r['protocol_sha256']==x.PROTOCOL_SHA
    assert r['viewer_dimensions_not_assigned_to_csv'] and not r['both_folds_support_conditional_residual_excess']
    for k,n,eligible,delta in [('A',48,268,-9/48),('B',53,256,-12/53)]:
        a=r['folds'][k]
        assert a['matched']==n and a['coordinate_complete_noncoincident']==a['eligible_prior_labeled_nonself_directions']==eligible
        assert a['balance']['passed'] and a['match_order_and_layer_renaming_invariance'] and a['coordinate_coverage_passed']
        assert not a['match_coverage_passed'] and not a['descriptive_residual_excess_supported']
        assert a['status']=='insufficient_for_matched_contrast' and a['case_minus_control_same_layer_fraction']==delta
        assert n+a['no_geometric_candidate']+a['candidate_consumed_by_prior_assignment']==eligible
        assert sum(a['matched_outcomes'].values())==n
    assert all(v is False for v in r['qualification'].values())
    def keys(v):
        if isinstance(v,dict):
            for k,w in v.items():
                yield k;yield from keys(w)
        if isinstance(v,list):
            for w in v:yield from keys(w)
    assert not set(keys(r)).intersection({'coordinates','soma_id','vertex_ids','segment_ids','assignments','control_pairs','case_pairs','p_value'})
