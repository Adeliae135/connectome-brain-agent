"""Prospective non-task graph/raw-custody boundary tests.

No registered TRAIN slot, evaluator recipe, relation task, HELD corpus or
score. The native calls below are tiny existing non-task fixture operations
in future ordinary CI only, NOT an executed experiment in this draft.
"""
from dataclasses import replace
from hashlib import sha256
import json
import struct

import pytest
import torch

from core.execution.receipt_bound_learning import canonical,fingerprint,native_id,trace_payload_id
from core.execution.receipt_bound_weight_lineage import FrozenEvaluator
from evaluation.native_temporal_relation_fixture import (
    NEURON_IDS,EDGE_ROWS,relation_configuration,verify_relation_configuration,literal_observation,
)
from evaluation.native_temporal_relation_receipts import (
    TensorEvidence,raw_tensor_digest,commit_normal_custody,capture_fixed_normal,
    _FrozenRelationLaneRunner,TaskFrozenOrchestrator,
)
from test_receipt_bound_learning import fixture_config,ManufacturedActor,new_session,simulator_spy
from test_receipt_bound_weight_lineage import closed_fixture,query_fixture,spy_fixed


def test_literal_graph_exact_geometry_and_mutation_guard_without_simulation():
    source=sha256(b'non-task-static-graph-check').hexdigest()
    c=relation_configuration(source); g=c.connectivity
    assert NEURON_IDS==('context-A','context-B','relay-A','relay-B','query-A','query-B',
           'conjunction-00','conjunction-01','conjunction-10','conjunction-11','choice-SAME',
           'choice-DIFFERENT','endogenous-inhibitor','observed-action-SAME',
           'observed-action-DIFFERENT','observed-distractor')
    assert g.n_pre==g.n_post==16 and g.edge_count==30 and c.max_delay==16
    assert tuple(g.pre_indices.tolist())==(0,1,2,3,2,3,12,12,0,0,1,1,4,4,5,5,6,6,7,7,8,8,9,9,13,14,15,15,15,15)
    assert tuple(g.post_indices.tolist())==(2,3,0,1,12,12,2,3,6,7,8,9,6,8,7,9,10,11,10,11,10,11,10,11,10,11,6,7,8,9)
    assert tuple(g.weights_nS.tolist())==(100.,)*8+(30.,)*8+(5.,)*8+(100.,)*2+(5.,)*4
    assert tuple(g.is_inhibitory.tolist())==(False,)*6+(True,)*2+(False,)*22
    assert c.delay_steps==(1,1,7,7,8,8,16,16)+(1,)*22
    assert c.dt_ms==.2 and c.substeps==1 and c.conductance.inhibitory_reversal_mV==-120.
    assert all(x.capacitance_pF==10. and x.exponential_threshold_mV==0. for x in c.neurons.parameters)
    assert c.plasticity_parameters.learning_rate==1. and c.plasticity_parameters.weight_max==200.
    assert verify_relation_configuration(c,source,initial=True).fingerprint()==c.fingerprint()
    # Mutated weights are not accepted as exact initial words.
    g.weights_nS[0]=99.
    with pytest.raises(ValueError,match='initial/inherited relation weights'):
        verify_relation_configuration(c,source,initial=True)
    # A fabricated excitatory change may be structurally compatible,
    # but this does NOT prove or authorize actual learned lineage.
    verify_relation_configuration(c,source,initial=False)
    g.weights_nS[6]=99.  # actual inhibitory fixed edge
    with pytest.raises(ValueError,match='initial/inherited relation weights'):
        verify_relation_configuration(c,source,initial=False)
    g.weights_nS[6]=100.
    g.pre_indices[0]=4
    with pytest.raises(ValueError,match='exact ordered relation edges'):
        verify_relation_configuration(c,source,initial=False)


def test_arbitrary_non_task_raw_placements_independent_literal_bytes():
    # Direct arbitrary cells on conjunction/output/inhibitor, clearly NOT
    # any registered task chronology or evaluator recipe. No solver.
    result=literal_observation(3,((0,7,4500),(1,9,4750),(2,12,5000)))
    expected=[0.]*48
    expected[7]=4500.; expected[25]=4750.; expected[44]=5000.
    raw=struct.pack('<48f',*expected)
    assert result.raw==raw and result.digest()==fingerprint(
        {'dtype':'torch.float32','shape':[3,1,16],'raw_sha256':sha256(raw).hexdigest()})
    assert result.tensor().numpy().tobytes(order='C')==raw
    two=literal_observation(2,((1,8,5000),))
    assert two.raw==struct.pack('<32f',*([0.]*24+[5000.]+[0.]*7))
    with pytest.raises(ValueError,match='observed pulse'):
        literal_observation(2,((0,9,4500),(0,9,4750)))


def stage_non_task(monkeypatch):
    c=fixture_config(); actor=ManufacturedActor(c,None); learner=new_session(c,actor)
    calls=simulator_spy(monkeypatch,learner)
    prior=actor.anchor
    current,e,o,token=actor.apply()
    h=learner.propose(current,e,o,admission_token=token)
    grant=actor.authorize(learner.staged_record(h))
    return c,actor,learner,calls,prior,h,grant


def test_actual_non_task_normal_commit_raw_native_anchor_and_rehash_substitution(monkeypatch):
    c,actor,learner,calls,prior,h,grant=stage_non_task(monkeypatch)
    # Strict preflight stale or foreign scope before actual actor commit.
    with pytest.raises(ValueError,match='stale prior anchor'):
        commit_normal_custody(learner,c,actor,scope=learner.scope,prior_anchor='a'*64,
                              candidate=h,grant=grant,window=4)
    with pytest.raises(ValueError,match='scope/grant'):
        commit_normal_custody(learner,c,actor,scope='b'*64,prior_anchor=prior,
                              candidate=h,grant=grant,window=4)
    assert actor.commit_attempts==0 and len(calls)==1
    capture=commit_normal_custody(learner,c,actor,scope=learner.scope,prior_anchor=prior,
                                  candidate=h,grant=grant,window=4)
    ev=capture.evidence; anchor,r=actor.read(learner.scope)
    assert anchor==h==ev.anchor and ev.prior_anchor==prior
    assert ev.native_digest==native_id(r['native'],c,4)==r['ledger'][0]['native_after']
    ev.verify(c,learner.scope,r['ledger'],4,actor.genesis)
    capture.owned_trace['voltage_mV'][0,0,0]+=1.
    assert trace_payload_id(capture.owned_trace,4,3)!=ev.trace.digest
    ev.trace.verify()  # raw immutable copy remains exact
    assert len(calls)==actor.commit_attempts==1
    with pytest.raises(ValueError,match='historical normal commit anchor'):
        replace(ev,anchor='e'*64).verify(c,learner.scope,r['ledger'],4,actor.genesis)
    with pytest.raises(ValueError,match='historical normal commit anchor'):
        replace(ev,prior_anchor='e'*64).verify(c,learner.scope,r['ledger'],4,actor.genesis)
    # Attacker rehashes changed finite plasticity field AND complete native
    # preimage. It is still not the actual external native_after anchor.
    p=ev.native.plasticity; field=p.fields[2]
    word=struct.unpack('<f',field.raw[:4])[0]+.25
    altered=struct.pack('<f',word)+field.raw[4:]
    changed=replace(field,raw=altered,digest=raw_tensor_digest(altered,field.shape,field.dtype))
    fake_p=replace(p,fields=p.fields[:2]+(changed,)+p.fields[3:])
    preimage=json.loads(ev.native.preimage); preimage['sections'][field.name]=changed.digest
    forged=replace(ev.native,plasticity=fake_p,preimage=canonical(preimage))
    with pytest.raises(ValueError,match='canonical native_after'):
        forged.verify(c,4,ev.native_digest)
    fake_ev=replace(ev,native=forged,native_digest=fingerprint(preimage))
    with pytest.raises(ValueError,match='historical normal commit anchor'):
        fake_ev.verify(c,learner.scope,r['ledger'],4,actor.genesis)


def test_raw_evidence_rejects_noncanonical_bool_and_nonfinite_even_when_rehashed():
    bool_raw=b'\x02'
    bad_bool=TensorEvidence('spike_history',(1,),'torch.bool',bool_raw,
        fingerprint({'dtype':'torch.bool','shape':[1],'raw_sha256':sha256(bool_raw).hexdigest()}))
    with pytest.raises(ValueError,match='noncanonical raw bool'):
        bad_bool.verify('spike_history',(1,),'torch.bool')
    fp_raw=struct.pack('<f',float('inf'))
    bad_fp=TensorEvidence('eligibility',(1,),'torch.float32',fp_raw,
        fingerprint({'dtype':'torch.float32','shape':[1],'raw_sha256':sha256(fp_raw).hexdigest()}))
    with pytest.raises(ValueError,match='nonfinite raw FP32'):
        bad_fp.verify('eligibility',(1,),'torch.float32')


def test_lost_train_ack_no_normal_custody_and_no_resimulation(monkeypatch):
    c,actor,learner,calls,prior,h,grant=stage_non_task(monkeypatch)
    actor.fail_after_commit=True
    with pytest.raises(RuntimeError,match='lost acknowledgment'):
        commit_normal_custody(learner,c,actor,scope=learner.scope,prior_anchor=prior,
                              candidate=h,grant=grant,window=4)
    assert actor.anchor==h and actor.commit_attempts==1 and len(calls)==1
    assert learner.reconcile()=='COMMITTED'  # canonical only; no normal trace
    assert learner.snapshot()[0]==h
    with pytest.raises(ValueError,match='stale prior anchor'):
        commit_normal_custody(learner,c,actor,scope=learner.scope,prior_anchor=prior,
                              candidate=h,grant=grant,window=4)
    assert actor.commit_attempts==1 and len(calls)==1


def test_two_generic_non_task_fixed_normal_receipts_immutable_custody(monkeypatch):
    c,sp,actor,learner,auth,training,seal=closed_fixture(monkeypatch,'INITIAL_FIXED')
    spec,queries,currents=query_fixture(c,seal,'custody-unit',('case-0','case-1'))
    tokens,descriptor=auth.allow_evaluation(spec,queries)
    evaluator=FrozenEvaluator(seal,c,spec,authority=auth); calls=spy_fixed(monkeypatch)
    first=capture_fixed_normal(evaluator,queries[0],currents['case-0'],evaluation_token=tokens['case-0'],
                               descriptor=descriptor,neurons=3)
    ev=first.evidence; ev.verify(descriptor,3)
    first.result.trace['voltage_mV'][0,0,0]+=1.
    assert trace_payload_id(first.result.trace,4,3)!=ev.trace.digest
    ev.verify(descriptor,3)
    second=capture_fixed_normal(evaluator,queries[1],currents['case-1'],evaluation_token=tokens['case-1'],
                                descriptor=descriptor,neurons=3)
    second.evidence.verify(descriptor,3)
    assert ev.trace.digest==second.evidence.trace.digest
    assert ev.receipt.fixed_state_digest==second.evidence.receipt.fixed_state_digest
    assert len(calls)==auth.admit_calls==auth.complete_calls==2 and not training
    with pytest.raises(ValueError,match='receipt rehash mismatch'):
        replace(ev,receipt=replace(ev.receipt,digest='e'*64)).verify(descriptor,3)


def test_task_lane_cannot_take_generic_registry_or_unapproved_owner():
    # No task corpus or scorer constructed. Generic fixed custody above is
    # not a task-evaluation or score authority.
    with pytest.raises(ValueError,match='task-only lane owner'):
        _FrozenRelationLaneRunner(object(),None,(),object())
    with pytest.raises(ValueError,match='actual frozen task authority'):
        TaskFrozenOrchestrator((),(),(),(),object(),run_id='non-task-refusal',
                                source_bundle_sha='a'*64,authority=None,admission_token=None)
