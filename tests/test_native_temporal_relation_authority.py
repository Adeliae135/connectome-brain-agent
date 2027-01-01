"""Prospective metadata-only authority boundary tests.

No actual relation slot schedule, held recipe/tensor, native simulation,
relation score, training task or historical task reuse. Tiny artificial
input commitments and explicitly fabricated trace/receipt envelopes test
the registry/readout plumbing only; #661 verifies real fixed execution
separately. Never claim these envelopes are measured neural results.
"""
from dataclasses import replace
from hashlib import sha256
import json

import pytest
import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from core.execution.receipt_bound_learning import (
    fingerprint,initial_native,native_id,checked_record,trace_payload_id,TRACE_FIELDS,
)
from core.execution.receipt_bound_weight_lineage import (
    TrainEpisode,terminal_candidate,FrozenEvalSpec,EvalReceipt,FrozenCaseResult,evaluation_request,
)
from evaluation.native_temporal_relation_plan import (
    TRAIN_SEEDS,InputCommitment,manifest_digest,validate_train_slots,validate_eval_recipes,
    validate_memoryless_commitments,memoryless_signature,
)
from evaluation.native_temporal_relation_authority import (
    TrainLanePlan,PlannedTrainAuthority,action_command_digest,observation_digest,
    FrozenLanePlan,IndependentEvalRegistry,IndependentPrivateScorer,
    validate_signed_derivations,independent_lane_approvals,PrivateScoreConfigurationLock,
    frozen_configuration_digest,
)


def test_no_incomplete_actual_train_or_eval_plan_admitted():
    with pytest.raises(ValueError,match='complete preauthorized TRAIN'):
        validate_train_slots((),TRAIN_SEEDS[0])
    with pytest.raises(ValueError,match='complete disjoint evaluation'):
        validate_eval_recipes((),frozenset())
    lane=TrainLanePlan('a'*64,'signed',TRAIN_SEEDS[0],'boundary-authority','boundary-source','boundary-map',
                       'b'*64,'c'*64,'d'*64,())
    with pytest.raises(ValueError,match='complete preauthorized TRAIN'):
        PlannedTrainAuthority(lane,None,actor_factory=lambda *args:pytest.fail('no actor creation'))


def test_action_ack_input_digest_has_no_label_or_score_field():
    task='boundary-not-task'
    same=action_command_digest(task,'SAME'); different=action_command_digest(task,'DIFFERENT')
    assert same!=different
    with pytest.raises(ValueError):
        action_command_digest(task,'LABEL')
    e=dict(scope='a'*64,seq=1,action='boundary-action',ack='boundary-ack',
           observed_ns=2,applied=same,current='b'*64)
    obs=observation_digest(task,e)
    # Proof that this input-observation digest contains only its specified
    # metadata. Real native experience also has exact field-set checks.
    extra=dict(e,label='unrelated',score=99)
    assert observation_digest(task,extra)==obs
    assert observation_digest(task,dict(e,applied=different))!=obs


def dummy_rows():
    # Metadata-only manufactured boundary identifiers, not task cases.
    return (
        InputCommitment('boundary-case-0','1'*64,'2'*64,4,0),
        InputCommitment('boundary-case-1','3'*64,'4'*64,4,0),
    )


def test_manifest_duplicate_and_memoryless_provenance():
    rows=dummy_rows()
    with pytest.raises(ValueError,match='duplicate'):
        manifest_digest((rows[0],replace(rows[1],input_signature=rows[0].input_signature)))
    # Query-only inputs may coincide intentionally across different
    # original contexts. Keep original case identities/provenance.
    shared='5'*64
    memoryless=tuple(InputCommitment(r.case_id,memoryless_signature(r,shared),shared,4,0) for r in rows)
    assert validate_memoryless_commitments(rows,memoryless)==manifest_digest(memoryless)
    with pytest.raises(ValueError,match='memoryless input-only'):
        validate_memoryless_commitments(rows,(memoryless[0],replace(memoryless[1],steps=3)))


def boundary_plan(readout_sha='b'*64):
    # Tiny dummy graph has correct n16 for testing the readout shape but
    # is NOT the 30-edge relation graph, no numerical execution. Its
    # natural genesis supplies a metadata-only closed INITIAL_FIXED seal.
    # Test independent owner explicitly approves that seal for the
    # unrelated fake receipt fixture; not a real closed TRAIN authority.
    neurons=HeterogeneousAdExConfiguration(tuple('boundary-'+str(i) for i in range(16)),
                                          tuple(AdExParameters() for _ in range(16)))
    graph=SparseConnectivity(torch.tensor([0],dtype=torch.int64),torch.tensor([1],dtype=torch.int64),
                             torch.tensor([.5],dtype=torch.float32),torch.tensor([False]),16,16)
    c=HeterogeneousCircuitConfiguration(neurons,graph,(1,),.2,substeps=1,
        provenance_fingerprint=sha256(b'authority-boundary-only').hexdigest(),
        plasticity_parameters=ThreeFactorSTDPParameters())
    episode=TrainEpisode('a'*64,'boundary-fixed','boundary-seed','A',0,None,
        'boundary-genesis','boundary-authority','boundary-session','boundary-source','boundary-mapping',
        4,0,'INITIAL_FIXED')
    scope=episode.scope(c); native=initial_native(c)
    record={'scope':scope,'ledger':[],'native':native}
    anchor,_,_=checked_record(record,scope,c,4,native_id(native,c,0))
    export=terminal_candidate(c,episode,anchor,record)
    rows=dummy_rows(); spec=FrozenEvalSpec(episode.plan_sha,'boundary-lane','boundary-fixed',
        episode.seed,'A',export.digest,manifest_digest(rows),readout_sha,2,4,8)
    plan=FrozenLanePlan(export,spec,rows)
    return export,c,rows,plan


def boundary_registry():
    export,c,rows,plan=boundary_plan()
    # Synthetic independent commitment only; there is no target inventory.
    registry=IndependentEvalRegistry(((export,c),),(plan,),('boundary-lane',),
                                     private_target_commitment='c'*64)
    return registry,export,rows


def fake_normal_completion(registry,request,flip=False):
    """A deliberate fabricated numerical envelope to test plumbing only.

    No native simulation and no actual task input/answer; don't infer
    neural verification from a matching metadata receipt in this test.
    """
    shape=(4,1,16)
    trace={name:torch.zeros(shape,dtype=torch.bool if name=='spikes' else torch.float32)
           for name in TRACE_FIELDS}
    trace['spikes'][1,0,6]=True
    trace['excitatory_current_pA'][2:4,0,11 if flip else 10]=2.
    td=trace_payload_id(trace,4,16)
    payload=dict(request_digest=request.digest,descriptor_digest=request.descriptor_digest,
                 trace_digest=td,fixed_state_digest='d'*64,steps=4)
    receipt=EvalReceipt(**payload,digest=fingerprint({'schema':'frozen-eval-receipt-v1',**payload}))
    assert registry.complete_eval(request,receipt)
    return FrozenCaseResult(receipt,trace)


def test_separate_input_only_registry_single_use_and_full_prediction_seal():
    registry,export,rows=boundary_registry()
    descriptor=registry.descriptor('boundary-lane')
    with pytest.raises(ValueError,match='all planned'):
        registry.seal_predictions()
    for i,row in enumerate(rows):
        token,q=registry.issue_case_token('boundary-lane',row.case_id)
        request=evaluation_request(descriptor,q)
        assert registry.admit_eval(token,export,descriptor,request)
        result=fake_normal_completion(registry,request,flip=bool(i))
        pred=registry.capture_prediction('boundary-lane',row.case_id,result)
        assert pred.choice==('DIFFERENT' if i else 'SAME')  # fixed fake readout only, no label/score
        assert not registry.admit_eval(token,export,descriptor,request)
    packet=registry.seal_predictions()
    parsed=json.loads(packet.payload)
    assert parsed['private_target_commitment']=='c'*64
    assert len(parsed['lanes'])==1 and len(parsed['lanes'][0]['predictions'])==2
    assert all(set(p)=={'case_id','receipt_digest','trace_digest','choice','conjunction_spikes','current_margin_pA'}
               for p in parsed['lanes'][0]['predictions'])
    assert registry.confirmed_predictions()==packet
    with pytest.raises(ValueError,match='already sealed'):
        registry.seal_predictions()
    # No score/held target has been materialized. A real private scorer
    # refuses an incomplete actual recipe inventory.
    with pytest.raises(ValueError,match='complete independent TRAIN seed'):
        IndependentPrivateScorer((),rows,(),(),(),approved_exports=())


def test_known_eval_token_wrong_request_holds_without_retry():
    registry,export,rows=boundary_registry()
    desc=registry.descriptor('boundary-lane')
    token,q=registry.issue_case_token('boundary-lane',rows[0].case_id)
    _,other=registry.issue_case_token('boundary-lane',rows[1].case_id)
    assert not registry.admit_eval(token,export,desc,evaluation_request(desc,other))
    assert not registry.admit_eval(token,export,desc,evaluation_request(desc,q))
    with pytest.raises(ValueError,match='held'):
        registry.seal_predictions()


def test_completed_envelope_mutated_trace_holds_before_prediction():
    registry,export,rows=boundary_registry()
    desc=registry.descriptor('boundary-lane')
    token,q=registry.issue_case_token('boundary-lane',rows[0].case_id)
    request=evaluation_request(desc,q); assert registry.admit_eval(token,export,desc,request)
    result=fake_normal_completion(registry,request)
    result.trace['voltage_mV'][0,0,0]+=1.
    with pytest.raises(ValueError,match='normal fixed trace'):
        registry.capture_prediction('boundary-lane',rows[0].case_id,result)
    with pytest.raises(ValueError,match='held'):
        registry.seal_predictions()


def test_derived_lane_must_match_exact_full_signed_export_not_stage_alone():
    # Fabricated metadata only, not an actual learned export or task lane.
    # The production complete-65-lane validator calls this exact helper
    # after checking complete inventory, roles, profiles and manifests.
    base,_,rows,plan=boundary_plan()
    episode=replace(base.episode,arm='signed',seed=TRAIN_SEEDS[0],ordinal=7,
                    kind='TRAIN_EPISODE',prior_export='a'*64,expected_windows=4)
    signed=replace(base,episode=episode,digest='e'*64)
    spec=replace(plan.specification,seed=episode.seed,arm='signed',
                 eval_id='boundary-signed-full',export_digest=signed.digest)
    full=FrozenLanePlan(signed,spec,rows)
    for arm in ('recurrence-cut','inhibitory-cut','memoryless'):
        derived_spec=replace(spec,arm=arm,eval_id='boundary-derived-'+arm)
        good=FrozenLanePlan(signed,derived_spec,rows)
        validate_signed_derivations((good,full))
        alternate=replace(signed,digest='f'*64)
        wrong=FrozenLanePlan(alternate,replace(derived_spec,export_digest=alternate.digest),rows)
        with pytest.raises(ValueError,match='exact signed full immutable export'):
            validate_signed_derivations((full,wrong))
        # Merely retaining the original digest with different immutable
        # bytes also cannot be accepted by the scientific matched gate.
        forged=replace(signed,weights=signed.weights+b'not-signed')
        with pytest.raises(ValueError,match='exact signed full immutable export'):
            validate_signed_derivations((full,FrozenLanePlan(forged,derived_spec,rows)))


def finish_boundary_registry(registry,export,rows):
    desc=registry.descriptor('boundary-lane')
    for row in rows:
        token,q=registry.issue_case_token('boundary-lane',row.case_id)
        request=evaluation_request(desc,q)
        assert registry.admit_eval(token,export,desc,request)
        result=fake_normal_completion(registry,request)
        registry.capture_prediction('boundary-lane',row.case_id,result)
    return registry.seal_predictions()


def test_private_score_configuration_rejects_alternate_completed_registry():
    # This exercises the actual scorer's configuration-lock component,
    # without any actual private labels or score. Both registry packets
    # are complete and legitimate under their OWN fabricated approval.
    export,c,rows,plan=boundary_plan()
    approved=((export,c),); ids=('boundary-lane',)
    expected=independent_lane_approvals(approved,(plan,),ids)
    lock=PrivateScoreConfigurationLock(expected,'c'*64)
    good=IndependentEvalRegistry(approved,(plan,),ids,private_target_commitment='c'*64,
                                 require_private_score_lock=True)
    with pytest.raises(ValueError,match='not designated'):
        good.issue_case_token('boundary-lane',rows[0].case_id)
    other_plan=replace(plan,specification=replace(plan.specification,readout_sha='e'*64))
    other_approved=independent_lane_approvals(approved,(other_plan,),ids)
    other=IndependentEvalRegistry(approved,(other_plan,),ids,private_target_commitment='c'*64,
                                  require_private_score_lock=True)
    assert expected[0].descriptor.spec.manifest_sha==other_approved[0].descriptor.spec.manifest_sha
    assert expected[0].descriptor.digest!=other_approved[0].descriptor.digest
    assert frozen_configuration_digest(expected)!=frozen_configuration_digest(other_approved)
    with pytest.raises(ValueError,match='independently approved registry configuration'):
        lock.bind_registry(other)
    lock.bind_registry(good)
    other_lock=PrivateScoreConfigurationLock(other_approved,'c'*64)
    other_lock.bind_registry(other)
    other_packet=finish_boundary_registry(other,export,rows)
    # Alternate complete registry has the same target-commitment placeholder,
    # case IDs, export and manifest, but a different independently derived spec.
    assert other_lock.verify_complete(other,other_packet)['lanes'][0]['eval_id']=='boundary-lane'
    with pytest.raises(ValueError,match='designated exact independently approved'):
        lock.verify_complete(other,other_packet)
    good_packet=finish_boundary_registry(good,export,rows)
    assert lock.verify_complete(good,good_packet)['configuration_lock']==lock.digest
    with pytest.raises(ValueError,match='designated exact independently approved'):
        lock.verify_complete(good,other_packet)
    # Even a second separately completed registry with identical immutable
    # configuration is not the single designated registry instance.
    duplicate=IndependentEvalRegistry(approved,(plan,),ids,private_target_commitment='c'*64,
                                      require_private_score_lock=True)
    duplicate_lock=PrivateScoreConfigurationLock(expected,'c'*64)
    duplicate_lock.bind_registry(duplicate)
    duplicate_packet=finish_boundary_registry(duplicate,export,rows)
    assert duplicate_lock.verify_complete(duplicate,duplicate_packet)['configuration_lock']==lock.digest
    with pytest.raises(ValueError,match='designated exact independently approved'):
        lock.verify_complete(duplicate,duplicate_packet)
