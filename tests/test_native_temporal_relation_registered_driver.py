"""Prospective fabricated-only registered role/hard-resource contract tests.

No actual registered TASK plans/recipes, real external authority, process
spawn/kill, cgroup or /proc access, model construction, training, score
or task data. Pure metadata/evidence refusal tests only. No tests executed
to prepare this source.
"""
from dataclasses import asdict,replace
from threading import RLock

import pytest

from core.execution.receipt_bound_learning import fingerprint
from evaluation.native_temporal_relation_run_authority import MAX_RSS,MAX_WALL_NS
from evaluation.native_temporal_relation_hard_resource import (
    HARD_SCHEMA,DEADLINE_KIND,HardScopeLease,LinuxCgroupObservation,
    ExternalHardScopeConfirmation,HardScopeWatch,verify_hard_observation,
)
from evaluation.native_temporal_relation_registered_driver import (
    semantic_scope_key,RoleSequence,RegisteredRoleReceipt,RegisteredRoleCompletion,
    RegisteredRoleGuard,RegisteredRelationDriver,
)


def lease_fixture():
    # Fabricated metadata only, not a real environment, process, cgroup
    # or actual authenticated supervisor receipt.
    fields=dict(scope_key='a'*64,run_id='non-task-metadata',environment_id='fabricated-unit-env',
        worker_pid=101,worker_start_ticks=4545,supervisor_pid=99,cgroup_relative='/fabricated/unit-scope',
        cgroup_dev=17,cgroup_ino=1011,nr_descendants=0,nr_dying_descendants=0,
        memory_max_bytes=MAX_RSS,swap_max_bytes=0,pids_max=32,
        cpu_quota_us=100000,cpu_period_us=100000,
        memory_event_start=(('max',0),('oom',0),('oom_kill',0)),
        launched_monotonic_ns=100,deadline_monotonic_ns=100+MAX_WALL_NS,
        deadline_kind=DEADLINE_KIND,supervisor_receipt_sha='b'*64)
    item=HardScopeLease(**fields,digest=fingerprint({'schema':HARD_SCHEMA,**fields}))
    item.verify()
    return item


def observation_fixture(lease):
    return LinuxCgroupObservation(lease.worker_pid,lease.worker_start_ticks,lease.cgroup_relative,
        lease.cgroup_dev,lease.cgroup_ino,(lease.worker_pid,),lease.nr_descendants,lease.nr_dying_descendants,
        lease.memory_max_bytes,lease.swap_max_bytes,
        lease.pids_max,lease.cpu_quota_us,lease.cpu_period_us,1,0,lease.memory_event_start,
        lease.launched_monotonic_ns+1)


def rehash_lease(lease,**edits):
    fields=asdict(lease); fields.pop('digest'); fields.update(edits)
    return HardScopeLease(**fields,digest=fingerprint({'schema':HARD_SCHEMA,**fields}))


def test_exact_fabricated_hard_observation_rejects_shared_scope_or_worker_drift():
    lease=lease_fixture(); obs=observation_fixture(lease)
    verify_hard_observation(lease,obs)  # pure metadata; NOT real hard authority
    for changed in (replace(obs,procs=(101,102)),replace(obs,start_ticks=4546),
                    replace(obs,ino=1012),replace(obs,pid=102),replace(obs,frozen=1)):
        with pytest.raises(ValueError,match='exclusive cgroup worker identity'):
            verify_hard_observation(lease,changed)


def test_fabricated_hard_observation_control_and_deadline_drift_refusal():
    lease=lease_fixture(); obs=observation_fixture(lease)
    for changed in (replace(obs,memory_max_bytes=MAX_RSS+1),replace(obs,swap_max_bytes=1),
                    replace(obs,pids_max=33),replace(obs,cpu_quota_us=200000),
                    replace(obs,memory_events=(('max',1),('oom',0),('oom_kill',0)))):
        with pytest.raises(ValueError,match='hard control drift or memory limit'):
            verify_hard_observation(lease,changed)
    with pytest.raises(ValueError,match='wall deadline passed'):
        verify_hard_observation(lease,replace(obs,observed_monotonic_ns=lease.deadline_monotonic_ns))
    # Even locally rehashed approval metadata cannot exceed fixed hard bounds.
    with pytest.raises(ValueError,match='external owned hard resource lease'):
        rehash_lease(lease,memory_max_bytes=MAX_RSS+1).verify()
    with pytest.raises(ValueError,match='external owned hard resource lease'):
        rehash_lease(lease,deadline_monotonic_ns=100+MAX_WALL_NS+1).verify()
    with pytest.raises(ValueError,match='exclusive delegated cgroup relative path'):
        rehash_lease(lease,cgroup_relative='/').verify()


def hard_confirmation_fixture(lease,obs):
    # Pure fabricated schema checks; NEVER an externally authenticated
    # service or actual hard-resource proof.
    fields=dict(lease_digest=lease.digest,observation_digest=obs.digest,supervisor_evidence_sha='c'*64,
        independently_owned_worker=True,supervisor_outside_cgroup=True,cpu_only_verified=True,
        hard_memory_verified=True,hard_os_wall_deadline_verified=True,kill_and_reap_contract_verified=True)
    return ExternalHardScopeConfirmation(**fields,digest=fingerprint({
        'schema':'relation-external-hard-scope-confirmation-v1',**fields}))


def test_independent_os_wall_and_ordinary_reap_required_even_if_locally_rehashed():
    lease=lease_fixture(); obs=observation_fixture(lease)
    c=hard_confirmation_fixture(lease,obs)
    c.verify(lease,obs)
    for key in ('hard_os_wall_deadline_verified','kill_and_reap_contract_verified','supervisor_outside_cgroup'):
        fields=asdict(c); fields.pop('digest'); fields[key]=False
        fake=ExternalHardScopeConfirmation(**fields,digest=fingerprint({
            'schema':'relation-external-hard-scope-confirmation-v1',**fields}))
        with pytest.raises(ValueError,match='independent hard supervisor evidence required'):
            fake.verify(lease,obs)
    with pytest.raises(ValueError,match='independent hard supervisor evidence required'):
        c.verify(lease,replace(obs,observed_monotonic_ns=obs.observed_monotonic_ns+1))


def test_absent_real_external_owner_or_supervisor_refuses_before_task_or_os_access():
    lease=lease_fixture()
    with pytest.raises(ValueError,match='authenticated external hard supervisor required'):
        HardScopeWatch(lease,None)
    with pytest.raises(ValueError,match='authenticated registered task owner required'):
        RegisteredRoleGuard(None,None,None,None,None,None)


def claim(role,prior,permit='d'*64,receipt='e'*64):
    fields=dict(scope_key='a'*64,registration_digest='b'*64,run_confirmation_digest='c'*64,
                role=role,previous_completion_digest=prior,actual_external_permit_sha=permit,
                consumed_role_receipt_sha=receipt)
    return RegisteredRoleReceipt(**fields,digest=fingerprint({
         'schema':'relation-registered-role-receipt-v1',**fields}))


def completion(receipt,result,external):
    fields=dict(scope_key=receipt.scope_key,role=receipt.role,role_receipt_digest=receipt.digest,
                result_digest=result,external_completion_receipt_sha=external)
    return RegisteredRoleCompletion(**fields,digest=fingerprint({
        'schema':'relation-registered-role-completion-v1',**fields}))


def test_pure_role_sequence_wrong_order_permanently_held_and_no_actual_registration():
    gate=RoleSequence('a'*64,'b'*64,'c'*64)
    with pytest.raises(ValueError,match='role receipt scope/order'):
        gate.accept_claim(claim('EVALUATOR_OWNER',None))
    with pytest.raises(ValueError,match='role sequence held'):
        gate.next_role()
    # Stable semantic scope excludes code version and worker directory.
    assert semantic_scope_key('9'*64)==semantic_scope_key('9'*64)
    assert semantic_scope_key('9'*64)!=semantic_scope_key('8'*64)


def test_pure_role_sequence_distinct_external_claim_and_completion_order():
    gate=RoleSequence('a'*64,'b'*64,'c'*64)
    first=claim('TRAIN_OWNER',None)
    gate.accept_claim(first)
    with pytest.raises(ValueError,match='role sequence held, active or complete'):
        gate.next_role()
    c1=completion(first,'1'*64,'2'*64); gate.accept_completion(c1,'1'*64)
    assert gate.next_role()==('EVALUATOR_OWNER',c1.digest)
    second=claim('EVALUATOR_OWNER',c1.digest,'3'*64,'4'*64);gate.accept_claim(second)
    c2=completion(second,'5'*64,'6'*64);gate.accept_completion(c2,'5'*64)
    third=claim('PRIVATE_SCORE_OWNER',c2.digest,'7'*64,'8'*64);gate.accept_claim(third)
    c3=completion(third,'9'*64,'0'*64);gate.accept_completion(c3,'9'*64)
    with pytest.raises(ValueError,match='role sequence held, active or complete'):
        gate.next_role()


def test_pure_role_rehashed_previous_witness_and_cross_role_permit_reuse_refused():
    gate=RoleSequence('a'*64,'b'*64,'c'*64)
    first=claim('TRAIN_OWNER',None); gate.accept_claim(first)
    c1=completion(first,'1'*64,'2'*64);gate.accept_completion(c1,'1'*64)
    # Different locally rehashed evaluator receipt reuses actual prior
    # permit. It cannot become a distinct registered role.
    with pytest.raises(ValueError,match='role permit/receipt reuse'):
        gate.accept_claim(claim('EVALUATOR_OWNER',c1.digest,first.actual_external_permit_sha,'4'*64))
    with pytest.raises(ValueError,match='role sequence held'):
        gate.next_role()
    other=RoleSequence('a'*64,'b'*64,'c'*64)
    other.accept_claim(first);other.accept_completion(c1,'1'*64)
    with pytest.raises(ValueError,match='role receipt scope/order'):
        other.accept_claim(claim('EVALUATOR_OWNER','f'*64,'3'*64,'4'*64))


def test_pure_role_completion_cannot_claim_different_result_and_replay():
    gate=RoleSequence('a'*64,'b'*64,'c'*64)
    first=claim('TRAIN_OWNER',None);gate.accept_claim(first)
    c1=completion(first,'1'*64,'2'*64)
    with pytest.raises(ValueError,match='external role completion binding'):
        gate.accept_completion(c1,'3'*64)
    with pytest.raises(ValueError,match='actual active registered role completion'):
        gate.accept_completion(c1,'1'*64)


def test_fabricated_hard_leaf_and_path_reject_descendants_and_double_root():
    lease=lease_fixture(); obs=observation_fixture(lease)
    for relative in ('//outside','//sys/fs/cgroup/unit','/fabricated/../unit'):
        with pytest.raises(ValueError,match='exclusive delegated cgroup relative path'):
            rehash_lease(lease,cgroup_relative=relative).verify()
    for key in ('nr_descendants','nr_dying_descendants'):
        with pytest.raises(ValueError,match='actual exclusive leaf cgroup'):
            verify_hard_observation(lease,replace(obs,**{key:1}))
        with pytest.raises(ValueError,match='external owned hard resource lease'):
            rehash_lease(lease,**{key:1}).verify()
        with pytest.raises(ValueError,match='exact hard observation field types'):
            verify_hard_observation(lease,replace(obs,**{key:False}))


def test_duplicate_active_role_claim_permanently_retires_sequence():
    gate=RoleSequence('a'*64,'b'*64,'c'*64)
    first=claim('TRAIN_OWNER',None); gate.accept_claim(first)
    # Unlike passive next_role introspection, an active second claim
    # is a terminal protocol attempt.
    with pytest.raises(ValueError,match='role sequence held, active or complete'):
        gate.accept_claim(first)
    with pytest.raises(ValueError,match='actual active registered role completion'):
        gate.accept_completion(completion(first,'1'*64,'2'*64),'1'*64)
    with pytest.raises(ValueError,match='role sequence held'):
        gate.next_role()


class _LifecycleSentinel:
    """Pure metadata spy, not an actual owner/supervisor/verifier.

    Never passed as a real constructor authority. Only the private
    already-claimed lifecycle state is fabricated in this unit test.
    Any unexpected operation fails before any task or resource activity.
    """
    def __init__(self):
        self.hard_retired=0; self.native_parked=0; self.external_parked=0
    def retire(self):self.hard_retired+=1
    def park_native(self):self.native_parked+=1
    def park_registered_run(self,registration,confirmation):self.external_parked+=1
    def check(self):raise AssertionError('no live hard probe in metadata test')
    def consume_registered_role(self,*args):raise AssertionError('no actual role claim in metadata test')
    def complete_registered_role(self,*args):raise AssertionError('no actual role completion in metadata test')


def _claimed_lifecycle_metadata():
    # Isolated fabricated already-consumed lifecycle state ONLY.
    # No actual external registration/receipt, owner, token or OS.
    spy=_LifecycleSentinel()
    gate=object.__new__(RegisteredRoleGuard)
    gate._registration=object(); gate._confirmation=object()
    gate._hard=spy; gate._authority=spy; gate._external=spy
    gate._roles=RoleSequence('a'*64,'b'*64,'c'*64)
    gate._held=False; gate._busy=False; gate._claim_attempted=True
    return gate,spy


def _assert_terminal_lifecycle(gate,spy):
    assert gate._held is True
    assert (spy.hard_retired,spy.native_parked,spy.external_parked)==(1,1,1)
    with pytest.raises(ValueError,match='actual independent registered role permit'):
        gate.claim('TRAIN_OWNER',object())
    with pytest.raises(ValueError,match='registered hard role held'):
        gate.check_active('TRAIN_OWNER')
    assert (spy.hard_retired,spy.native_parked,spy.external_parked)==(1,1,1)


def test_missing_out_of_order_and_unclaimed_local_role_attempts_park_once():
    for operation,match in (
        (lambda g:g.claim('TRAIN_OWNER',None),'actual independent registered role permit'),
        (lambda g:g.claim('EVALUATOR_OWNER',object()),'registered role order'),
        (lambda g:g.check_active('TRAIN_OWNER'),'no active registered role'),
        (lambda g:g.complete('TRAIN_OWNER',object()),'no active registered role'),
    ):
        gate,spy=_claimed_lifecycle_metadata()
        with pytest.raises(ValueError,match=match):
            operation(gate)
        _assert_terminal_lifecycle(gate,spy)


def test_registered_driver_bad_role_entry_after_claim_is_terminal_not_retryable():
    for method,prior,token,match in (
        ('run_train',None,None,'registered actual TRAIN role once'),
        ('run_train',object(),object(),'registered actual TRAIN role once'),
        ('run_train',None,object(),'actual independent registered role permit'),
        ('run_evaluator',None,object(),'registered actual evaluator role once'),
        ('run_private_score',None,object(),'registered actual private score role once'),
    ):
        gate,spy=_claimed_lifecycle_metadata()
        # No actual constructor/registration/materialization or task.
        driver=object.__new__(RegisteredRelationDriver)
        driver._guard=gate; driver._lock=RLock(); driver._train=prior
        driver._evaluation=None; driver._combined=None; driver._orchestrator=None
        with pytest.raises(ValueError,match=match):
            getattr(driver,method)(None,token)
        _assert_terminal_lifecycle(gate,spy)


def test_swallowed_nested_role_callback_cannot_resume_outer_claim():
    gate,spy=_claimed_lifecycle_metadata()
    def attempted_callback():
        with pytest.raises(ValueError,match='actual independent registered role permit'):
            gate.claim('TRAIN_OWNER',object())
        assert gate._busy is True  # outer busy flag not cleared by nested refusal
        return object()
    spy.check=attempted_callback
    with pytest.raises(ValueError,match='registered role parked during hard check'):
        gate.claim('TRAIN_OWNER',object())
    assert gate._busy is False
    _assert_terminal_lifecycle(gate,spy)


def test_hard_watch_nested_refusal_permanently_retires_metadata_guard(monkeypatch):
    from evaluation import native_temporal_relation_hard_resource as hard
    lease=lease_fixture(); obs=observation_fixture(lease)
    calls=[]
    def fake_readback(supplied):
        assert supplied==lease
        calls.append('fabricated')
        return obs
    monkeypatch.setattr(hard,'observe_current_linux_worker',fake_readback)
    class MetadataCallback:
        def verify_live_hard_scope(self,expected,observed):
            assert expected==lease and observed==obs
            with pytest.raises(ValueError,match='hard scope held or reentrant'):
                watch.check()
            assert watch._checking is True
            return hard_confirmation_fixture(lease,obs)
    # Bypass actual constructor only to isolate a local metadata guard.
    # Never register a real supervisor or call a real OS readback.
    watch=object.__new__(HardScopeWatch)
    watch._lease=lease; watch._external=MetadataCallback()
    watch._checking=False; watch._held=False
    with pytest.raises(ValueError,match='hard scope parked during supervisor callback'):
        watch.check()
    assert watch._held is True and watch._checking is False
    with pytest.raises(ValueError,match='hard scope held or reentrant'):
        watch.check()
    assert calls==['fabricated']
