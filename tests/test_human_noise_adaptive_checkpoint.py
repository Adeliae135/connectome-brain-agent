import unittest
from unittest.mock import patch
import json,inspect,os,stat,tempfile,time
import numpy as np
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_variable_current_diagnostic import normalize_synthetic_trial
from scripts import human_noise_adaptive_reference as ref
from scripts import human_noise_adaptive_checkpoint as chk

def fresh_fixture():
    # New development-only 5ms synthetic input, never a prior stress or
    # human waveform. Abrupt currents plus initial subthreshold v.
    i=np.full(250,12.);i[11:37]=190.;i[79:102]=-20.;i[187:223]=235.
    initial=-35.
    return normalize_synthetic_trial(i,np.full(i.shape,initial),
        current_unit="pA",voltage_unit="mV",current_conversion=1.,
        voltage_conversion=1.,current_offset_si=0.,voltage_offset_si=0.,
        current_dt_ms=.02,voltage_dt_ms=.02,current_origin_s=0.,voltage_origin_s=0.,
        holding_pA=12.,initial_mV=initial,origin="synthetic",role="diagnostic_train_only")

P=(200.,10.,-65.)
def frozen_fixture(tag=b"fresh-checkpoint-dev-v1"):
    return chk.freeze(fresh_fixture(),legacy.DEFAULT,P,tag)

def start(j,f):
    return chk.start(f,j,rhs_cap=1_000_000,wall_cap_ns=120*10**9,now_ns=time.time_ns())

def chunk(j,f,head,bins):
    h=chk.take_lease(f,j,head,bins=bins,reserved_rhs=40_000,
                     reserved_wall_ns=2*10**9,now_ns=time.time_ns())
    return chk.run_leased_chunk(f,j,h)

def replay_with_state_reference(f):
    # Test-only instrumentation of exact original function return to expose
    # final V/w; no change to integration, profile or event checks.
    src=inspect.getsource(ref.adaptive_replay)
    old="return AdaptiveReplay(profile,np.asarray(events,dtype=np.float64),common,\n                          budget.rhs_calls-start_calls)"
    new="return (AdaptiveReplay(profile,np.asarray(events,dtype=np.float64),common,\n                          budget.rhs_calls-start_calls),v,w)"
    if src.count(old)!=1:raise AssertionError("exact_original_return_pin_missing")
    note=src.replace(old,new)
    assert note.replace(new,old)==src
    namespace=ref.__dict__.copy()
    with patch.dict(namespace,{"NATIVE_SAMPLES":len(f.trial.command_pA),"HORIZON_MS":f.trial.horizon_ms}):
        exec(compile(note,"<test-only-original-state-observation>","exec"),namespace)
        budget=ref.WorkBudget.start()
        a=namespace["adaptive_replay"](f.trial,f.parameters,passive=f.passive,profile=ref.CANDIDATE,budget=budget)
        b=namespace["adaptive_replay"](f.trial,f.parameters,passive=f.passive,profile=ref.FINER,budget=budget)
    return a,b,budget.rhs_calls

class NativeCheckpointTests(unittest.TestCase):
    def test_planned_interruption_multiple_boundaries_bitwise_both_profiles(self):
        f=frozen_fixture();j=chk.MemoryJournal();h=start(j,f)
        initial=j.load(h)
        for profile in ("candidate","finer"):
            for n in (1,6,19,43,181):
                old=j.load(h);h=chunk(j,f,h,n);new=j.load(h)
                self.assertEqual(new["state"]["next_bin"],old["state"]["next_bin"]+n)
                self.assertGreaterEqual(new["rhs_used"],old["rhs_used"])
                self.assertGreaterEqual(new["cpu_used_ns"],old["cpu_used_ns"])
                self.assertGreaterEqual(new["wall_used_ns"],old["wall_used_ns"])
                self.assertEqual(new["wall_deadline_ns"],initial["wall_deadline_ns"])
                # Planned stop/recovery from externally pinned exact head.
                j2=chk.MemoryJournal();j2.blob=bytes(j.blob);j2.receipt=j.receipt;j=j2
                self.assertEqual(j.load(h),new)
            if profile=="candidate":
                self.assertEqual(j.load(h)["phase"],"candidate_complete")
                self.assertIsNone(j.receipt)
                h=chk.start_finer(f,j,h,now_ns=time.time_ns())
                self.assertIsNotNone(j.receipt)
                self.assertEqual(j.load(h)["rhs_used"],new["rhs_used"])
                self.assertEqual(j.load(h)["wall_deadline_ns"],initial["wall_deadline_ns"])
        a,b=chk.final_runs(f,j,h);actual=j.load(h)
        (ar,av,aw),(br,bv,bw),total=replay_with_state_reference(f)
        for x,y in ((a,ar),(b,br)):
            self.assertEqual(x.events_ms.tobytes(),y.events_ms.tobytes())
            self.assertEqual(x.common_voltage_mV.tobytes(),y.common_voltage_mV.tobytes())
            self.assertEqual(x.rhs_calls,y.rhs_calls)
        self.assertTrue(len(a.events_ms)>0 and len(b.events_ms)>0)
        self.assertEqual(actual["candidate"]["state"]["v"],chk.hx(av))
        self.assertEqual(actual["candidate"]["state"]["w"],chk.hx(aw))
        self.assertEqual(actual["state"]["v"],chk.hx(bv))
        self.assertEqual(actual["state"]["w"],chk.hx(bw))
        self.assertEqual(actual["rhs_used"],total)
        self.assertEqual(actual["rhs_cap"],initial["rhs_cap"])
        self.assertEqual(actual["wall_cap_ns"],initial["wall_cap_ns"])
        self.assertEqual(actual["phase"],"complete")
        with self.assertRaises(ValueError):chk.take_lease(f,j,h,bins=1,reserved_rhs=100,
            reserved_wall_ns=10**7,now_ns=time.time_ns())
        j.receipt=j.receipt+b"x"
        with self.assertRaisesRegex(ValueError,"missing_or_tampered_candidate_receipt"):
            chk.final_runs(f,j,h)
    def test_stale_duplicate_lease_claim_and_unknown_loss_charges_cap(self):
        f=frozen_fixture();j=chk.MemoryJournal();h=start(j,f)
        reserved=chk.take_lease(f,j,h,bins=5,reserved_rhs=123,
            reserved_wall_ns=10**9,now_ns=time.time_ns())
        with self.assertRaises(ValueError):chk.take_lease(f,j,h,bins=5,reserved_rhs=123,
            reserved_wall_ns=10**9,now_ns=time.time_ns())
        running=chk.claim_lease(f,j,reserved,now_ns=time.time_ns())
        with self.assertRaises(ValueError):chk.run_leased_chunk(f,j,reserved)
        with self.assertRaisesRegex(ValueError,"no_unclaimed_active_lease"):
            chk.run_leased_chunk(f,j,running)
        stopped=chk.mark_unknown_lease_lost(f,j,running,now_ns=time.time_ns())
        s=j.load(stopped)
        self.assertEqual(s["phase"],"abstained")
        self.assertEqual(s["rhs_used"],123)
        self.assertEqual(s["wall_used_ns"],10**9)
        self.assertEqual(s["unknown_cpu_lease_ns"],10**9)
        self.assertEqual(s["state"]["next_bin"],0)
        with self.assertRaises(ValueError):chk.take_lease(f,j,stopped,bins=5,reserved_rhs=123,
            reserved_wall_ns=10**9,now_ns=time.time_ns())
    def test_tamper_wrong_manifest_or_clock_rollback_refused(self):
        f=frozen_fixture();j=chk.MemoryJournal();h=start(j,f)
        with self.assertRaisesRegex(ValueError,"wrong_frozen_checkpoint_pin"):
            chk.take_lease(frozen_fixture(b"different-sealed-fixture"),j,h,bins=1,
                reserved_rhs=100,reserved_wall_ns=10**7,now_ns=time.time_ns())
        with self.assertRaisesRegex(ValueError,"deadline_or_clock_rollback"):
            chk.take_lease(f,j,h,bins=1,reserved_rhs=100,reserved_wall_ns=10**7,
                now_ns=j.load(h)["last_wall_ns"]-1)
        j.blob=j.blob+b" "
        with self.assertRaisesRegex(ValueError,"checkpoint_head_digest_mismatch"):j.load(h)
    def test_wrong_generation_and_missing_expected_journal_refused(self):
        f=frozen_fixture();j=chk.MemoryJournal();h=start(j,f)
        with self.assertRaisesRegex(ValueError,"wrong_checkpoint_generation"):
            j.cas(h,j.load(h))
        s=j.load(h);s["generation"]+=2
        with self.assertRaisesRegex(ValueError,"wrong_checkpoint_generation"):
            j.cas(h,s)
        missing=chk.MemoryJournal()
        with self.assertRaisesRegex(ValueError,"missing_checkpoint"):
            missing.load(h)
        with self.assertRaisesRegex(ValueError,"stale_or_duplicate_checkpoint"):
            missing.cas(h,s)
    def test_shared_budget_reservation_never_reset(self):
        f=frozen_fixture();j=chk.MemoryJournal();h=chk.start(f,j,rhs_cap=1000,
          wall_cap_ns=10**9,now_ns=time.time_ns())
        for rhs,wall in ((1001,10**7),(100,10**9+1)):
            with self.assertRaisesRegex(ValueError,"global_budget_reservation_exhausted"):
                chk.take_lease(f,j,h,bins=1,reserved_rhs=rhs,reserved_wall_ns=wall,now_ns=time.time_ns())
        self.assertEqual(j.load(h)["rhs_used"],0)
    @unittest.skipUnless(os.name=="posix" and hasattr(os,"O_NOFOLLOW")
                         and hasattr(os,"O_DIRECTORY"), "POSIX-only local private journal")
    def test_file_journal_atomic_cas_private_readback(self):
        try:td=tempfile.TemporaryDirectory()
        except (OSError,PermissionError):self.skipTest("child filesystem read-only; root must run")
        with td as path:
            # Trusted temp directory on macOS may be under /var -> /private/var.
            path=os.path.realpath(path)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode),0o700)
            f=frozen_fixture();j=chk.AtomicPrivateJournal(path);h=start(j,f)
            self.assertEqual(stat.S_IMODE(os.stat(os.path.join(path,"checkpoint.json")).st_mode),0o600)
            new=chunk(j,f,h,250)
            j2=chk.AtomicPrivateJournal(path)
            with self.assertRaises(ValueError):j2.load(h)
            self.assertEqual(j2.load(new)["phase"],"candidate_complete")
            fine=chk.start_finer(f,j2,new,now_ns=time.time_ns())
            self.assertEqual(stat.S_IMODE(os.stat(os.path.join(path,"candidate_receipt.json")).st_mode),0o600)
            done=chunk(j2,f,fine,250)
            a,b=chk.final_runs(f,j2,done)
            self.assertGreater(len(a.events_ms),0)
            self.assertGreater(len(b.events_ms),0)
            # Stale file journal head cannot overwrite final state.
            with self.assertRaises(ValueError):j2.cas(new,j2.load(done))
    @unittest.skipUnless(os.name=="posix" and hasattr(os,"O_NOFOLLOW")
                         and hasattr(os,"O_DIRECTORY"), "POSIX-only local private journal")
    def test_file_journal_rejects_alias_and_hardlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root=os.path.realpath(temp)
            path=os.path.join(root,"journal");os.mkdir(path,0o700)
            alias=os.path.join(root,"alias");os.symlink(path,alias)
            with self.assertRaises(ValueError):chk.AtomicPrivateJournal(alias)
            f=frozen_fixture();j=chk.AtomicPrivateJournal(path);h=start(j,f)
            checkpoint=os.path.join(path,"checkpoint.json")
            os.link(checkpoint,os.path.join(root,"other-link"))
            with self.assertRaisesRegex(ValueError,"unsafe_checkpoint_file"):j.load(h)

    def test_non_posix_adapter_fails_closed(self):
        with patch.object(chk.os,"name","nt"):
            with self.assertRaisesRegex(ValueError,"requires_posix"):
                chk.AtomicPrivateJournal("unused")



if __name__=="__main__":
    unittest.main()
