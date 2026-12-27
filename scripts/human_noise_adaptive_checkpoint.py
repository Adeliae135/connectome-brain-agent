"""Synthetic-only native-boundary checkpoint prototype; no real/long replay.

The journal is intentionally limited to new short synthetic fixtures.
A pending lease with unknown work FAILS CLOSED rather than replaying a
possibly completed chunk. The original adaptive solver is unchanged.
"""
from dataclasses import dataclass
import hashlib,json,math,os,stat,time,uuid
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from data.empirical.human_patchseq import additional_active as legacy
from scripts.human_noise_adaptive_reference import (
    CANDIDATE,FINER,NATIVE_MS,MAX_EVENTS_PER_BIN,PROGRESS_MS,ROOT_RESIDUAL_MV,
    MIN_UPWARD_DV,NEAR_CUTOFF_MV,NUMERICAL_EVENT_TOL_MS,NUMERICAL_VOLTAGE_RMSE_MV,
    AdaptiveReplay, require,
)
from scripts.human_noise_variable_current_diagnostic import SyntheticTrial
SOLVER_SHA="277c909d509e6698db114eb23181bf7e51bf22823b68ab738cc01fbea987a024"
MAX_SYNTHETIC_NATIVE_SAMPLES=5000
MAX_CHECKPOINT_BYTES=2_000_000

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def dec(x):
    v=float.fromhex(x);require(math.isfinite(v),"nonfinite_checkpoint_float");return v
def hx(x):
    v=float(x);require(math.isfinite(v),"nonfinite_checkpoint_float");return v.hex()

def encode(payload):
    content=canonical(payload)
    blob=canonical({"payload":payload,"payload_sha256":sha(content)})+b"\n"
    require(len(blob)<=MAX_CHECKPOINT_BYTES,"checkpoint_too_large")
    return blob
def decode(blob,expected_head):
    require(type(blob) is bytes and len(blob)<=MAX_CHECKPOINT_BYTES and
            type(expected_head) is str and sha(blob)==expected_head,
            "checkpoint_head_digest_mismatch")
    x=json.loads(blob)
    require(set(x)=={"payload","payload_sha256"} and
            sha(canonical(x["payload"]))==x["payload_sha256"] and
            encode(x["payload"])==blob,"checkpoint_payload_digest_mismatch")
    return x["payload"]

def generation_guard(prior,head,payload):
    gen=payload.get("generation")
    require(type(gen) is int and gen>=0,"invalid_checkpoint_generation")
    if prior is None:
        require(head is None and gen==0,"wrong_initial_generation")
    else:
        prev=decode(prior,head)
        require(gen==prev["generation"]+1,"wrong_checkpoint_generation")

class MemoryJournal:
    """Durable-storage semantics mock, not evidence of filesystem durability."""
    def __init__(self):self.blob=None;self.receipt=None
    def load(self,head):
        require(self.blob is not None,"missing_checkpoint")
        return decode(self.blob,head)
    def cas(self,head,payload):
        require((self.blob is None and head is None) or
                (self.blob is not None and head==sha(self.blob)),
                "stale_or_duplicate_checkpoint")
        generation_guard(self.blob,head,payload)
        blob=encode(payload);self.blob=blob
        return sha(blob)
    def save_candidate_receipt(self,blob):
        require(self.receipt is None or self.receipt==blob,
                "candidate_receipt_conflict")
        self.receipt=blob;return sha(blob)
    def check_candidate_receipt(self,head):
        require(self.receipt is not None and sha(self.receipt)==head,
                "missing_or_tampered_candidate_receipt")

class AtomicPrivateJournal:
    """POSIX atomic CAS store, root must verify real disk durability separately."""
    def __init__(self,directory):
        require(os.name=="posix" and hasattr(os,"O_NOFOLLOW") and hasattr(os,"O_DIRECTORY"),
                "private_checkpoint_adapter_requires_posix")
        self.directory=Path(directory).absolute()
        require(self.directory.resolve(strict=True)==self.directory,
                "checkpoint_directory_alias_not_allowed")
        s=self.directory.lstat()
        require(stat.S_ISDIR(s.st_mode) and stat.S_IMODE(s.st_mode)==0o700
                and s.st_uid==os.geteuid(), "unsafe_checkpoint_directory")
    def _safe_read(self,name):
        p=self.directory/name
        if not p.exists() and not p.is_symlink():return None
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
        try:
            st=os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode)==0o600
                    and st.st_uid==os.geteuid() and st.st_nlink==1
                    and st.st_size<=MAX_CHECKPOINT_BYTES,"unsafe_checkpoint_file")
            with os.fdopen(fd,"rb",closefd=False) as f:
                blob=f.read(MAX_CHECKPOINT_BYTES+1)
            require(len(blob)==st.st_size,"checkpoint_read_size_changed")
            return blob
        finally:os.close(fd)
    def _atomic_replace(self,name,blob):
        require(len(blob)<=MAX_CHECKPOINT_BYTES,"checkpoint_too_large")
        path=self.directory/name
        temp=self.directory/(".checkpoint-"+uuid.uuid4().hex)
        fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        try:
            with os.fdopen(fd,"wb",closefd=False) as out:
                out.write(blob);out.flush();os.fsync(fd)
            os.close(fd);fd=None
            os.replace(temp,path)
            dd=os.open(self.directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:os.fsync(dd)
            finally:os.close(dd)
        finally:
            if fd is not None:os.close(fd)
            if temp.exists():temp.unlink()
    def _locked(self,fn):
        import fcntl
        lock=self.directory/"journal.lock"
        fd=os.open(lock,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            st=os.fstat(fd)
            require(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode)==0o600
                    and st.st_uid==os.geteuid() and st.st_nlink==1,
                    "unsafe_journal_lock")
            fcntl.flock(fd,fcntl.LOCK_EX)
            return fn()
        finally:os.close(fd)
    def load(self,head):
        return self._locked(lambda:decode(self._safe_read("checkpoint.json"),head))
    def cas(self,head,payload):
        def change():
            prior=self._safe_read("checkpoint.json")
            require((prior is None and head is None) or
                    (prior is not None and sha(prior)==head),
                    "stale_or_duplicate_checkpoint")
            generation_guard(prior,head,payload)
            blob=encode(payload);self._atomic_replace("checkpoint.json",blob)
            require(self._safe_read("checkpoint.json")==blob,"checkpoint_readback_mismatch")
            return sha(blob)
        return self._locked(change)
    def save_candidate_receipt(self,blob):
        def commit():
            prior=self._safe_read("candidate_receipt.json")
            require(prior is None or prior==blob,"candidate_receipt_conflict")
            if prior is None:self._atomic_replace("candidate_receipt.json",blob)
            require(self._safe_read("candidate_receipt.json")==blob,"candidate_receipt_readback_mismatch")
            return sha(blob)
        return self._locked(commit)
    def check_candidate_receipt(self,head):
        def check():
            prior=self._safe_read("candidate_receipt.json")
            require(prior is not None and sha(prior)==head,
                    "missing_or_tampered_candidate_receipt")
        return self._locked(check)

@dataclass(frozen=True)
class Frozen:
    trial:SyntheticTrial
    parameters:tuple
    passive:tuple
    manifest:dict
    manifest_sha:str

def freeze(trial,parameters,passive,fixture_bytes):
    require(isinstance(trial,SyntheticTrial) and trial.origin=="synthetic" and
            trial.role=="diagnostic_train_only" and
            len(trial.command_pA)<=MAX_SYNTHETIC_NATIVE_SAMPLES,
            "unqualified_checkpoint_source")
    p=np.asarray(parameters,dtype=np.float64)
    require(p.shape==legacy.DEFAULT.shape and np.isfinite(p).all()
            and np.all(p>=legacy.LOW) and np.all(p<=legacy.HIGH),
            "parameter_outside_original_bounds")
    require(len(passive)==3 and np.isfinite(passive).all() and passive[0]>0
            and passive[1]>0,"invalid_frozen_passive")
    require(type(fixture_bytes) is bytes and 1<=len(fixture_bytes)<=100_000,
            "invalid_synthetic_fixture_pin")
    m={"solver_sha256":SOLVER_SHA,"fixture_sha256":sha(fixture_bytes),
       "command_sha256":sha(np.asarray(trial.command_pA,dtype="<f8").tobytes()),
       "native_bins":len(trial.command_pA),"native_dt_ms":NATIVE_MS,
       "initial_v_hex":hx(trial.initial_mV),"parameters_hex":[hx(x) for x in p],
       "passive_hex":[hx(x) for x in passive],
       "candidate":[CANDIDATE.rtol,list(CANDIDATE.atol),CANDIDATE.max_step_ms],
       "finer":[FINER.rtol,list(FINER.atol),FINER.max_step_ms],"origin":"synthetic"}
    return Frozen(trial,tuple(p),tuple(passive),m,sha(canonical(m)))

def validate_pin(frozen,s):
    m=frozen.manifest
    require(s["manifest_sha256"]==frozen.manifest_sha and
            sha(canonical(m))==frozen.manifest_sha and
            sha(np.asarray(frozen.trial.command_pA,dtype="<f8").tobytes())==m["command_sha256"] and
            [hx(x) for x in frozen.parameters]==m["parameters_hex"] and
            [hx(x) for x in frozen.passive]==m["passive_hex"] and
            hx(frozen.trial.initial_mV)==m["initial_v_hex"],
            "wrong_frozen_checkpoint_pin")
    require(s["rhs_used"]>=0 and s["rhs_used"]<=s["rhs_cap"] and
            s["wall_used_ns"]>=0 and s["wall_used_ns"]<=s["wall_cap_ns"] and
            s["cpu_used_ns"]>=0,
            "invalid_budget_ledger")
    require(s["wall_deadline_ns"]==s["wall_start_ns"]+s["wall_cap_ns"] and
            s["last_wall_ns"]>=s["wall_start_ns"],"invalid_original_deadline")
    st=s["state"];k=st["next_bin"];n=len(frozen.trial.command_pA)
    require(type(k) is int and 0<=k<=n and dec(st["v"])<legacy.THRESHOLD_MV,
            "invalid_native_boundary_state")
    dec(st["w"])
    events=[dec(x) for x in st["events"]]
    require(all(0.<x<=k*NATIVE_MS+1e-9 and x<frozen.trial.horizon_ms
                for x in events) and all(a<b for a,b in zip(events,events[1:])),
            "invalid_event_prefix")
    expect=min(n//5,1+k//5)
    require(len(st["common"])==expect,"invalid_common_prefix")
    for x in st["common"]:dec(x)

def initial_state(frozen):
    return {"next_bin":0,"v":hx(frozen.trial.initial_mV),"w":hx(0.),
            "events":[],"common":[hx(frozen.trial.initial_mV)]}

def start(frozen,journal,*,rhs_cap,wall_cap_ns,now_ns):
    require(type(rhs_cap) is int and 0<rhs_cap<=150_000_000 and
            type(wall_cap_ns) is int and 0<wall_cap_ns<=1800*10**9,
            "invalid_global_caps")
    s={"manifest_sha256":frozen.manifest_sha,"generation":0,"phase":"candidate",
       "state":initial_state(frozen),"candidate":None,"candidate_receipt_sha256":None,
       "rhs_cap":rhs_cap,"rhs_used":0,"wall_cap_ns":wall_cap_ns,"wall_used_ns":0,
       "cpu_used_ns":0,"wall_start_ns":now_ns,"wall_deadline_ns":now_ns+wall_cap_ns,
       "last_wall_ns":now_ns,"pending":None,"terminal_reason":None}
    validate_pin(frozen,s)
    return journal.cas(None,s)

def take_lease(frozen,journal,head,*,bins,reserved_rhs,reserved_wall_ns,now_ns):
    s=journal.load(head);validate_pin(frozen,s)
    require(s["phase"] in ("candidate","finer") and s["pending"] is None,
            "active_lease_or_terminal_or_duplicate_work")
    require(s["last_wall_ns"]<=now_ns<s["wall_deadline_ns"],"deadline_or_clock_rollback")
    require(type(bins) is int and bins>0 and type(reserved_rhs) is int and reserved_rhs>0
            and type(reserved_wall_ns) is int and reserved_wall_ns>0,
            "invalid_lease")
    require(s["rhs_used"]+reserved_rhs<=s["rhs_cap"] and
            s["wall_used_ns"]+reserved_wall_ns<=s["wall_cap_ns"] and
            now_ns+reserved_wall_ns<=s["wall_deadline_ns"],"global_budget_reservation_exhausted")
    k=s["state"]["next_bin"];stop=min(k+bins,len(frozen.trial.command_pA))
    require(stop>k,"duplicate_completed_boundary")
    s["pending"]={"status":"reserved","start":k,"stop":stop,"rhs":reserved_rhs,
                  "wall_ns":reserved_wall_ns,"started_wall_ns":now_ns}
    s["last_wall_ns"]=now_ns;s["generation"]+=1
    return journal.cas(head,s)

def mark_unknown_lease_lost(frozen,journal,head,*,now_ns,known_failure=None):
    s=journal.load(head);validate_pin(frozen,s)
    lease=s["pending"];require(lease is not None,"no_pending_lease")
    # Unknown in-flight computation is not replayed. Conservatively charge
    # the full allocated lease. CPU used in the lost interval remains unknown.
    s["rhs_used"]+=lease["rhs"];s["wall_used_ns"]+=lease["wall_ns"]
    s["unknown_cpu_lease_ns"]=lease["wall_ns"]
    s["pending"]=None;s["phase"]="abstained";s["terminal_reason"]="lost_inflight_lease" if known_failure is None else "known_chunk_abstention"
    s["known_failure"]=known_failure
    s["last_wall_ns"]=max(now_ns,s["last_wall_ns"]);s["generation"]+=1
    validate_pin(frozen,s)
    return journal.cas(head,s)

class ChunkBudget:
    def __init__(self,pending,deadline_ns):
        self.rhs=0;self.rhs_cap=pending["rhs"]
        self.wall_started=time.monotonic_ns();self.cpu_started=time.process_time_ns()
        self.wall_cap_ns=pending["wall_ns"];self.deadline_ns=deadline_ns
    def check(self):
        require(time.monotonic_ns()-self.wall_started<self.wall_cap_ns
                and time.time_ns()<self.deadline_ns and self.rhs<=self.rhs_cap,
                "checkpoint_chunk_budget_exhausted")
    def account(self):
        self.rhs+=1;require(self.rhs<=self.rhs_cap,"checkpoint_chunk_rhs_exhausted")
        if self.rhs%256==0:self.check()
    def usage(self):
        return self.rhs,time.monotonic_ns()-self.wall_started,time.process_time_ns()-self.cpu_started

def advance_native_chunk(frozen,s,budget):
    """Copy of the pinned continuous RHS/event/guard semantics at bin boundaries."""
    profile=CANDIDATE if s["phase"]=="candidate" else FINER
    c,g,el=map(float,frozen.passive);vt,delta,reset,a,tauw,b=map(float,frozen.parameters)
    cutoff=legacy.THRESHOLD_MV
    t=frozen.trial;st=s["state"];lease=s["pending"]
    require(lease is not None and lease["start"]==st["next_bin"],"missing_native_lease")
    def deriv(v,w,I):
        budget.account()
        e=g*delta*math.exp(max(-50.,min(20.,(v-vt)/delta)))
        out=((-g*(v-el)+e-w+I)/c,(a*(v-el)-w)/tauw)
        require(math.isfinite(out[0]) and math.isfinite(out[1]),"nonfinite_rhs")
        return out
    def crossing(tm,y):return float(y[0]-cutoff)
    crossing.terminal=True;crossing.direction=1.
    def checked_dense(sol,I,terminal):
        require(sol.sol is not None and len(sol.t)>=2 and
                np.all(np.diff(sol.t)>0.) and np.isfinite(sol.y).all(),
                "invalid_adaptive_solution_axis")
        lo=sol.t[:-1];width=np.diff(sol.t)
        times=(lo[:,None]+width[:,None]*np.array([.25,.5,.75])).reshape(-1)
        vals=sol.sol(times);ends=sol.y[:,:-1] if terminal else sol.y
        q=np.concatenate((vals,ends),axis=1)
        require(np.isfinite(q).all(),"nonfinite_dense_state")
        require(np.all(q[0]<cutoff),"undetected_above_cutoff_dense_state")
        for j in np.flatnonzero(q[0]>=cutoff-NEAR_CUTOFF_MV):
            dv,_=deriv(float(q[0,j]),float(q[1,j]),I)
            require(dv>0.,"unresolved_nonupward_near_cutoff")
    v=dec(st["v"]);w=dec(st["w"]);events=[dec(x) for x in st["events"]]
    common=[dec(x) for x in st["common"]]
    for k in range(lease["start"],lease["stop"]):
        budget.check();I=float(t.command_pA[k]);elapsed=0.;rem=NATIVE_MS;crossings=0
        while rem>PROGRESS_MS:
            require(v<cutoff and math.isfinite(v) and math.isfinite(w),"invalid_segment_start")
            def rhs(tm,y):return deriv(float(y[0]),float(y[1]),I)
            sol=solve_ivp(rhs,(0.,rem),(v,w),method="DOP853",events=crossing,
                          dense_output=True,rtol=profile.rtol,atol=profile.atol,
                          max_step=min(profile.max_step_ms,rem))
            require(sol.success and sol.status in (0,1),"adaptive_solver_failed")
            roots=sol.t_events[0];terminal=sol.status==1
            require(len(roots)==int(terminal),"ambiguous_event_count_in_segment")
            checked_dense(sol,I,terminal)
            if not terminal:
                require(abs(float(sol.t[-1])-rem)<=1e-12,"incomplete_native_bin")
                v=float(sol.y[0,-1]);w=float(sol.y[1,-1]);elapsed+=rem;rem=0.;break
            require(crossings<MAX_EVENTS_PER_BIN,"multiple_event_boundary_ambiguity")
            tau=float(roots[0]);y=sol.y_events[0][0]
            require(math.isfinite(tau) and PROGRESS_MS<tau<=rem and np.isfinite(y).all()
                    and abs(float(y[0])-cutoff)<=ROOT_RESIDUAL_MV,"adaptive_root_residual_or_nonprogress")
            dv,_=deriv(float(y[0]),float(y[1]),I)
            require(dv>MIN_UPWARD_DV,"unresolved_grazing_crossing")
            elapsed+=tau;rem-=tau;event_time=k*NATIVE_MS+elapsed
            require(not events or event_time>events[-1],"nonincreasing_event_times")
            if event_time<t.horizon_ms-PROGRESS_MS:events.append(event_time)
            v=reset;w=float(y[1])+b;crossings+=1
        require(rem>=0. and rem<=PROGRESS_MS,"ambiguous_bin_remainder")
        if (k+1)%5==0 and k+1<len(t.command_pA):common.append(v)
    return {"next_bin":lease["stop"],"v":hx(v),"w":hx(w),
            "events":[hx(x) for x in events],"common":[hx(x) for x in common]}

def claim_lease(frozen,journal,head,*,now_ns):
    s=journal.load(head);validate_pin(frozen,s)
    lease=s["pending"]
    require(lease is not None and lease["status"]=="reserved" and
            s["phase"] in ("candidate","finer"),"no_unclaimed_active_lease")
    require(lease["started_wall_ns"]<=now_ns<s["wall_deadline_ns"] and
            now_ns<lease["started_wall_ns"]+lease["wall_ns"],"expired_or_rollback_lease")
    # CAS claim BEFORE numerical work. A concurrent/stale claimant fails
    # before computing. A running lease is never claimed again.
    lease["status"]="running";s["last_wall_ns"]=now_ns;s["generation"]+=1
    return journal.cas(head,s)

def run_leased_chunk(frozen,journal,head):
    head=claim_lease(frozen,journal,head,now_ns=time.time_ns())
    s=journal.load(head);validate_pin(frozen,s)
    lease=s["pending"]
    budget=ChunkBudget(lease,min(s["wall_deadline_ns"],
                                lease["started_wall_ns"]+lease["wall_ns"]))
    try:next_state=advance_native_chunk(frozen,s,budget);error=None
    except ValueError as e:next_state=None;error=str(e)
    rhs,wall,cpu=budget.usage();now=time.time_ns()
    if (error or rhs>lease["rhs"] or wall>lease["wall_ns"]
            or now>s["wall_deadline_ns"] or now<s["last_wall_ns"]):
        # Full reservation charged, no uncertain work replayed.
        return mark_unknown_lease_lost(frozen,journal,head,now_ns=now,known_failure=error or "chunk_budget_or_clock_exhausted")
    s["rhs_used"]+=rhs;s["wall_used_ns"]+=wall;s["cpu_used_ns"]+=cpu
    s["state"]=next_state;s["pending"]=None;s["last_wall_ns"]=now;s["generation"]+=1
    if next_state["next_bin"]==len(frozen.trial.command_pA):
        if s["phase"]=="candidate":
            s["candidate"]={"state":next_state,"rhs_calls":s["rhs_used"],
                            "cpu_ns":s["cpu_used_ns"],"wall_ns":s["wall_used_ns"]}
            s["phase"]="candidate_complete"
        else:s["phase"]="complete"
    validate_pin(frozen,s)
    return journal.cas(head,s)

def candidate_receipt(frozen,c):
    return encode({"synthetic_only":True,"candidate_complete":True,
                   "manifest_sha256":frozen.manifest_sha,
                   "candidate_events":len(c["state"]["events"]),
                   "rhs_calls":c["rhs_calls"],"wall_ns":c["wall_ns"],
                   "cpu_ns":c["cpu_ns"],"candidate_state_digest":sha(canonical(c["state"])),
                   "full_comparison":False})

def start_finer(frozen,journal,head,*,now_ns):
    s=journal.load(head);validate_pin(frozen,s)
    require(s["phase"]=="candidate_complete" and s["pending"] is None and s["candidate"] is not None,
            "candidate_not_complete_or_duplicate_finer")
    require(s["last_wall_ns"]<=now_ns<s["wall_deadline_ns"],"deadline_or_clock_rollback")
    c=s["candidate"]
    receipt=candidate_receipt(frozen,c)
    h=journal.save_candidate_receipt(receipt)
    journal.check_candidate_receipt(h)
    s["candidate_receipt_sha256"]=h
    s["phase"]="finer";s["state"]=initial_state(frozen)
    s["last_wall_ns"]=now_ns;s["generation"]+=1
    validate_pin(frozen,s)
    return journal.cas(head,s)

def final_runs(frozen,journal,head):
    s=journal.load(head);validate_pin(frozen,s)
    require(s["phase"]=="complete" and s["pending"] is None and
            s["candidate_receipt_sha256"] is not None,"incomplete_checkpoint_comparison")
    journal.check_candidate_receipt(s["candidate_receipt_sha256"])
    require(sha(candidate_receipt(frozen,s["candidate"]))==s["candidate_receipt_sha256"],
            "candidate_state_receipt_mismatch")
    def run(p,state,rhs):
        return AdaptiveReplay(p,np.array([dec(x) for x in state["events"]]),
                             np.array([dec(x) for x in state["common"]]),rhs)
    c=s["candidate"]
    return run(CANDIDATE,c["state"],c["rhs_calls"]),run(FINER,s["state"],s["rhs_used"]-c["rhs_calls"])
