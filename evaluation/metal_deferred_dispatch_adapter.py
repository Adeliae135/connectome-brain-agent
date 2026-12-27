"""Private per-instance dispatch state machine for #562; no Torch import.

The live subclass uses actual tensor guards. Pure here so exact pinned
parent dispatch-loop behavior can be verified with mock buffers on CPU.
No global monkeypatch, no alternate numerical runtime, no implicit fallback.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from hashlib import sha1
from pathlib import Path
from threading import Lock,get_ident
from evaluation.metal_deferred_zero_reward_emission import plan_chunk

BASE_COMMIT="31350105a895a392f6fc937a6ab5c7f950bae0ee"
SOURCE_BLOBS={
  "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
  "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
  "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
  "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
  "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
  "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
  "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
  "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
  "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
  "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
  "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
  "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
  "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
  "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
  "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
  "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
  "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
  "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
  "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
  "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
  "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
  "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
  "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
  "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
  "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
  "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
  "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
  "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
  "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
  "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
  "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
  "evaluation/native_metal_tiled_horizon.py": "da7f8c8728d866b14cab6bf1accd48c79d0b87bb",
  "evaluation/native_metal_combined_scale.py": "94d7ba44ea9b617ca2b757218d56366d93dbd270",
  "evaluation/metal_deferred_zero_reward_emission.py": "13f0b89bf4b3e07cea03cd8d7eb5ef0f71edbbc3",
  "evaluation/native_metal_learning_chunk.py": "13334e7425f590549846c9d47a72f3869233382d",
  "evaluation/metal_contiguous_budget.py": "d72f3d9c034b1e21b46db5b87d1366bd3db5753c",
  "evaluation/native_metal_contiguous_budget.py": "e13c8451bc74b8b25543e04dbf58036b460a28d2",
  "evaluation/native_metal_contiguous_budget_benchmark.py": "f9c61e663db0fbc173471e4d5083388998d75a3c",
  "evaluation/native_metal_streamed_drive.py": "b4801e12f88a60371c1fc0b53254bbe954020d53"
}
NEURONS=(4096,65536)
MAX_CHUNK=256
STATE_LIMIT=10_000_000
EXTRA_HOST_RESERVE=1_048_576


def verify_sources(root):
    for path,want in SOURCE_BLOBS.items():
        b=(Path(root)/path).read_bytes()
        if sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=want:
            raise RuntimeError("deferred adapter pinned source drift: "+path)


def check_domain(n,e,steps=None):
    if (type(n) is not int or n not in NEURONS or type(e) is not int or e!=n*16
            or 3*e+5*n>STATE_LIMIT
            or steps is not None and (type(steps) is not int or not 1<=steps<=MAX_CHUNK)):
        raise ValueError("deferred adapter requires bounded exact matched 4K/65K degree16 profile")


def tighten_admission(base):
    """Keep all original gate fields/decisions; add explicitly bounded host reserve."""
    fields=("required_bytes","host_available_bytes","mps_recommended_bytes","mps_driver_allocated_bytes")
    if any(type(base.get(k)) is not int or base[k]<0 for k in fields):
        raise ValueError("invalid original memory admission")
    if type(base.get("allowed")) is not bool or type(base.get("state_allowed")) is not bool:
        raise ValueError("invalid original memory admission flags")
    if (base.get("native_state_limit")!=STATE_LIMIT or type(base.get("native_state_elements")) is not int
            or base["native_state_elements"]<0 or base["state_allowed"]!=(base["native_state_elements"]<=STATE_LIMIT)
            or base["required_bytes"]<3*1024**3):
        raise ValueError("original memory admission cap/floor mismatch")
    available=min(base["host_available_bytes"],base["mps_recommended_bytes"]-base["mps_driver_allocated_bytes"])
    if base["allowed"]!=(base["state_allowed"] and available>=base["required_bytes"]):
        raise ValueError("inconsistent original memory admission")
    required=base["required_bytes"]+EXTRA_HOST_RESERVE
    return {"baseline":dict(base),"adapter_additional_host_reserve_bytes":EXTRA_HOST_RESERVE,
            "required_bytes":required,"allowed":base["allowed"] and available>=required}


def exact_modes(steps,reward_active):
    if type(steps) is not int or not 1<=steps<=MAX_CHUNK:
        raise ValueError("deferred adapter unsupported chunk size")
    if reward_active is None:return (2,)*steps
    if type(reward_active) not in (list,tuple) or len(reward_active)!=steps or any(type(v) is not bool for v in reward_active):
        raise ValueError("invalid original reward schedule")
    return tuple(2 if v else 1 for v in reward_active)


def _require(test,message):
    if not test:raise RuntimeError("deferred dispatch refused: "+message)


def _same(a,b):
    return len(a)==len(b) and all(x is y for x,y in zip(a,b,strict=True))


@dataclass(frozen=True,slots=True)
class StaticBinding:
    projection: tuple   # ptr, degree, key, target pointer, present
    original: object
    packed: object
    target_base: object
    inhibitory: object
    target: object
    budget_ptr: object
    budget_rows: object
    parameters: object
    parameter_ids: object
    constants: object

    def __post_init__(self):
        _require(type(self.projection) is tuple and len(self.projection)==5
                 and self.projection[3] is self.budget_ptr,"static layout ABI")


class TensorBindingChecks:
    """Guard only private time/mode table identities/content, once per chunk.

    Actual backend is torch. Mock backend implements same metadata/CPU
    methods. No per-step scalar read; original private step slices must
    have the exact same base and storage offsets as the pinned wrapper.
    """
    def __init__(self,backend,device,steps,signal):
        self.backend=backend;self.device=device;self.steps=steps;self.signal=signal
        self.time_base=None;self.mode_table=None

    def _tensor(self,x,dtype,shape):
        return (self.backend.is_tensor(x) and x.device==self.device and x.dtype==dtype
                and tuple(x.shape)==shape and x.is_contiguous())

    def step(self,step,t):
        dtype=self.backend.int32
        _require(self._tensor(step,dtype,(1,)) and step.storage_offset()==t,"step slice metadata")
        base=getattr(step,"_base",None)
        _require(self._tensor(base,dtype,(self.steps,)) and base.storage_offset()==0,"step slice base")
        if self.time_base is None:
            _require(t==0 and base.detach().cpu().tolist()==list(range(self.steps)),"step table content")
            self.time_base=base
        else:_require(base is self.time_base,"step table identity changed")

    def modes(self,table,signal,expected):
        _require(signal is self.signal and self._tensor(signal,self.backend.float32,(self.steps,1)),
                 "reward signal identity/metadata changed")
        _require(self._tensor(table,self.backend.int32,(self.steps,)) and table.storage_offset()==0,
                 "mode table metadata")
        if self.mode_table is None:
            _require(table.detach().cpu().tolist()==list(expected),"mode table content differs from host schedule")
            values=signal.detach().cpu().tolist()
            _require(len(values)==self.steps and all(
                len(row)==1 and (mode!=1 or row[0]==0.0) for mode,row in zip(expected,values,strict=True)),
                "nonzero reward in deferred mode")
            self.mode_table=table
        else:_require(table is self.mode_table,"mode table identity changed")


@dataclass(frozen=True,slots=True)
class DispatchReceipt:
    steps: int
    expected_original: int
    original_calls_observed: int
    submitted_calls: int
    deferred_emissions: int
    fused_integrations: int
    complete_submission: bool
    attempted_native_calls: int
    unknown_native_calls: int
    poisoned: bool
    public_validation_passed: bool=False


class _Chunk:
    def __init__(self,n,e,modes,static,checks):
        check_domain(n,e,len(modes))
        _require(all(type(x) is int and x in (1,2) for x in modes),"competitive mode domain")
        self.n=n;self.e=e;self.modes=tuple(modes);self.plan=plan_chunk(self.modes)
        self.static=static;self.checks=checks
        self.nt={"threads":[n,1,1],"group_size":[min(n,128),1,1]}
        self.et={"threads":[e,1,1],"group_size":[min(e,256),1,1]}
        self.expected_original=3*len(modes)+self.modes.count(2)+1
        self.logical=0;self.attempted=0;self.submitted=0;self.deferred=0;self.fused=0
        self.t=0;self.phase="integrate";self.current=None;self.first=None
        self.emit_args=None;self.pending=None;self.first_edge=None

    def receipt(self,complete=False,poisoned=False):
        return DispatchReceipt(len(self.modes),self.expected_original,self.logical,self.submitted,
                               self.deferred,self.fused,complete,self.attempted,self.attempted-self.submitted,poisoned)

    def advance(self):
        self.t+=1;self.phase="finish" if self.t==len(self.modes) else "integrate"


class DeferredDispatchAdapter:
    """Only this candidate instance holds this adapter and compiled library."""
    def __init__(self,native_library):
        self._native=native_library;self._lock=Lock();self._chunk=None;self._owner_thread=None
        self._poisoned=False

    def begin(self,n,e,modes,static,checks):
        _require(self._lock.acquire(blocking=False),"concurrent or reentrant chunk")
        try:
            _require(self._chunk is None and not self._poisoned,"stale or poisoned circuit; prepare a fresh circuit")
            self._chunk=_Chunk(n,e,modes,static,checks)
            self._owner_thread=get_ident()
        except BaseException:
            self._lock.release();raise

    @property
    def poisoned(self):return self._poisoned

    def poison(self):
        # Monotone, never reset. A native exception may follow an enqueue;
        # even a zero-acknowledged-call failure is not reusable.
        self._poisoned=True

    def _active(self,*,allow_poisoned=False):
        _require(self._chunk is not None and self._owner_thread==get_ident(),"no active private chunk on this thread")
        _require(allow_poisoned or not self._poisoned,"poisoned circuit; prepare a fresh circuit")
        return self._chunk

    def close(self):
        self._active(allow_poisoned=True)
        # Drop every deferred tensor/view/slot reference before unlock;
        # a failed chunk can never leak pending work into a restored chunk.
        self._chunk=None;self._owner_thread=None
        self._lock.release()

    def _call(self,x,name,args,kwargs):
        # A failing native call may have enqueued before raising. Count
        # attempts separately, never include an ambiguous failure among
        # acknowledged returns, and poison on the parent boundary.
        x.attempted+=1
        value=getattr(self._native,name)(*args,**kwargs)
        x.submitted+=1
        return value

    def _entry(self,phase,args,kwargs,length,geometry):
        x=self._active()
        _require(x.phase==phase and len(args)==length and kwargs==geometry,"unexpected "+phase+" ABI/order")
        x.logical+=1
        return x

    def integrate_step(self,*args,**kwargs):
        x=self._active();x=self._entry("integrate",args,kwargs,15,x.nt)
        _require(args[2] is x.static.parameters and args[9] is x.static.constants
                 and args[14] is x.static.parameter_ids,"integrate static buffers")
        x.checks.step(args[10],x.t)
        if x.first is None:x.first=args
        else:_require(_same(args[:10]+args[11:],x.first[:10]+x.first[11:]),"integrate private buffers changed")
        x.current=args
        prior=x.plan[x.t]["prior_fused"]
        if prior:
            p=x.pending
            _require(p is not None and x.checks.mode_table is not None and x.modes[x.t-1]==1,
                     "missing verified prior mode1 emission")
            _require(_same((p[0],*p[7:11]),(args[5],args[3],args[4],args[7],args[8])),
                     "prior emission common buffers changed")
            _require(_same(p[2:7],x.static.projection),"prior projection layout identity changed")
            bound=args+p[1:7]+(x.checks.mode_table,)
            _require(len(bound)==22,"fused Metal buffer count")
            result=self._call(x,"integrate_step_with_prior_emit",bound,kwargs)
            x.pending=None;x.fused+=1
        else:
            _require(x.pending is None,"unexpected pending emission")
            result=self._call(x,"integrate_step",args,kwargs)
        x.phase="emit";return result

    def emit_project(self,*args,**kwargs):
        x=self._active();x=self._entry("emit",args,kwargs,12,x.nt);a=x.current
        _require(_same(args[2:7],x.static.projection),"projection static layout identity changed")
        _require(_same((args[0],*args[7:12]),(a[5],a[3],a[4],a[7],a[8],a[10])),
                 "emit common buffer identity changed")
        _require(x.pending is None,"overlapping deferred emission")
        x.emit_args=args
        if x.plan[x.t]["emit_immediate"]:
            result=self._call(x,"emit_project",args,kwargs)
        else:
            _require(x.modes[x.t]==1 and x.t+1<len(x.modes),"invalid deferred final or rewarded emission")
            x.pending=args;x.deferred+=1;result=None
        x.phase="edge";return result

    def update_edge(self,*args,**kwargs):
        x=self._active();x=self._entry("edge",args,kwargs,15,x.et);a=x.current;p=x.emit_args
        _require(_same((args[0],args[1],args[3],args[4],args[11],args[12],args[13]),
                       (a[5],a[11],a[13],p[1],a[8],a[9],a[10])),
                 "edge common buffer identity changed")
        _require(_same(args[6:9],(x.static.original,x.static.packed,x.static.target_base)),
                 "edge static buffers changed")
        if x.first_edge is None:x.first_edge=args
        else:_require(_same(args[:13]+args[14:],x.first_edge[:13]+x.first_edge[14:]),
                       "edge private buffers changed")
        x.checks.modes(args[14],args[9],x.modes)
        result=self._call(x,"update_edge",args,kwargs)
        if x.modes[x.t]==2:x.phase="budget"
        else:x.advance()
        return result

    def apply_budget(self,*args,**kwargs):
        x=self._active();x=self._entry("budget",args,kwargs,11,x.nt);a=x.current;p=x.emit_args
        _require(x.modes[x.t]==2 and x.pending is None,"budget after deferred mode")
        _require(_same(args,(p[1],x.static.original,x.static.inhibitory,x.static.target,
                             x.static.budget_ptr,x.static.budget_rows,x.first_edge[9],a[7],a[8],a[9],a[10])),
                 "budget buffer identity changed")
        result=self._call(x,"apply_budget",args,kwargs);x.advance();return result

    def finish_post_history(self,*args,**kwargs):
        x=self._active();x=self._entry("finish",args,kwargs,6,x.nt);a=x.current
        _require(x.t==len(x.modes) and x.pending is None and x.plan[-1]["emit_immediate"]
                 and x.checks.mode_table is not None and x.deferred==x.fused,"incomplete last-step flush")
        _require(_same(args,(a[5],a[11],a[12],a[7],a[8],a[9])),"finish buffer identity changed")
        result=self._call(x,"finish_post_history",args,kwargs);x.phase="done"
        _require(x.logical==x.expected_original and x.submitted==x.expected_original-x.deferred and x.attempted==x.submitted,
                 "actual dispatch counter mismatch")
        return result

    def receipt(self,*,require_complete=False):
        x=self._active(allow_poisoned=not require_complete)
        if require_complete:
            _require(x.phase=="done" and x.pending is None and x.deferred==x.fused
                     and x.logical==x.expected_original and x.submitted==x.expected_original-x.deferred and x.attempted==x.submitted,
                     "parent returned before complete submission")
        return x.receipt(complete=require_complete,poisoned=self._poisoned)


def run_checked_parent_chunk(owner,adapter,n,e,modes,static,checks,parent_call):
    """Run original parent private method, retain return unchanged, always reset.

    Parent counts its original logical dispatch calls. Expose accepted
    actual native submits separately and correct only the candidate
    instance's counter after checking the original expected values.
    """
    adapter.begin(n,e,modes,static,checks)
    try:
        old_steps=owner.native_steps;old_chunks=owner.native_chunk_calls
        try:
            result=parent_call()
            r=adapter.receipt(require_complete=True)
            _require(owner.last_native_dispatches==r.expected_original
                     and owner.native_steps==old_steps+len(modes) and owner.native_chunk_calls==old_chunks+1,
                     "original parent accounting drift")
        except BaseException:
            adapter.poison()
            r=adapter.receipt()
            owner.native_steps=old_steps;owner.native_chunk_calls=old_chunks
            owner.last_native_dispatches=r.submitted_calls
            owner.last_deferred_submission=r
            raise
        else:
            owner.last_native_dispatches=r.submitted_calls
            owner.last_deferred_submission=r
            return result
    finally:
        adapter.close()


def run_checked_public_simulation(owner,adapter,public_lock,parent_simulate):
    """Original public validation must finish before exposing any checkpoint.

    On a native/outer failure permanently poison the instance. Only a
    freshly constructed circuit from an independently verified last-good
    checkpoint (or fresh state) may be used afterwards; never retry
    a potentially mutated input/instance from a failed attempt.
    """
    _require(public_lock.acquire(blocking=False),"concurrent public simulation")
    try:
        _require(not adapter.poisoned,"poisoned circuit; prepare a fresh circuit")
        owner.last_deferred_submission=None
        owner.last_native_dispatches=0
        try:
            result=parent_simulate()
            r=owner.last_deferred_submission
            _require(isinstance(r,DispatchReceipt) and r.complete_submission
                     and not r.poisoned and r.unknown_native_calls==0 and not adapter.poisoned,
                     "public return without complete native submission receipt")
        except BaseException:
            adapter.poison()
            r=owner.last_deferred_submission
            if isinstance(r,DispatchReceipt):
                owner.last_deferred_submission=replace(r,poisoned=True,public_validation_passed=False)
            raise
        owner.last_deferred_submission=replace(r,public_validation_passed=True)
        return result
    finally:
        public_lock.release()
