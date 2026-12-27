"""Bounded actual CPU eager fixed/competitive probe for stable mask compaction.

Only actual Torch execution can supply engine timings. No new default,
accelerator or paid resources. Source-pinned original prepared classes,
unchanged FP32 dynamics and learning, full trace and restored state.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from pathlib import Path
import json
import os
import platform
import statistics
import time
from contextlib import contextmanager
from hashlib import sha1,sha256
from tempfile import TemporaryDirectory

import torch

from core.adaptive_dynamics import AdExParameters
from core.brain_state import BrainStateManager,BrainStateSnapshot
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration,HeterogeneousCircuitState,HeterogeneousCircuitTrace,
    simulate_heterogeneous_circuit,
)
from core.sparse_connectivity import SparseConnectivity
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit,PreparedLearningCircuit
from scripts import active_mask_compaction_cpu as candidate

SEED=20261223
N=1024
STEPS=16
CHUNK=8
PAIRS=5
SOFT_SECONDS=22.
TRACE=("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA")
MODES=(("fixed","sparse"),("fixed","stress"),("competitive","sparse"),("competitive","stress"))


def raw_equal(a,b):
    return (torch.is_tensor(a) and torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype
            and a.device==b.device and torch.equal(a.detach().contiguous().view(torch.uint8),
                                                  b.detach().contiguous().view(torch.uint8)))


def tree_equal(a,b):
    if torch.is_tensor(a) or torch.is_tensor(b):return raw_equal(a,b)
    if type(a) is not type(b):return False
    if type(a) is dict:return a.keys()==b.keys() and all(tree_equal(a[k],b[k]) for k in a)
    if type(a) in (list,tuple):return len(a)==len(b) and all(tree_equal(x,y) for x,y in zip(a,b))
    return a==b


def exact(a,b,cfg):
    if not all(raw_equal(getattr(a,k),getattr(b,k)) for k in TRACE):
        raise AssertionError("actual raw trace differs: "+str([k for k in TRACE if not raw_equal(getattr(a,k),getattr(b,k))]))
    if not tree_equal(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg)):
        raise AssertionError("actual raw state sections differ")


@contextmanager
def controlled_cpu():
    old=(torch.get_num_threads(),torch.are_deterministic_algorithms_enabled(),
         torch.is_deterministic_algorithms_warn_only_enabled())
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True,warn_only=False)
    try:yield
    finally:
        torch.use_deterministic_algorithms(old[1],warn_only=old[2]);torch.set_num_threads(old[0])


def fixture(n,rule,regime,*,batch=1,dtype=torch.float32):
    if not 8<=n<=N:raise ValueError("bounded actual fixture")
    rng=torch.Generator(device="cpu").manual_seed(SEED+n)
    e=16*n
    pre=torch.randint(n,(e,),generator=rng);post=torch.randint(n,(e,),generator=rng)
    w=torch.full((e,),.25,dtype=dtype);inh=pre.remainder(5).eq(0)
    g=SparseConnectivity(pre,post,w,inh,n,n)
    neurons=HeterogeneousAdExConfiguration(tuple(f"mask:{i}" for i in range(n)),
        tuple(AdExParameters(capacitance_pF=100.+25.*(i%5),leak_conductance_nS=5.+i%5) for i in range(n)))
    cfg=HeterogeneousCircuitConfiguration(neurons,g,tuple(1+i%4 for i in range(e)),.2,substeps=2)
    drive=torch.full((STEPS,batch,n),50.,dtype=dtype)
    if regime=="stress":
        driven=torch.rand(n,generator=rng)<.2;drive[:,:,driven]=900.
        for t in range(0,STEPS,3):drive[t,:,(t//3)%3::3]=100000.
    elif regime=="sparse":
        for t in range(0,STEPS,3):drive[t,:,(t//3)%101::101]=100000.
    else:raise ValueError("unknown fixed activity regime")
    reward=None
    if rule=="competitive":
        incoming=torch.zeros(n,dtype=dtype).scatter_add_(0,post,torch.where(inh,0.,w))
        cfg=replace(cfg,plasticity_parameters=ThreeFactorSTDPParameters(a_plus=.03,a_minus=.02,tau_eligibility_ms=20.,weight_max=1.),
                    excitatory_budget_nS=float(incoming.max()))
        reward=torch.zeros((STEPS,batch),dtype=dtype)
        reward[5::8]=1.;reward[13::16]=-1.
        if batch>1:reward[:,1::2]*=-1.
    elif rule!="fixed":raise ValueError("unknown actual learning mode")
    return cfg,drive,reward


def prepare(config,mask):
    if config.plasticity_parameters is None:
        return candidate.StableMaskFixedCircuit(config) if mask else PreparedFixedCircuit(
            config,projection_mode="fused_active_csr",dynamics_mode="eager")
    return candidate.StableMaskLearningCircuit(config) if mask else PreparedLearningCircuit(
        config,projection_mode="fused_active_csr",dynamics_mode="eager",learning_mode="eager",
        validation_mode="reference",skip_zero_reward=True,flat_history=False)


def run_one(c,drive,signal,initial=None):
    return c.simulate(drive,initial_state=initial,**({} if signal is None else {"modulator":signal}))


def join(a,b):
    return HeterogeneousCircuitTrace(*(torch.cat((getattr(a,k),getattr(b,k)),dim=0) for k in TRACE),b.final_state)


def full(c,drive,signal):
    a=run_one(c,drive[:CHUNK],None if signal is None else signal[:CHUNK])
    b=run_one(c,drive[CHUNK:],None if signal is None else signal[CHUNK:],a.final_state)
    return join(a,b)


def actual_disk_continue(c,cfg,drive,signal,*,split=CHUNK):
    first=run_one(c,drive[:split],None if signal is None else signal[:split])
    sections=first.final_state.to_sections(cfg)
    with TemporaryDirectory(prefix="adelie-stable-mask-cpu-") as d:
        manager=BrainStateManager(Path(d))
        manifest=manager.save(BrainStateSnapshot(sections=sections,logical_step=split,
             model_version="stable-mask-cpu-proof-v1",metadata={"scope":"actual_reference"}))
        if manifest.payload_bytes<=0 or manager.verify().payload_sha256!=manifest.payload_sha256:
            raise AssertionError("actual checkpoint payload verification failed")
        snap=manager.load(map_location="cpu")
        if (snap.logical_step!=split or snap.model_version!="stable-mask-cpu-proof-v1"
                or snap.metadata!={"scope":"actual_reference"}):
            raise AssertionError("actual checkpoint envelope differs")
        restored=HeterogeneousCircuitState.from_sections(dict(snap.sections),cfg,expected_logical_step=split)
    if not tree_equal(restored.to_sections(cfg),sections):raise AssertionError("checkpoint decoded bits differ")
    second=run_one(c,drive[split:],None if signal is None else signal[split:],restored)
    return join(first,second),first.final_state


def observed(cfg,trace):
    spikes=int(trace.spikes.count_nonzero())
    events=int(trace.spikes.index_select(2,cfg.connectivity.pre_indices).count_nonzero())
    potential=trace.spikes.shape[0]*trace.spikes.shape[1]*cfg.connectivity.edge_count
    st=trace.final_state.plasticity
    changed=None if st is None else int((st.weights_nS!=cfg.connectivity.weights_nS).count_nonzero())
    return {"spikes":spikes,"outgoing_events":events,"dense_edge_visits":potential,
      "outgoing_event_fraction":events/potential if potential else 0.,
      "changed_batch_edges_numeric":changed,"E_current_nonzero":bool((trace.excitatory_current_pA!=0).any()),
      "I_current_nonzero":bool((trace.inhibitory_current_pA!=0).any())}


def profile(fn):
    # Actual operator counts/self times only, separate from paired timing.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:result=fn()
    events={x.key:x for x in p.key_averages()}
    keys=("aten::sort","aten::repeat_interleave","aten::nonzero","aten::index_select",
          "aten::index_add_","aten::item","aten::_local_scalar_dense")
    return result,{key:{"calls":events[key].count,"self_cpu_us":events[key].self_cpu_time_total}
                    if key in events else {"calls":0,"self_cpu_us":0.} for key in keys}


def timed(fn):
    t=time.perf_counter_ns();out=fn();return out,(time.perf_counter_ns()-t)/1e6


def tensor_digest(value):
    x=value.detach().contiguous().numpy()
    return sha256((str(x.dtype)+"\0"+str(tuple(x.shape))+"\0").encode()+x.tobytes()).hexdigest()


def measure_case(rule,regime,index,deadline,row):
    cfg,drive,signal=fixture(N,rule,regime)
    g=cfg.connectivity
    row["input_tensor_sha256"]={key:tensor_digest(value) for key,value in
        (("pre",g.pre_indices),("post",g.post_indices),("weight",g.weights_nS),("inhibitory",g.is_inhibitory),
         ("delay",torch.tensor(cfg.delay_steps,dtype=torch.int64)),("drive",drive),("reward",signal)) if value is not None}
    row.update({"neurons":N,"edges":cfg.connectivity.edge_count,"steps":STEPS,"chunk":CHUNK,"batch":1,
                "status":"budget_incomplete","qualified":False,"raw_pairs":[]})
    a,prep_a=timed(lambda:prepare(cfg,False));b,prep_b=timed(lambda:prepare(cfg,True))
    row["preparation_ms"]={"csr":prep_a,"mask":prep_b}
    ref=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
    aa=full(a,drive,signal);bb=full(b,drive,signal)
    exact(aa,bb,cfg);exact(ref,aa,cfg)
    counts=observed(cfg,ref)
    if not counts["spikes"] or not counts["E_current_nonzero"] or not counts["I_current_nonzero"]:
        raise AssertionError("actual timing case lacked real activity/ E and I")
    # Stress competitive is the primary learning case and must have real
    # changed weights; sparse is diagnostic and reports any absent changes.
    if rule=="competitive" and regime=="stress" and not counts["changed_batch_edges_numeric"]:
        raise AssertionError("stress competitive actual learning vacuous")
    # Both actual checkpoint manager restore paths, outside timing.
    ax,_=actual_disk_continue(a,cfg,drive,signal);bx,_=actual_disk_continue(b,cfg,drive,signal)
    exact(ref,ax,cfg);exact(ax,bx,cfg)
    row.update({"actual_activity":counts,
        "actual_trace_state_restore_bitwise":True,
        "extra_guard_bytes":b._mask_index_guard.numel()*b._mask_index_guard.element_size()})
    if rule=="fixed" and regime=="stress":
        ap,p1=profile(lambda:full(a,drive,signal));bp,p2=profile(lambda:full(b,drive,signal))
        exact(ap,bp,cfg);exact(ref,ap,cfg)
        if p1["aten::sort"]["calls"]<=0 or p2["aten::sort"]["calls"]!=0:
            raise AssertionError("actual fused active sort opportunity not established")
        row["separate_actual_CPU_operator_profile"]={"csr":p1,"mask":p2,
            "scope":"operator calls/self CPU times during a separately profiled entire fixed stress run, not wall timing"}
    for i in range(PAIRS):
        if time.monotonic()>=deadline:break
        order="AB" if (i+index)%2==0 else "BA"
        sample={"order":order};row["raw_pairs"].append(sample)
        def measure_one(runtime,label):
            start=time.perf_counter_ns()
            try:result=full(runtime,drive,signal)
            except Exception:
                sample[label+"_failed_elapsed_ms"]=(time.perf_counter_ns()-start)/1e6
                raise
            sample[label+"_ms"]=(time.perf_counter_ns()-start)/1e6
            return result
        if order=="AB":x=measure_one(a,"csr");y=measure_one(b,"mask")
        else:y=measure_one(b,"mask");x=measure_one(a,"csr")
        sample["ratio"]=sample["csr_ms"]/sample["mask_ms"]
        exact(x,y,cfg);exact(ref,x,cfg)
        sample["actual_bitwise_parity"]=True
    row["qualified"]=False
    if len(row["raw_pairs"])==PAIRS:
        pairs=row["raw_pairs"];am=statistics.median(x["csr_ms"] for x in pairs);bm=statistics.median(x["mask_ms"] for x in pairs)
        ratio=am/bm;pr=statistics.median(x["ratio"] for x in pairs);wins=sum(x["ratio"]>1 for x in pairs)
        row.update({"status":"complete","csr_median_ms":am,"mask_median_ms":bm,"median_ratio":ratio,
                    "paired_median_ratio":pr,"faster_pairs":wins,"qualified":ratio>=1.05 and pr>=1.05 and wins>=4})
    return row


def screen():
    start=time.monotonic();deadline=start+SOFT_SECONDS
    candidate.verify_sources();rows=[]
    with controlled_cpu():
        for i,(rule,regime) in enumerate(MODES):
            if time.monotonic()>=deadline:rows.append({"rule":rule,"regime":regime,"status":"budget_not_run","qualified":False});continue
            row={"rule":rule,"regime":regime}
            try:measure_case(rule,regime,i,deadline,row)
            except Exception as exc:
                row.update({"status":"failure","qualified":False,"error_type":type(exc).__name__,"error":str(exc)})
            rows.append(row)
    complete=all(r["status"]=="complete" for r in rows)
    failed=sum(r["status"]=="failure" for r in rows)
    def blob(path):
        data=Path(path).read_bytes();return sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    return {"scope":"actual CPU eager prepared fixed/competitive full trace and state boundary on this tiny workload; not MPS/CUDA/model performance",
        "python":platform.python_version(),"torch":str(torch.__version__),"platform":platform.platform(),
        "device":"cpu","torch_threads_during_run":1,"strict_deterministic_algorithms":True,
        "reported_checkout_commit":os.environ.get("GITHUB_SHA"),"reported_run_id":os.environ.get("GITHUB_RUN_ID"),
        "source_blobs":candidate.SOURCE_BLOBS,"candidate_runtime_blob":blob(candidate.__file__),"runner_blob":blob(__file__),
        "seed":SEED,"predeclared_primary":"stress fixed and competitive separately; no default selection",
        "complete":complete,"failed_cases":failed,"elapsed_seconds":time.monotonic()-start,"rows":rows,
        "status":"failed_correctness_no_qualification" if failed else
             "complete_no_default_promotion" if complete else "budget_incomplete_no_qualification"}


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);args=p.parse_args()
    r=screen();args.output.write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
    if r["failed_cases"]:raise SystemExit(1)

if __name__=="__main__":main()
