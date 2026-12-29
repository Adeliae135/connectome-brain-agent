"""One-shot own-cloud CPU experiment, candidate only, no default promotion."""
from __future__ import annotations
from collections import Counter
import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import shutil
import time
import weakref
from evaluation.prepared_delay_max_cache_chunk_plan import (
    N,E,PREFIX,H,W,R,ROWS,ARMS,PHASES,MAIN,SCHEMA,INTERNAL,MAX_RSS,TOTAL,PINS,
    ENV_LOCK,STORAGE,REWARD_POS,REWARD_VAL,boundaries,row_steps,order,phase_order,
    distribution,require,verify_pins,new_hashes,
)
from evaluation.prepared_delay_max_cache_chunk_receipt import validate,configuration
ROOT=Path(__file__).resolve().parents[1]
verify_pins(ROOT)
from evaluation import prepared_delay_max_cache_measurement as old
import torch
o=old.original

class Budget:
    def __init__(self):
        self.begin=time.monotonic_ns(); self.steps=0
    def elapsed(self):return time.monotonic_ns()-self.begin
    def peak(self):return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    def check(self):
        require(self.elapsed()<INTERNAL*10**9,"internal wall deadline")
        require(0<self.peak()<=MAX_RSS,"sampled peak RSS cap")
    def count_steps(self,n):
        self.check()
        require(type(n) is int and n>0,"invalid simulated steps")
        self.steps+=n
        require(self.steps<=TOTAL,"simulation work exceeds cap")

def workload(clock,reg):
    base,all_drive,reward,cap=o.learning_workload(N,PREFIX+H,torch.device("cpu"),edges_per_neuron=16)
    cfg,all_signal=o.condition(base,reward,cap,"competitive")
    if reg=="sparse":
        all_drive=torch.full_like(all_drive,50.)
        for i in range(0,len(all_drive),3):all_drive[i,0,(i//3)%101::101]=100000.
    else:require(reg=="stress","regime")
    g=cfg.connectivity
    require(all_drive.shape==(PREFIX+H,1,N) and all_signal.shape==(PREFIX+H,1)
            and g.edge_count==E and g.n_pre==g.n_post==N and cfg.dt_ms==.2 and cfg.substeps==2
            and cfg.max_delay==4 and g.device.type==all_drive.device.type==all_signal.device.type=="cpu"
            and g.dtype==all_drive.dtype==all_signal.dtype==torch.float32,"workload metadata")
    require(torch.all(g.weights_nS==.25).item() and torch.equal(g.is_inhibitory,g.pre_indices.remainder(5).eq(0))
            and cfg.delay_steps==tuple(1+i%4 for i in range(E)),"graph generator")
    degree=max(Counter(g.post_indices[~g.is_inhibitory].tolist()).values())
    require(cfg.excitatory_budget_nS==.25*degree,"independent budget")
    positions=[i for i in range(PREFIX,PREFIX+H) if float(all_signal[i,0])!=0]
    values=[float(all_signal[i,0]) for i in positions]
    expected_reward=[0.]* (PREFIX+H);expected_reward[5]=1.
    for i,v in zip(REWARD_POS,REWARD_VAL,strict=True):expected_reward[i]=float(v)
    require(positions==REWARD_POS and values==REWARD_VAL and all_signal[:,0].tolist()==expected_reward,
            "reward waveform")
    drive,signal=all_drive[PREFIX:],all_signal[PREFIX:]
    first=o._ref(clock,cfg,all_drive[:PREFIX],all_signal[:PREFIX])
    checkpoint=first.final_state.to_sections(cfg)
    def pins():
        return {"configuration_fingerprint":cfg.fingerprint(),"full_stimulus_sha256":o._digest(all_drive),
                "full_reward_sha256":o._digest(all_signal),"timed_stimulus_sha256":o._digest(drive),
                "timed_reward_sha256":o._digest(signal),"start_checkpoint_sha256":o._digest(checkpoint)}
    snapshot=pins()
    initial=o._restore(checkpoint,cfg,PREFIX)
    ref=o._ref(clock,cfg,drive,signal,initial)
    o._preserve(initial,checkpoint,cfg)
    return cfg,drive,signal,checkpoint,ref,pins,snapshot,degree

def guard(c,cfg,arm,desc,graph_hash):
    old._validate_binding(c,cfg,arm,desc)
    require(o._storage(c)==STORAGE and o._digest(old._graphs(c))==graph_hash,"retained storage/graph guard")

def prepared(clock,cfg,arm):
    c,desc,elapsed=old._prepare(clock,cfg,arm,timed=False)
    require(elapsed is None,"unexpected timed preparation")
    return c,desc

def parity(clock,cfg,drive,signal,start,ref,circuits,c):
    whole={}
    for a in ARMS:
        init=o._restore(start,cfg,PREFIX)
        whole[a]=o._simulate(clock,circuits[a][0],drive,signal,init)
        o._preserve(init,start,cfg)
        o._check_trace(whole[a],ref,cfg,exact=False)
    o._check_trace(whole[ARMS[0]],whole[ARMS[1]],cfg,exact=True)
    whole0=whole[ARMS[0]]
    final=whole0.final_state.to_sections(cfg)
    states={a:o._restore(start,cfg,PREFIX) for a in ARMS}; hashes={}; middle=None
    for begin in range(0,H,c):
        end=begin+c;snapshots={}
        for a in ARMS:
            prev=states[a];snap=prev.to_sections(cfg)
            require(prev.neuron.logical_step==PREFIX+begin,"split input step")
            out=o._simulate(clock,circuits[a][0],drive[begin:end],signal[begin:end],prev)
            o._preserve(prev,snap,cfg)
            for f in o.FIELDS:o._compare(getattr(out,f),getattr(whole[a],f)[begin:end],exact=True)
            states[a]=out.final_state
            require(states[a].neuron.logical_step==PREFIX+end,"split output step")
            snapshots[a]=states[a].to_sections(cfg)
        o._compare(snapshots[ARMS[0]],snapshots[ARMS[1]],exact=True)
        hashes[str(PREFIX+end)]=o._digest(snapshots[ARMS[0]])
        if end==32:
            middle=snapshots
            states={a:o._restore(snapshots[ARMS[1-i]],cfg,PREFIX+end) for i,a in enumerate(ARMS)}
    for a in ARMS:o._preserve(states[a],final,cfg)
    require(middle is not None and all(o._digest(middle[a])==hashes[str(PREFIX+32)] for a in ARMS),
            "cross-restore source checkpoint changed")
    initial=o._restore(start,cfg,PREFIX).plasticity;p=whole0.final_state.plasticity
    require(initial is not None and p is not None,"plasticity absent")
    mask=cfg.connectivity.is_inhibitory
    o._compare(p.weights_nS[:,mask],initial.weights_nS[:,mask],exact=True)
    act={"emitted_spikes":int(whole0.spikes.sum()),"changed_edges":int((p.weights_nS!=initial.weights_nS).count_nonzero()),
         "arrival_nonzero":int(p.arrival_trace.count_nonzero()),"post_nonzero":int(p.post_trace.count_nonzero()),
         "eligibility_nonzero":int(p.eligibility.count_nonzero())}
    require(all(v>0 for v in act.values()),"nonvacuity")
    require(whole0.spikes.numel()==N*H and sum(getattr(whole0,f).numel() for f in o.FIELDS if f!="spikes")==4*N*H,
            "trace denominators")
    return final,hashes,act

def diagnostic(clock,cfg,drive,signal,start,arm,c,expected,graph_hash):
    circ,desc=prepared(clock,cfg,arm);ref=weakref.ref(circ)
    guard(circ,cfg,arm,desc,graph_hash)
    state=o._restore(start,cfg,PREFIX);scan=[];hits=[];maxima=[];hashes={}
    for begin in range(0,H,c):
        end=begin+c;snap=state.to_sections(cfg)
        with old._config_scan_probe(circ,arm,desc) as ret:
            out=o._simulate(clock,circ,drive[begin:end],signal[begin:end],state)
        o._preserve(state,snap,cfg);state=out.final_state
        require(state.neuron.logical_step==PREFIX+end,"diagnostic step")
        scan.append(ret["scans"]);hits.append(ret["hits"]);maxima.extend(ret["maxima"])
        hashes[str(PREFIX+end)]=o._digest(state.to_sections(cfg))
    require(hashes==expected and scan==[6 if arm==ARMS[0] else 0]*(H//c)
            and hits==[0 if arm==ARMS[0] else 6]*(H//c) and maxima==[4]*(6*(H//c)),
            "diagnostic parity")
    guard(circ,cfg,arm,desc,graph_hash)
    del circ,desc
    gc.collect();require(ref() is None,"diagnostic circuit not released")
    old._unpatched();clock.check()
    return {"scans":scan,"hits":hits,"maxima":maxima,"entries":sum(scan)*E,
            "boundary_hashes":hashes,"graph_unchanged":True}

def stream(clock,circ,drive,signal,start,c):
    def call(x,*,initial_state=None,modulator=None):
        clock.check()
        out=circ.simulate(x,initial_state=start if initial_state is None else initial_state,modulator=modulator)
        clock.check()
        return out
    return o._stream(call,drive,signal,c)

def sample(clock,cfg,drive,signal,start,final,arm,c,phase,circuits,graph_hash):
    if phase=="warmed":
        circ,desc=circuits[arm];s=o._restore(start,cfg,PREFIX)
        old._unpatched(circ,arm,desc);clock.count_steps(H)
        t0=time.perf_counter_ns();got=stream(clock,circ,drive,signal,s,c);t1=time.perf_counter_ns()
        result={"stream_ns":t1-t0,"total_ns":t1-t0}
    else:
        cls=old.PreparedLearningCircuit if arm==ARMS[0] else old.cache.DelayMaxCacheLearningCPU
        old._unpatched();clock.count_steps(H)
        t0=time.perf_counter_ns()
        circ=cls(cfg,projection_mode=old.MODE,dynamics_mode="eager",learning_mode="eager",
                 validation_mode="reference",skip_zero_reward=True,recheck_configuration=False,flat_history=False)
        t1=time.perf_counter_ns()
        s=o.HeterogeneousCircuitState.from_sections(start,cfg,expected_logical_step=PREFIX)
        t2=time.perf_counter_ns()
        got=stream(clock,circ,drive,signal,s,c);t3=time.perf_counter_ns()
        result={"prep_ns":t1-t0,"restore_ns":t2-t1,"stream_ns":t3-t2,"total_ns":t3-t0}
        desc=type(circ._config).__dict__.get("max_delay")
    require(all(type(v) is int and v>0 for v in result.values()),"elapsed invalid")
    clock.check()
    o._preserve(got,final,cfg);o._preserve(s,start,cfg)
    guard(circ,cfg,arm,desc,graph_hash)
    if phase=="fresh":
        ref=weakref.ref(circ);del circ,desc,s,got;gc.collect()
        require(ref() is None,"fresh circuit not released")
    clock.check();return result

def case(clock,index,reg,c):
    begin=clock.steps
    cfg,drive,signal,start,ref,pins,snapshot,degree=workload(clock,reg)
    circuits={a:prepared(clock,cfg,a) for a in order(index,"warmed",W)[0]}
    graph_hash=o._digest(old._graphs(circuits[ARMS[0]][0]))
    for a in ARMS:guard(circuits[a][0],cfg,a,circuits[a][1],graph_hash)
    final,hashes,act=parity(clock,cfg,drive,signal,start,ref,circuits,c)
    del ref
    diagnostics={a:diagnostic(clock,cfg,drive,signal,start,a,c,hashes,graph_hash) for a in ARMS}
    act.update({"incoming_max":degree,"budget_nS":cfg.excitatory_budget_nS,
                "reward_indices":REWARD_POS,"reward_values":REWARD_VAL})
    timing={}
    for phase in phase_order(index):
        t={"warmup_order":order(index,phase,W),"retained_order":order(index,phase,R)}
        for block,key in (("warmups","warmup_order"),("retained","retained_order")):
            t[block]={a:[] for a in ARMS}
            for pair in t[key]:
                for a in pair:t[block][a].append(sample(clock,cfg,drive,signal,start,final,a,c,phase,circuits,graph_hash))
        t["distribution"]=distribution(*[[x["total_ns"] for x in t["retained"][a]] for a in ARMS])
        timing[phase]=t
    require(pins()==snapshot and clock.steps-begin==row_steps(),"frozen inputs or steps changed")
    for a in ARMS:guard(circuits[a][0],cfg,a,circuits[a][1],graph_hash)
    return {"regime":reg,"chunk":c,"steps":row_steps(),"input_pins":snapshot,"graph_digest":graph_hash,
            "storage":{a:o._storage(circuits[a][0]) for a in ARMS},
            "parity":{"full_exact":True,"reference_tolerances":True,"cross_restore":True,
                      "inhibitory_unchanged":True,"every_sample_final_and_start_checkpoint_exact":True,"boundary_hashes":hashes,
                      "activity":act,"spikes_compared":N*H,"analogs_compared":4*N*H},
            "diagnostics":diagnostics,"phase_order":phase_order(index),"timing":timing}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--environment-lock",type=Path,required=True);p=parser.parse_args()
    require(not p.output.exists(),"output exists")
    require(hashlib.sha256(p.environment_lock.read_bytes()).hexdigest()==ENV_LOCK,"environment lock differs")
    require(shutil.disk_usage(p.output.parent).free>=1024**3,"disk")
    avail=next(int(l.split()[1])*1024 for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
    require(avail>=4*1024**3,"memory")
    torch.set_num_threads(1);torch.set_num_interop_threads(4)
    from evaluation.prepared_delay_max_cache_measurement_receipt import validate_runtime_metadata
    runtime=old._runtime();validate_runtime_metadata(runtime,"screen")
    require(runtime["torch_interop_threads"]==4,"interop")
    require(torch.get_default_dtype()==torch.float32,"dtype")
    expected=new_hashes(ROOT)
    clock=Budget();rows=[]
    for i,(reg,c) in enumerate(ROWS):
        rows.append(case(clock,i,reg,c));gc.collect();clock.check()
    require(clock.steps==TOTAL,"total steps")
    old._unpatched();verify_pins(ROOT);require(new_hashes(ROOT)==expected,"new source changed");clock.check()
    d={"schema":SCHEMA,"status":"completed","source_main":MAIN,"source_pins":PINS,
       "new_hashes":expected,"environment_lock_sha256":ENV_LOCK,"runtime":runtime,
       "configuration":configuration(),"elapsed_ns":clock.elapsed(),"peak_rss_bytes":clock.peak(),"rows":rows}
    raw=(json.dumps(d,indent=2,allow_nan=False)+"\n").encode()
    validate(raw,expected);clock.check()
    with p.output.open("xb") as f:f.write(raw)
    print("completed",len(rows),"rows",clock.steps,"outer steps")

if __name__=="__main__":main()
