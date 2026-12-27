"""Actual 4K-only qualification runner. No timing, no default, no 65K run.

This file is intentionally not executed on the local CPU. Import/--help
is safe without Torch; actual execution requires explicit precise MPS.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluation import metal_deferred_4k_qualification_plan as p

ROOT=Path(__file__).resolve().parents[1]


def _fresh_external_output(path,root=ROOT):
    # Compare canonical paths on every platform, including checkout root aliases.
    try:
        root=Path(root).resolve(strict=True)
    except (OSError,RuntimeError) as exc:
        raise RuntimeError("4K qualification refused: checkout root must be an existing directory") from exc
    p.require(root.is_dir(),"checkout root must be an existing directory")
    path=Path(path).resolve()
    p.require(path!=root and root not in path.parents,"output must be outside exact checkout")
    p.require(path.parent.is_dir() and not path.exists() and not path.with_name(path.name+".partial").exists(),
              "fresh external output path required")
    return path


def _publish(path,report):
    # The output was checked absent before the run. Only this process's
    # evidence is updated, never a repository file or raw checkpoint.
    temporary=path.with_name(path.name+".partial")
    with temporary.open("x",encoding="utf8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    os.replace(temporary,path)


def _explicit_environment():
    p.require(__debug__,"Python optimization disables original checks")
    p.require(os.environ.get("PYTORCH_MPS_FAST_MATH")=="0" and
              os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0","explicit precise MPS environment")
    p.require(os.environ.get("PYTHONDONTWRITEBYTECODE")=="1","clean checkout bytecode policy")


def _sysctl(key):
    try:
        return subprocess.run(["sysctl","-n",key],check=True,capture_output=True,text=True,timeout=5).stdout.strip()
    except (OSError,subprocess.SubprocessError):
        return None


class _Actual:
    def __init__(self,report,output):
        import torch
        from core.adaptive_dynamics import AdExState,ConductanceState
        from core.brain_state import BrainStateManager,BrainStateSnapshot
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState,simulate_heterogeneous_circuit
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload,condition
        from evaluation.heterogeneous_circuit_benchmark import _assert_sections
        from evaluation.compiled_dynamics_probe import threshold_inputs
        from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
        from evaluation.native_metal_deferred_zero_reward_emission import (
            NativeMetalDeferredZeroRewardCircuit,preflight_deferred_emission,
        )
        from evaluation.native_metal_streamed_drive import make_chunk
        from evaluation.native_metal_tiled_validation import cpu_sections,assert_exact_sections
        from evaluation.native_metal_vector_output import exact_signed

        self.t=torch;self.report=report;self.output=output
        p.require(torch.backends.mps.is_available(),"actual MPS unavailable")
        self.dev=torch.device("mps");torch.set_num_threads(2)
        self.AdExState=AdExState;self.ConductanceState=ConductanceState
        self.BrainStateManager=BrainStateManager;self.BrainStateSnapshot=BrainStateSnapshot
        self.State=HeterogeneousCircuitState;self.reference=simulate_heterogeneous_circuit
        self.PreparedLearningCircuit=PreparedLearningCircuit
        self.learning_workload=learning_workload;self.condition=condition;self.ref_sections=_assert_sections
        self.threshold_inputs=threshold_inputs;self.Baseline=NativeMetalContiguousBudgetCircuit
        self.Candidate=NativeMetalDeferredZeroRewardCircuit;self.preflight=preflight_deferred_emission
        self.make_chunk=make_chunk;self.cpu_sections=cpu_sections;self.exact_sections=assert_exact_sections
        self.exact_signed=exact_signed
        self.live_candidate=None
        report["actual_mps"]=True
        report["environment"]={"device":"mps","mps_available":True,"torch":str(torch.__version__),
           "platform":platform.platform(),"machine":platform.machine(),"python":sys.version.split()[0],
           "cpu_brand_observed":_sysctl("machdep.cpu.brand_string"),"hardware_memory_observed":_sysctl("hw.memsize"),
           "logical_cpu_observed":os.cpu_count(),"fast_math":os.environ["PYTORCH_MPS_FAST_MATH"],
           "fallback":os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]}

    def update(self):_publish(self.output,self.report)

    def admission(self,label):
        q=self.preflight(p.N);self.report[label]=q;self.update()
        if not p.check_preflight(q):raise _BlockedMemory(label)

    def make_circuit(self):
        cfg,drive,reward,budget=self.learning_workload(p.N,p.STEPS,self.dev)
        cfg,_=self.condition(cfg,reward,budget,"competitive")
        p.require(cfg.connectivity.n_pre==cfg.connectivity.n_post==p.N and
                  cfg.connectivity.edge_count==p.E and cfg.max_delay==4 and
                  cfg.connectivity.device.type=="mps" and cfg.connectivity.dtype==self.t.float32,
                  "original 4K graph/workload differs")
        self.report["config_fingerprint"]=cfg.fingerprint()
        return cfg,drive,reward

    def new_candidate(self,cfg,label,*,native_guard=False):
        try:c=self.Candidate(cfg,native_guard=native_guard)
        except RuntimeError as exc:
            if "unchanged native memory admission plus adapter reserve refused" in str(exc):
                # Last standalone probe was an observation, not the failed
                # constructor's private receipt. No unavailable values invented.
                self.report["construction_refusal"]={"stage":label,"error_type":type(exc).__name__}
                raise _BlockedMemory(label) from exc
            raise
        self.report[label]=c.construction_preflight
        p.require(p.check_preflight(c.construction_preflight),"constructor memory gate")
        self.live_candidate=c
        return c

    def tensor_exact(self,a,b):
        t=self.t
        p.require(a.shape==b.shape and a.dtype==b.dtype and t.equal(a,b),"exact tensor mismatch")
        if a.is_floating_point():p.require(t.equal(t.signbit(a),t.signbit(b)),"signed zero tensor mismatch")

    def tensor_digest(self,x):
        a=x.detach().cpu().contiguous().numpy()
        return sha256((str(a.dtype)+"\0"+str(tuple(a.shape))+"\0").encode()+a.tobytes()).hexdigest()

    def snapshot(self,state,cfg):
        return None if state is None else self.cpu_sections(state.to_sections(cfg))

    def restored_from_sections(self,sections,cfg,step):
        state=self.State.from_sections(sections,cfg,expected_logical_step=step)
        self.exact_sections(self.snapshot(state,cfg),sections)
        return state

    def disk_restore(self,state,cfg,variant,root):
        expected=self.snapshot(state,cfg)
        manager=self.BrainStateManager(root/variant)
        manifest=manager.save(self.BrainStateSnapshot(sections=expected,logical_step=64,
                  model_version="deferred-metal-4k-qualification-v1",metadata={"scope":"synthetic_4k","variant":variant}))
        receipt=manager.verify()
        p.require(receipt.payload_sha256==manifest.payload_sha256 and receipt.payload_bytes==manifest.payload_bytes
                  and receipt.payload_bytes>0 and receipt.logical_step==64,"checkpoint disk verification")
        snap=manager.load(map_location="cpu")
        p.require(snap.logical_step==64 and snap.model_version=="deferred-metal-4k-qualification-v1"
                  and snap.metadata=={"scope":"synthetic_4k","variant":variant},"checkpoint disk envelope")
        self.exact_sections(dict(snap.sections),expected)
        restored=self.restored_from_sections(dict(snap.sections),cfg,64)
        self.exact_sections(self.snapshot(state,cfg),expected)
        return restored,{"logical_step":64,"payload_bytes":manifest.payload_bytes,
                         "payload_sha256":manifest.payload_sha256,"verified":True,"decoded_sections_bitwise":True}

    def pair(self,case,cfg,current,reward,old,new,old_state=None,new_state=None):
        t=self.t;plan=p.dispatch_plan(case)
        p.require(tuple(current.shape)==(plan["steps"],1,p.N)
                  and tuple(reward.shape)==(plan["steps"],1)
                  and current.device.type==reward.device.type=="mps"
                  and current.dtype==reward.dtype==t.float32,"4K input shape/device")
        values=tuple(float(x[0]) for x in reward.detach().cpu().tolist())
        p.require(values==p.expected_reward(case),"frozen reward schedule drift")
        left=self.snapshot(old_state,cfg);right=self.snapshot(new_state,cfg)
        drive_digest=self.tensor_digest(current);reward_digest=self.tensor_digest(reward)
        oa=(old.native_steps,old.native_chunk_calls);na=(new.native_steps,new.native_chunk_calls)
        x=old.simulate(current,initial_state=old_state,modulator=reward)
        p.require(self.tensor_digest(current)==drive_digest and self.tensor_digest(reward)==reward_digest,
                  "baseline altered exact inputs")
        y=new.simulate(current,initial_state=new_state,modulator=reward)
        # Acknowledged submission is not hardware completion. Explicitly
        # synchronize after paired simulation before any success receipt.
        t.mps.synchronize()
        p.require(self.tensor_digest(current)==drive_digest and self.tensor_digest(reward)==reward_digest,
                  "candidate altered exact inputs")
        self.exact_signed(cfg,x,y)
        self.exact_sections(self.snapshot(x.final_state,cfg),self.snapshot(y.final_state,cfg))
        if left is not None:self.exact_sections(left,self.snapshot(old_state,cfg))
        if right is not None:self.exact_sections(right,self.snapshot(new_state,cfg))
        row={"case":case,"plan":plan,"baseline_native_dispatches":old.last_native_dispatches,
            "candidate_native_dispatches":new.last_native_dispatches,
            "baseline_native_steps_delta":old.native_steps-oa[0],
            "baseline_native_chunks_delta":old.native_chunk_calls-oa[1],
            "candidate_native_steps_delta":new.native_steps-na[0],
            "candidate_native_chunks_delta":new.native_chunk_calls-na[1],
            "candidate_receipt":asdict(new.last_deferred_submission),
            "native_outputs_checkpoint_exact":True,"mps_synchronized":True,"inputs_exact":True,
            "input_checkpoint_unchanged":True,"drive_sha256":drive_digest,
            "reward_sha256":reward_digest,
            "compared_spike_positions":x.spikes.numel(),
            "compared_analog_positions":sum(getattr(x,f).numel() for f in p.FIELDS),
            "spikes":int(x.spikes.sum()),"last_step_spikes":int(x.spikes[-1].sum()),
            "late_pending_e":int(x.final_state.pending_excitatory_nS.count_nonzero()),
            "late_pending_i":int(x.final_state.pending_inhibitory_nS.count_nonzero()),
            "first_four_e_current_nonzero":int(x.excitatory_current_pA[:4].count_nonzero()),
            "first_four_i_current_nonzero":int(x.inhibitory_current_pA[:4].count_nonzero())}
        p.check_submission(row,case)
        return x,y,row

    def reference_tiles(self,cfg,row,x,y,current,reward,tile,state=None):
        t=self.t;errors={side:dict.fromkeys(p.FIELDS,0.) for side in ("baseline","candidate")}
        count=0
        for start in range(0,current.shape[0],tile):
            stop=min(start+tile,current.shape[0])
            ref=self.reference(cfg,current[start:stop],initial_state=state,modulator=reward[start:stop])
            for side,actual in (("baseline",x),("candidate",y)):
                p.require(t.equal(actual.spikes[start:stop],ref.spikes),"independent reference spike mismatch")
                for field in p.FIELDS:
                    a=getattr(actual,field)[start:stop];b=getattr(ref,field)
                    t.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
                    errors[side][field]=max(errors[side][field],float((a-b).abs().max()))
            state=ref.final_state;count+=1
        for actual in (x,y):
            self.ref_sections(actual.final_state.to_sections(cfg),state.to_sections(cfg),rtol=1e-4,atol=2e-3)
        row.update({"independent_reference_tiles":count,"reference_spike_mismatches":0,
                    "reference_checkpoint_parity":True,"reference_errors":errors})
        return state

    def main_cases(self,cfg,drive,reward,old,new):
        old_state=new_state=ref_state=None
        base=drive[1:2].detach().cpu().clone()
        first_live=None
        with TemporaryDirectory(prefix="adelie-deferred-4k-disk-",dir=self.output.parent) as d:
            disk_root=Path(d)
            for start,case in ((0,"main_0"),(64,"main_1")):
                current,signal=self.make_chunk(base,start,p.CHUNK,self.dev)
                self.tensor_exact(current,drive[start:start+p.CHUNK]);self.tensor_exact(signal,reward[start:start+p.CHUNK])
                x,y,row=self.pair(case,cfg,current,signal,old,new,old_state,new_state)
                ref_state=self.reference_tiles(cfg,row,x,y,current,signal,p.TILE,ref_state)
                self.report["cases"][case]=row;self.update()
                old_state=x.final_state;new_state=y.final_state
                if start==0:
                    p.require(row["late_pending_e"]>0 and row["late_pending_i"]>0,"late rings at main restore vacuous")
                    first_live=(old_state,new_state)
                    old_state,ro=self.disk_restore(old_state,cfg,"baseline",disk_root)
                    new_state,rn=self.disk_restore(new_state,cfg,"candidate",disk_root)
                    self.exact_sections(self.snapshot(old_state,cfg),self.snapshot(new_state,cfg))
                    self.report["disk_restore"]={"baseline":ro,"candidate":rn};self.update()
                else:
                    # Retain only second chunk for independent native replay
                    # from original untouched in-memory first chunk.
                    live_x,live_y,replay=self.pair("main_restored_replay",cfg,current,signal,old,new,*first_live)
                    for original,replayed in ((x,live_x),(y,live_y)):
                        self.exact_signed(cfg,original,replayed)
                        self.exact_sections(self.snapshot(original.final_state,cfg),self.snapshot(replayed.final_state,cfg))
                    replay["restored_vs_live_bitwise"]=True;self.report["cases"]["main_restored_replay"]=replay
                    w=new_state.plasticity.weights_nS;g=cfg.connectivity
                    self.tensor_exact(w[:,g.is_inhibitory],g.weights_nS[g.is_inhibitory].unsqueeze(0))
                    self.report["inhibitory_weight_changes"]=0
                    self.report["changed_exc_edges"]=int((w[:,~g.is_inhibitory]!=g.weights_nS[~g.is_inhibitory]).count_nonzero())
                    p.require(self.report["changed_exc_edges"]>0,"actual main learning vacuous")
                    self.update()

    def late_cases(self,cfg,old,new):
        t=self.t
        # Independent valid prefix, then explicit signed-zero injection in
        # otherwise zero pending cells of a synthetic portable checkpoint.
        z=t.zeros((1,1,p.N),device=self.dev,dtype=t.float32)
        prefix=self.reference(cfg,z,modulator=z.new_zeros((1,1)))
        sections=self.snapshot(prefix.final_state,cfg)
        entries=[v for v in sections.values() if isinstance(v,dict) and
                 "pending_excitatory_nS" in v and "pending_inhibitory_nS" in v]
        p.require(len(entries)==1,"canonical pending-ring section missing")
        negative=0
        for key in ("pending_excitatory_nS","pending_inhibitory_nS"):
            q=entries[0][key];q[q==0]=-0.0
            negative+=int(((q==0)&t.signbit(q)).count_nonzero())
        p.require(negative>0,"signed-zero pending fixture vacuous")
        self.report["signed_zero_initial_pending_positions"]=negative
        old_state,new_state,ref_state=(self.restored_from_sections(sections,cfg,1) for _ in range(3))
        for i,case in enumerate(("late_final_zero","late_final_reward")):
            current=t.zeros((p.LATE_CHUNK,1,p.N),device=self.dev,dtype=t.float32)
            if i==0:current[-1,0,:]=100000.
            else:current[4,0,::3]=100000.
            reward=t.tensor(p.expected_reward(case),device=self.dev,dtype=t.float32).view(p.LATE_CHUNK,1)
            x,y,row=self.pair(case,cfg,current,reward,old,new,old_state,new_state)
            ref_state=self.reference_tiles(cfg,row,x,y,current,reward,p.LATE_TILE,ref_state)
            self.report["cases"][case]=row;self.update()
            old_state=x.final_state;new_state=y.final_state

    def threshold_case(self,cfg,old,new):
        t=self.t;prepared=self.PreparedLearningCircuit(cfg)
        model=prepared._model.initial_state(1,device=self.dev,dtype=cfg.connectivity.dtype)
        current,v,w,ge,gi,exc,inh=self.threshold_inputs(prepared._parameters,(model.voltage_mV,model.adaptation_pA),cfg)
        zero=current.new_zeros(cfg.pending_shape(1))
        state=self.State(prepared._capture_neuron(self.AdExState(v,w),0),
             self.ConductanceState(ge,gi),zero,zero.clone(),prepared.config_fingerprint,prepared._learner.initial_state(1))
        sections=self.snapshot(state,cfg)
        a,b,q=(self.restored_from_sections(sections,cfg,0) for _ in range(3))
        current=current.view(1,1,p.N);signal=current.new_zeros((1,1))
        x,y,row=self.pair("threshold",cfg,current,signal,old,new,a,b)
        r=self.reference(cfg,current,initial_state=q,modulator=signal)
        results={}
        for side,actual in (("baseline",x),("candidate",y)):
            p.require(t.equal(actual.spikes,r.spikes),"threshold mismatch")
            for f in p.FIELDS:t.testing.assert_close(getattr(actual,f),getattr(r,f),rtol=1e-4,atol=2e-3)
            self.ref_sections(actual.final_state.to_sections(cfg),r.final_state.to_sections(cfg),rtol=1e-4,atol=2e-3)
            results[side]={"spikes":int(actual.spikes.sum()),"spike_mismatches":0,
                "max_abs_voltage_error":float((actual.voltage_mV-r.voltage_mV).abs().max()),"checkpoint":"passed"}
        self.report["cases"]["threshold"]=row;self.report["threshold"]=results;self.update()

    def valid_cases(self,cfg,drive,reward):
        new=self.new_candidate(cfg,"candidate_construction_preflight")
        old=self.Baseline(cfg)
        self.main_cases(cfg,drive,reward,old,new)
        self.late_cases(cfg,old,new)
        self.threshold_case(cfg,old,new)
        self.report["actual_fused_calls"]=sum(r["candidate_receipt"]["fused_integrations"] for r in self.report["cases"].values())
        self.live_candidate=None
        # Drop both successful circuits before separate fresh fault
        # candidate admission. No fault checkpoint can contaminate them.
        del new,old
        gc.collect();self.t.mps.synchronize();self.t.mps.empty_cache();self.t.mps.synchronize()

    def fault_case(self,cfg):
        self.admission("fault_preflight")
        c=self.new_candidate(cfg,"fault_construction_preflight",native_guard=True)
        initial=[c.native_steps,c.native_chunk_calls]
        p.require(initial==[0,0] and not c._deferred_adapter.poisoned,"fault instance not fresh")
        rows=c._budget_layout[1];p.require(int(rows[0])!=int(rows[1]),"fault row guard vacuous")
        rows[0]=rows[1]
        current=self.t.zeros((1,1,p.N),device=self.dev,dtype=self.t.float32)
        reward=current.new_zeros((1,1))
        try:c.simulate(current,modulator=reward)
        except ValueError as exc:p.require("target-major layout corrupted" in str(exc),"wrong fault refusal")
        else:raise RuntimeError("corrupted native layout accepted")
        self.t.mps.synchronize()
        receipt=asdict(c.last_deferred_submission)
        p.require(c._deferred_adapter.poisoned and receipt["submitted_calls"]==receipt["attempted_native_calls"]
                  ==receipt["unknown_native_calls"]==0 and receipt["poisoned"] and
                  not receipt["complete_submission"] and not receipt["public_validation_passed"],
                  "fault receipt/poison")
        try:c.simulate(current,modulator=reward)
        except RuntimeError as exc:p.require("poisoned circuit" in str(exc),"wrong poisoned-instance refusal")
        else:raise RuntimeError("poisoned instance accepted reuse")
        self.t.mps.synchronize()
        final=[c.native_steps,c.native_chunk_calls]
        p.require(final==initial and c.last_native_dispatches==0,"fault/retry submitted native learning")
        self.report["fault"]={"fresh_sacrificial_instance":True,"native_guard":True,
          "private_layout_rejected_before_learning_dispatch":True,"poisoned":True,
          "retry_refused_without_dispatch":True,"candidate_initial_counts":initial,
          "candidate_final_counts":final,"receipt":receipt}
        self.update();self.live_candidate=None
        # Do not repair or reuse the poisoned object.


class _BlockedMemory(RuntimeError):pass


def run(output,expected_commit,expected_tree):
    _explicit_environment();output=_fresh_external_output(output)
    p.verify_sources(ROOT);before=p.checkout(ROOT,expected_commit,expected_tree)
    from evaluation.metal_deferred_zero_reward_emission import APPROVED_BASE_SHADER_SHA256,APPROVED_DEFERRED_SHADER_SHA256
    report={"schema":"native_metal_deferred_4k_qualification_v1","status":"in_progress","actual_mps":False,
       "performance_measured":False,"qualified_65k":False,"default_promoted":False,
       "condition":{"neurons":p.N,"edges":p.E,"steps":p.STEPS,"chunk":p.CHUNK,"reference_tile":p.TILE,
                     "late_chunk":p.LATE_CHUNK,"late_reference_tile":p.LATE_TILE,"learning":"competitive","batch":1,"dtype":"float32"},
       "checkout_before":before,"expected_checkout":{"commit":expected_commit,"tree":expected_tree},
       "reviewed_adapter_commit":p.REVIEWED_ADAPTER_COMMIT,"reviewed_main_merge":p.REVIEWED_MAIN_MERGE,
       "source_blobs":p.SOURCE_BLOBS,"runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
       "plan_sha256":sha256(Path(p.__file__).read_bytes()).hexdigest(),
       "shader_sha256":{"base":APPROVED_BASE_SHADER_SHA256[p.N],"deferred":APPROVED_DEFERRED_SHADER_SHA256[p.N]},
       "cases":{}}
    _publish(output,report);actual=None;stage="initialize"
    try:
        actual=_Actual(report,output)
        stage="initial_memory";actual.admission("preflight_initial")
        stage="construct_graph";cfg,drive,reward=actual.make_circuit()
        stage="valid_cases";actual.valid_cases(cfg,drive,reward)
        stage="fault_case";actual.fault_case(cfg)
        stage="provenance_after";report["checkout_after"]=p.checkout(ROOT,expected_commit,expected_tree)
        report["status"]="complete_4k_correctness_only";p.validate_complete(report)
        _publish(output,report);return 0
    except _BlockedMemory as exc:
        report["status"]="blocked_memory";report["blocked_stage"]=str(exc)
        try:report["checkout_after"]=p.checkout(ROOT,expected_commit,expected_tree)
        except Exception:
            report["status"]="failed_no_qualification";report["checkout_after_verified"]=False
            _publish(output,report);raise
        _publish(output,report);return 2
    except BaseException as exc:
        if actual is not None and actual.live_candidate is not None:
            actual.live_candidate._deferred_adapter.poison()
        report["status"]="failed_no_qualification";report["failed_stage"]=stage
        report["error_type"]=type(exc).__name__
        # No hidden private absolute path or environment values in a
        # prospective public report. Exact local stderr remains for review.
        try:report["checkout_after"]=p.checkout(ROOT,expected_commit,expected_tree)
        except Exception:report["checkout_after_verified"]=False
        _publish(output,report)
        raise


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--expected-commit",required=True)
    cli.add_argument("--expected-tree",required=True)
    args=cli.parse_args()
    raise SystemExit(run(args.output,args.expected_commit,args.expected_tree))


if __name__=="__main__":main()
