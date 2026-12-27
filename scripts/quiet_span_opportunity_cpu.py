"""One bounded exact #549 CPU opportunity/overhead screen; no new kernel.

All per-attempt source hash I/O, reference witness, replay/fallback and
state/trace assembly are timed. Disk checkpoint/re-entry is observed in a
separate single full pair per case. No stripped timing or production API.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, asdict, replace
from hashlib import sha1
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import torch

from core.brain_state import BrainStateManager, BrainStateSnapshot
from scripts import quiet_span_actual_cpu as q

ROOT=Path(__file__).resolve().parents[1]
BASE_COMMIT="af92402934592ad0995d7656acdf199f09664594"
PROOF_BLOB="d8a9edaae643e5eae632fb8df8f3157aa014d491"
WINDOW=16
PAIRS=5
SOFT_BUDGET_SECONDS=25.
DENSE_TRACE_FIELDS=q.TRACE_FIELDS


@dataclass(frozen=True)
class Case:
    name:str
    dtype:str
    neurons:int
    length:int
    engineered:bool=False


# Fixed before any measurement; no data-dependent case/window selection.
PLAN=tuple(Case(name,dtype,n,length,eng)
    for dtype in ("float32","float64")
    for name,n,length,eng in (("default_rest",8,48,False),
            ("default_displaced",8,48,False),("default_sparse",16,64,False),
            ("default_active",16,48,False),("engineered_stationary",16,48,True)))
REFUSALS={
    "learning_requires_regular_runtime","unsupported_reference_backend","uncertain_cpu_execution_mode",
    "uncertain_reference_type","uncertain_reference_tensor_layout","no_steps_beyond_full_phase_witness",
    "drive_not_canonical_zero_for_entire_span","stored_conductance_not_canonical_zero",
    "pending_ring_not_canonical_empty","noncanonical_weight_zero",
    "spontaneous_or_other_spike_under_zero_input","nonstationary_actual_reference_state",
    "nonfinite_actual_reference_trace","modulation_requires_regular_runtime",
}


def blob(path):
    b=path.read_bytes()
    return sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()


def verify_sources():
    path=ROOT/"scripts/quiet_span_actual_cpu.py"
    if Path(q.__file__).resolve()!=path.resolve() or blob(path)!=PROOF_BLOB:
        raise RuntimeError("exact #549 quiet-span actual source drift")
    q.verify_sources()


@dataclass
class WindowRun:
    trace:q.HeterogeneousCircuitTrace
    outcomes:list


@dataclass
class FullRun:
    workload:WindowRun
    restored:q.HeterogeneousCircuitState
    continuation:q.HeterogeneousCircuitTrace
    checkpoint_payload_bytes:int
    checkpoint_payload_sha256:str


def setup_case(case):
    dtype={"float32":torch.float32,"float64":torch.float64}[case.dtype]
    n=case.neurons
    # Three distinct cyclic targets per source, E/I neuron groups, fixed
    # delays 1..4, no randomness or empirical structural claim.
    rows=[(p,(p+offset)%n,(.5,.75,.25)[offset-1],p>=3*n//4,
           1+(p+offset-1)%4) for p in range(n) for offset in (1,2,3)]
    graph=q.SparseConnectivity(
        torch.tensor([x[0] for x in rows],dtype=torch.int64),
        torch.tensor([x[1] for x in rows],dtype=torch.int64),
        torch.tensor([x[2] for x in rows],dtype=dtype),
        torch.tensor([x[3] for x in rows],dtype=torch.bool),n,n)
    p=q.AdExParameters()
    if case.engineered:
        p=replace(p,capacitance_pF=1e9 if dtype==torch.float32 else 1e20,
                  adaptation_coupling_nS=0.)
        params=tuple(replace(p,resting_potential_mV=(-65.,-63.,-62.)[i%3]) for i in range(n))
    else:params=tuple(p for _ in range(n))  # exact defaults, no fit/tuning
    cfg=q.HeterogeneousCircuitConfiguration(
        q.HeterogeneousAdExConfiguration(tuple(f"opportunity:{i}" for i in range(n)),params),
        graph,tuple(x[4] for x in rows),.2)
    # Actual prior reference prefix; start phase is known from genuine
    # state. One explicit displaced initial-state intervention only.
    pre=q.simulate_heterogeneous_circuit(cfg,torch.zeros((5,1,n),dtype=dtype))
    origin=pre.final_state
    if case.name=="default_displaced":origin.neuron.neuron.voltage_mV[0,0]=-55.
    origin.validate(cfg)
    drive=torch.zeros((case.length,1,n),dtype=dtype)
    pulses=[]
    if case.name=="default_sparse":
        pulses=[(2,0),(34,n-1)]
    elif case.name=="default_active":
        pulses=[(t,0 if i%2==0 else n-1) for i,t in enumerate(range(0,case.length,8))]
    amp=1000.*p.capacitance_pF
    for t,node in pulses:drive[t,0,node]=amp
    active=torch.zeros((12,1,n),dtype=dtype)
    active[0,0,0]=amp;active[4,0,n-1]=amp
    return cfg,origin.to_sections(cfg),drive,active,pulses


def origin_state(cfg,sections):
    start=sections[q.NEURON_SECTION]["logical_step"]
    return q.HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=start)


def trace_join(parts,cfg):
    fields=[torch.cat([getattr(part,k) for part in parts],dim=0) for k in DENSE_TRACE_FIELDS]
    return q.HeterogeneousCircuitTrace(*fields,parts[-1].final_state)


def run_windows(cfg,sections,drive,candidate,*,observe=False):
    state=origin_state(cfg,sections)
    parts=[];outcomes=[]
    for off in range(0,len(drive),WINDOW):
        window=drive[off:off+WINDOW]
        start=state.neuron.logical_step
        row={"offset":off,"logical_step":start,"length":len(window)}
        if observe:
            row.update({"canonical_zero_drive":q.positive_zero(window),
                        "canonical_zero_conductance":q.positive_zero(state.synapse.excitatory_nS)
                             and q.positive_zero(state.synapse.inhibitory_nS),
                        "canonical_empty_ring":q.positive_zero(state.pending_excitatory_nS)
                             and q.positive_zero(state.pending_inhibitory_nS)})
        if candidate:
            fit,reason=q.attempt_quiet_span(cfg,state,window)
            row["reason"]=reason
            if fit is None:
                if reason not in REFUSALS:raise AssertionError("unknown unqualified refusal: "+reason)
                trace=q.simulate_heterogeneous_circuit(cfg,window,initial_state=state)
                row.update({"certified":False,"replayed":0,"successful_witness_steps":0})
            else:
                if reason!="certified_actual_reference_span" or fit.evaluated_reference_steps!=cfg.max_delay or fit.replayed_logical_steps!=len(window)-cfg.max_delay:
                    raise AssertionError("invalid certificate accounting")
                trace=fit.trace
                row.update({"certified":True,"replayed":fit.replayed_logical_steps,
                            "successful_witness_steps":fit.evaluated_reference_steps})
        else:
            trace=q.simulate_heterogeneous_circuit(cfg,window,initial_state=state)
        if observe:
            row["actual_spikes"]=int(trace.spikes.count_nonzero())
            row["actual_E_I_nonzero"]=bool((trace.excitatory_current_pA!=0).any() or
                                          (trace.inhibitory_current_pA!=0).any())
            row["actual_state_stationary_except_step"]=q.same_state_except_step(
                state.to_sections(cfg),trace.final_state.to_sections(cfg),start+len(window))
        outcomes.append(row);parts.append(trace);state=trace.final_state
    return WindowRun(trace_join(parts,cfg),outcomes)


def run_full(cfg,sections,drive,reentry,candidate):
    workload=run_windows(cfg,sections,drive,candidate,observe=True)
    end=workload.trace.final_state.neuron.logical_step
    final_sections=workload.trace.final_state.to_sections(cfg)
    with tempfile.TemporaryDirectory(prefix="adelie-quiet-opportunity-cpu-") as d:
        manager=BrainStateManager(Path(d))
        manifest=manager.save(BrainStateSnapshot(
            sections=final_sections,logical_step=end,model_version="quiet-span-opportunity-cpu-v1",
            metadata={"scope":"bounded_engineering_fixture"}))
        verified=manager.verify()
        if not manifest.payload_bytes>0 or verified.payload_sha256!=manifest.payload_sha256:
            raise AssertionError("actual checkpoint verification failed")
        snap=manager.load(map_location="cpu")
        if (snap.logical_step!=end or snap.model_version!="quiet-span-opportunity-cpu-v1"
                or snap.metadata!={"scope":"bounded_engineering_fixture"}):
            raise AssertionError("actual checkpoint envelope mismatch")
        restored=q.HeterogeneousCircuitState.from_sections(dict(snap.sections),cfg,expected_logical_step=end)
    if not q.same_tree(final_sections,restored.to_sections(cfg)):
        raise AssertionError("actual restored state differs from pre-checkpoint state")
    continued=q.simulate_heterogeneous_circuit(cfg,reentry,initial_state=restored)
    return FullRun(workload,restored,continued,manifest.payload_bytes,manifest.payload_sha256)


def compare_workload(pair,oracle,cfg):
    if not q.compare_traces(pair.trace,oracle,cfg):
        raise AssertionError("bitwise chronological workload trace/final state mismatch")


def compare_full(pair,oracle,cfg):
    uninterrupted=trace_join((pair.workload.trace,pair.continuation),cfg)
    if not q.compare_traces(uninterrupted,oracle,cfg):
        raise AssertionError("bitwise uninterrupted checkpoint/reentry mismatch")
    r=pair.continuation
    if not (bool(r.spikes[0,0,0]) and bool(r.spikes[4,0,cfg.connectivity.n_pre-1])
            and bool((r.excitatory_current_pA!=0).any())
            and bool((r.inhibitory_current_pA!=0).any())):
        raise AssertionError("vacuous actual active re-entry")


def time_pair(a,b,order,record):
    # Preserve completed path times and attempted elapsed on any raised
    # exception. Later exact-parity failure preserves the raw pair too.
    record["order"]=order
    def measured(fn,label):
        start=time.perf_counter_ns()
        try:value=fn()
        except Exception:
            record[label+"_failed_elapsed_ms"]=(time.perf_counter_ns()-start)/1e6
            raise
        record[label+"_ms"]=(time.perf_counter_ns()-start)/1e6
        return value
    if order=="AB":x=measured(a,"chronological");y=measured(b,"attempt_fallback")
    else:y=measured(b,"attempt_fallback");x=measured(a,"chronological")
    record["ratio"]=record["chronological_ms"]/record["attempt_fallback_ms"]
    return x,y


def timing_summary(rows):
    if len(rows)!=PAIRS:return {"status":"incomplete","raw_pairs":rows,"qualified":False}
    a=statistics.median(x["chronological_ms"] for x in rows)
    b=statistics.median(x["attempt_fallback_ms"] for x in rows)
    ratios=[x["ratio"] for x in rows]
    wins=sum(x>1 for x in ratios)
    ratio=a/b;paired=statistics.median(ratios)
    return {"status":"complete","raw_pairs":rows,"chronological_median_ms":a,
            "attempt_fallback_median_ms":b,"median_ratio":ratio,"paired_median_ratio":paired,
            "wins":wins,"qualified":ratio>=1.05 and paired>=1.05 and wins>=4}


def opportunity(rows,length):
    certified=[r for r in rows if r["certified"]]
    return {"windows":len(rows),"canonical_zero_drive_windows":sum(r["canonical_zero_drive"] for r in rows),
            "actual_no_spike_windows":sum(r["actual_spikes"]==0 for r in rows),
            "actual_stationary_boundary_windows":sum(r["actual_state_stationary_except_step"] for r in rows),
            "certified_windows":len(certified),"certified_window_fraction":len(certified)/len(rows),
            "certified_logical_steps":sum(r["length"] for r in certified),
            "replayed_logical_steps":sum(r["replayed"] for r in certified),
            "replayed_logical_step_fraction":sum(r["replayed"] for r in certified)/length,
            "successful_witness_steps":sum(r["successful_witness_steps"] for r in certified),
            "refused_windows":len(rows)-len(certified),
            "silent_but_refused_windows":sum(r["actual_spikes"]==0 and not r["certified"] for r in rows),
            "refusal_reasons":dict(Counter(r["reason"] for r in rows if not r["certified"])),
            "opportunity_rows":rows}


def run_case(case,index,deadline,progress):
    cfg,sections,drive,reentry,pulses=setup_case(case)
    progress.update({"neurons":cfg.connectivity.n_pre,"edges":cfg.connectivity.edge_count,"batch":1,
            "period":cfg.max_delay,"start_step":sections[q.NEURON_SECTION]["logical_step"],
            "pulse_positions":[list(p) for p in pulses]})
    # Independent uninterrupted actual reference, workload-only and complete
    # with re-entry; neither is a replay or candidate-produced state.
    dense=q.simulate_heterogeneous_circuit(cfg,drive,initial_state=origin_state(cfg,sections))
    fulloracle=q.simulate_heterogeneous_circuit(cfg,torch.cat((drive,reentry)),initial_state=origin_state(cfg,sections))
    warmorder="AB" if index%2==0 else "BA"
    disk_pair={}
    progress["full_disk_checkpoint_reentry_observation_only"]=disk_pair
    base,candidate=time_pair(
        lambda:run_full(cfg,sections,drive,reentry,False),
        lambda:run_full(cfg,sections,drive,reentry,True),warmorder,disk_pair)
    disk_pair.update({"chronological_payload_bytes":base.checkpoint_payload_bytes,
                      "attempt_payload_bytes":candidate.checkpoint_payload_bytes,
                      "chronological_payload_sha256":base.checkpoint_payload_sha256,
                      "attempt_payload_sha256":candidate.checkpoint_payload_sha256})
    # Raw observations remain available even if any later gate fails.
    progress["chronological_window_observations"]=base.workload.outcomes
    progress["candidate_window_observations"]=candidate.workload.outcomes
    for run in (base,candidate):
        compare_workload(run.workload,dense,cfg)
        compare_full(run,fulloracle,cfg)
    for a,b in zip(base.workload.outcomes,candidate.workload.outcomes):
        if any(a[k]!=b[k] for k in ("offset","logical_step","length","canonical_zero_drive",
                     "canonical_zero_conductance","canonical_empty_ring","actual_spikes",
                     "actual_E_I_nonzero","actual_state_stationary_except_step")):
            raise AssertionError("window oracle observation differs")
    op=opportunity(candidate.workload.outcomes,len(drive))
    progress["opportunity"]=op
    progress["actual_spikes"]=int(dense.spikes.count_nonzero())
    progress["actual_E_nonzero"]=bool((dense.excitatory_current_pA!=0).any())
    progress["actual_I_nonzero"]=bool((dense.inhibitory_current_pA!=0).any())
    progress["actual_bitwise_parity"]=True
    progress["actual_checkpoint_restore_reentry_parity"]=True
    # Explicit nonvacuity conditions for actual positive and controls.
    expected_zero_windows=len(drive)//WINDOW-len({t//WINDOW for t,_ in pulses})
    if op["canonical_zero_drive_windows"]!=expected_zero_windows:
        raise AssertionError("predeclared input windows differ")
    if case.engineered and (op["certified_windows"]!=op["windows"] or op["replayed_logical_steps"]<=0):
        raise AssertionError("engineered positive control did not certify")
    if case.name=="default_displaced":
        if bool(dense.spikes[0].any()) or (float(dense.voltage_mV[0,0,0])==-55. and
                float(dense.adaptation_pA[0,0,0])==float(sections[q.NEURON_SECTION]["adaptation_pA"][0,0])):
            raise AssertionError("silent displaced default control lacked actual drift")
    if pulses:
        if not (all(bool(dense.spikes[t,0,node]) for t,node in pulses)
                and bool((dense.excitatory_current_pA!=0).any())
                and bool((dense.inhibitory_current_pA!=0).any())):
            raise AssertionError("driven actual workload lacked pulse spikes or E/I currents")
    if case.name=="default_active" and op["certified_windows"]!=0:
        raise AssertionError("active window with nonzero drive was certified")
    # Five alternating pairs for complete in-memory requested boundaries:
    # all certificate source-hash IO and failure/fallback costs are included.
    # No disk latency inference from these pairs. Single separate disk pair
    # above is retained verbatim.
    pairs=[]
    progress["in_memory_full_boundary_timing"]={"status":"not_qualified","raw_pairs":pairs,"qualified":False}
    for i in range(PAIRS):
        if time.monotonic()>=deadline:break
        t={};pairs.append(t)
        a,b=time_pair(lambda:run_windows(cfg,sections,drive,False),
                      lambda:run_windows(cfg,sections,drive,True),
                      "AB" if (i+index)%2==0 else "BA",t)
        compare_workload(a,dense,cfg);compare_workload(b,dense,cfg)
        if [x["reason"] for x in b.outcomes]!=[x["reason"] for x in candidate.workload.outcomes]:
            raise AssertionError("same actual workload had unstable certification reasons")
        t["actual_bitwise_parity"]=True
    # Keep raw separate chronological/candidate rows in a failed case;
    # successful rows need only the exact candidate row + audited oracle
    # equality already checked above.
    progress.pop("chronological_window_observations")
    progress.pop("candidate_window_observations")
    progress["in_memory_full_boundary_timing"]=timing_summary(pairs)
    progress["status"]="complete" if len(pairs)==PAIRS else "budget_incomplete"
    return progress


def suite():
    started=time.monotonic();deadline=started+SOFT_BUDGET_SECONDS
    verify_sources()
    rows=[]
    old=(torch.get_num_threads(),torch.are_deterministic_algorithms_enabled(),
         torch.is_deterministic_algorithms_warn_only_enabled())
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True,warn_only=False)
    try:
        for i,case in enumerate(PLAN):
            if time.monotonic()>=deadline:
                rows.append({"case":asdict(case),"status":"budget_not_run"})
                continue
            progress={"case":asdict(case)}
            try:rows.append(run_case(case,i,deadline,progress))
            except Exception as exc:
                # No silent fallback for uncertain errors or parity failures;
                # actual completed timings/observations remain in this row.
                progress.update({"status":"failure","error_type":type(exc).__name__,"error":str(exc)})
                rows.append(progress)
    finally:
        torch.use_deterministic_algorithms(old[1],warn_only=old[2]);torch.set_num_threads(old[0])
    complete=all(r["status"]=="complete" for r in rows)
    failures=sum(r["status"]=="failure" for r in rows)
    representative=[r for r in rows if not r["case"]["engineered"] and "opportunity" in r and r["status"]!="failure"]
    driven=[r for r in representative if r["case"]["name"] in ("default_sparse","default_active")]
    reps_cert=sum(r["opportunity"]["certified_windows"] for r in representative)
    driven_cert=sum(r["opportunity"]["certified_windows"] for r in driven)
    qualifying=[r["case"] for r in representative if r["opportunity"]["certified_windows"] and
                r.get("in_memory_full_boundary_timing",{}).get("qualified") and complete]
    driven_qualifying=[r for r in qualifying if r["name"] in ("default_sparse","default_active")]
    if failures:verdict="failed_actual_correctness_no_qualification"
    elif not complete:verdict="budget_incomplete_no_qualification"
    elif not reps_cert:verdict="no_representative_opportunity_stop"
    elif not driven_cert:verdict="no_driven_workload_opportunity_stop"
    elif not driven_qualifying:verdict="no_material_driven_workload_speed_qualification_stop"
    else:verdict="limited_bounded_cpu_opportunity_no_default_promotion"
    return {"schema":"quiet_span_opportunity_cpu_v1","scope":"actual CPU bounded engineering workload screen only; not model, biological or hardware-agnostic performance",
            "base_commit":BASE_COMMIT,"reported_checkout_commit":os.environ.get("GITHUB_SHA"),
            "reported_run_id":os.environ.get("GITHUB_RUN_ID"),"proof_blob":PROOF_BLOB,
            "runner_blob":blob(Path(__file__)),"source_blobs":q.SOURCE_BLOBS,
            "platform":platform.platform(),"python":platform.python_version(),"torch":str(torch.__version__),
            "window_steps":WINDOW,"planned_pairs":PAIRS,"soft_budget_seconds":SOFT_BUDGET_SECONDS,
            "elapsed_suite_seconds":time.monotonic()-started,"all_cases_complete":complete,
            "failed_cases":failures,"representative_windows_observed":sum(r["opportunity"]["windows"] for r in representative),
            "representative_certified_windows":reps_cert,
            "representative_logical_steps_observed":sum(r["case"]["length"] for r in representative),
            "representative_replayed_logical_steps":sum(r["opportunity"]["replayed_logical_steps"] for r in representative),
            "driven_logical_steps_observed":sum(r["case"]["length"] for r in driven),
            "driven_replayed_logical_steps":sum(r["opportunity"]["replayed_logical_steps"] for r in driven),
            "driven_windows_observed":sum(r["opportunity"]["windows"] for r in driven),
            "driven_certified_windows":driven_cert,"qualifying_representative_cases":qualifying,
            "verdict":verdict,"cases":rows}


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path);args=p.parse_args()
    report=suite()
    data=json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.output:args.output.write_text(data,encoding="utf-8")
    else:print(data,end="")
    if report["failed_cases"]:raise SystemExit(1)


if __name__=="__main__":main()
