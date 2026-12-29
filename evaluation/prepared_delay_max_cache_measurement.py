"""Small original prepared versus immutable delay-max CPU measurement.

No compact/scratch stacking, old screen rerun, GPU, large workload or
promotion. Independent reviewed free route required for actual screen.
"""
from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch
import weakref

from evaluation.prepared_delay_max_cache_measurement_plan import (
    ARMS, BASE_COMMIT, BASE_TREE, BASELINE, CANDIDATE, CHUNK, COMPARISON, MAX_RAW_BYTES,
    MODE, PREFIX, REVIEWED_SMOKE_TORCH, SCHEMA, SCOPE, SOURCE_BLOBS, STEPS, THREADS,
    configuration, exact_equal, expected_budget_nS, expected_diagnostic, expected_storage,
    measurement_hashes, ordered_pairs, paired_distribution, plan, retained_storage,
    verify_source_pins,
)
from evaluation.prepared_delay_max_cache_plan import delay_scan_plan

ROOT=Path(__file__).resolve().parents[1]
verify_source_pins(ROOT)

import numpy
import torch
import core.dynamics.heterogeneous_adex_circuit as circuit_module
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from evaluation import compact_cpu_storage_measurement as original
from evaluation import prepared_delay_max_cache as cache
from evaluation.prepared_delay_max_cache_measurement_receipt import (
    validate_receipt, validate_runtime_metadata,
)

# The historical helper module imports experimental classes, but only
# generic workload, parity, state/storage and stream helpers are called.
require=original.require
_BASE_DESCRIPTOR=HeterogeneousCircuitConfiguration.__dict__["max_delay"]
_BUILTIN_MAX=builtins.max


def _unpatched(circuit=None,arm=None,descriptor=None):
    # The exact original module resolves max through builtins; never leave
    # an instrumentation global behind or patch the original base getter.
    require("max" not in vars(circuit_module) and builtins.max is _BUILTIN_MAX
            and type(_BASE_DESCRIPTOR) is property
            and HeterogeneousCircuitConfiguration.__dict__["max_delay"] is _BASE_DESCRIPTOR
            and cache._ORIGINAL_MAX_DELAY is _BASE_DESCRIPTOR
            and circuit_module.HeterogeneousCircuitConfiguration is HeterogeneousCircuitConfiguration
            and _BASE_DESCRIPTOR.fget.__globals__ is vars(circuit_module),
            "untimed original delay instrumentation not restored")
    if circuit is not None:
        owner=type(circuit._config)
        require(arm in (BASELINE,CANDIDATE)
                and owner.__dict__.get("max_delay") is descriptor
                and type(descriptor) is property,
                "untimed private delay instrumentation not restored")


def _validate_binding(c,cfg,arm,descriptor):
    _unpatched(c,arm,descriptor)
    cls=PreparedLearningCircuit if arm==BASELINE else cache.DelayMaxCacheLearningCPU
    require(type(c) is cls and c._projection_mode==MODE
            and c._recheck_configuration is False and c._flat_history is False
            and c._skip_zero_reward is True and c._validation_mode=="reference"
            and c._compiled_learning is None and c._compiled_projection is None
            and c._compiled_dynamics is None,
            "unreviewed prepared learning arm")
    require(c._config is c._bound_config and c._config is not cfg
            and (type(c._config) is HeterogeneousCircuitConfiguration if arm==BASELINE else
                 type(c._config).__base__ is HeterogeneousCircuitConfiguration)
            and (descriptor is _BASE_DESCRIPTOR if arm==BASELINE else descriptor is not _BASE_DESCRIPTOR),
            "original or private configuration ownership differs")
    g=c._config.connectivity
    require(g is not cfg.connectivity and type(c._learner) is DelayedThreeFactorSTDP
            and c._learner.graph is g and type(cfg.delay_steps) is tuple
            and c._config.delay_steps is cfg.delay_steps and c._learner.delays is cfg.delay_steps
            and c._learner.max_delay==4 and c._config.max_delay==4
            and c._learner.budget is not None
            and c._config.excitatory_budget_nS==cfg.excitatory_budget_nS
            and g.device.type=="cpu" and g.dtype==torch.float32,
            "owned graph, learner or immutable delay binding differs")
    # No other overriding experimental guard or numerical path.
    for name in ("_check_static_graph","_validate_checkpoint","_simulate_body","_run_tensor_chunk"):
        require(getattr(c,name).__func__ is getattr(PreparedFixedCircuit,name),
                "unexpected prepared guard or numerical override")
    require(c.simulate.__func__ is PreparedLearningCircuit.simulate,
            "unexpected public learning entry point")
    for name,guard,dtype in zip(original.GRAPH_FIELDS,c._graph_guard,
                              (torch.int64,torch.int64,torch.float32,torch.bool),strict=True):
        t=getattr(g,name)
        require(t.dtype==guard.dtype==dtype and t.device.type==guard.device.type=="cpu"
                and t.shape==guard.shape and t.numel()==g.edge_count,
                "original full-width guard metadata differs")
        original._compare(t,getattr(cfg.connectivity,name),exact=True)
        original._compare(t,guard,exact=True)
    original._compare(c._weight_sign_guard,torch.signbit(g.weights_nS),exact=True)
    c._check_static_graph()


def _prepare(clock,cfg,arm,*,timed):
    clock.check()
    _unpatched()
    require(arm in (BASELINE,CANDIDATE),"unknown delay measurement arm")
    cls=PreparedLearningCircuit if arm==BASELINE else cache.DelayMaxCacheLearningCPU
    if timed:
        start=time.perf_counter_ns()
    c=cls(cfg,projection_mode=MODE,dynamics_mode="eager",learning_mode="eager",
          validation_mode="reference",skip_zero_reward=True,recheck_configuration=False,
          flat_history=False)
    elapsed=time.perf_counter_ns()-start if timed else None
    clock.check()
    require(not timed or (type(elapsed) is int and elapsed>0),"invalid preparation sample")
    descriptor=type(c._config).__dict__.get("max_delay")
    _validate_binding(c,cfg,arm,descriptor)
    return c,descriptor,elapsed


def _graphs(c):
    g=c._config.connectivity
    return (tuple(getattr(g,k) for k in original.GRAPH_FIELDS),
            c._graph_guard,c._weight_sign_guard)


def _storage_pair(base,candidate,n):
    original._compare(_graphs(base),_graphs(candidate),exact=True)
    left,right=original._storage(base),original._storage(candidate)
    result={BASELINE:left,CANDIDATE:right,
            "actual_removed_unique_backing_bytes":
                left["four_category_subtotal"]-right["four_category_subtotal"],
            "canonical_and_original_guard_values_exact":True,
            "python_object_overhead_measured":False,
            "allocator_rss_peak_or_traffic_measured":False}
    require(exact_equal(result,expected_storage(n)),"retained original backing changed")
    return result


@contextmanager
def _config_scan_probe(c,arm,descriptor):
    # Patch ONLY the original configuration module's name resolution and,
    # for the candidate, its exact private class getter. No global builtin
    # change, Mock argument histories, learner instrumentation or timing.
    _unpatched(c,arm,descriptor)
    owner=type(c._config)
    bound=c._config.delay_steps
    counts={"scans":0,"hits":0,"maxima":[]}

    def tracked_max(*args,**kwargs):
        value=_BUILTIN_MAX(*args,**kwargs)
        if len(args)==1 and args[0] is bound:
            require(kwargs=={"default":1} and type(value) is int and value==4,
                    "unexpected original config maximum request")
            counts["scans"]+=1
            counts["maxima"].append(value)
        return value

    def tracked_candidate(obj):
        require(obj is c._config and obj.delay_steps is bound
                and HeterogeneousCircuitConfiguration.__dict__["max_delay"] is _BASE_DESCRIPTOR
                and type(obj) is owner,"candidate cache does not match exact private binding")
        scans=counts["scans"]
        value=descriptor.fget(obj)  # the real candidate getter
        require(counts["scans"]==scans and type(value) is int and value==4,
                "candidate fell back to a scan or wrong maximum")
        counts["hits"]+=1
        counts["maxima"].append(value)
        return value

    try:
        with patch.object(circuit_module,"max",tracked_max,create=True):
            if arm==CANDIDATE:
                with patch.object(owner,"max_delay",property(tracked_candidate)):
                    yield counts
            else:
                require(arm==BASELINE,"unknown original scan arm")
                yield counts
    finally:
        _unpatched(c,arm,descriptor)


def _diagnostic(clock,c,cfg,drive,signal,checkpoint,n,arm,descriptor):
    clock.check()
    _validate_binding(c,cfg,arm,descriptor)
    before_graph=original._digest(_graphs(c))
    before_storage=original._storage(c)
    require(exact_equal(before_storage,retained_storage(n)),"diagnostic backing differs")
    start_sha=original._digest(checkpoint)
    input_sha=(original._digest(drive),original._digest(signal))
    # Initial restoration and all serialization are deliberately OUTSIDE
    # each individual spy; config tuple identity is shared by these paths.
    state=original._restore(checkpoint,cfg,PREFIX)
    chunk_steps=[];starts=[];ends=[];scans=[];hits=[];observed=[]
    checkpoint_hashes=[]
    for begin in (0,CHUNK):
        count=drive[begin:begin+CHUNK].shape[0]
        previous=state.to_sections(cfg)
        step=state.neuron.logical_step
        require(count==CHUNK and step==PREFIX+begin,"diagnostic input continuation differs")
        with _config_scan_probe(c,arm,descriptor) as result:
            out=original._simulate(clock,c,drive[begin:begin+CHUNK],
                                   signal[begin:begin+CHUNK],state)
        _unpatched(c,arm,descriptor)
        # The second actual public call receives precisely the first returned
        # native state; this is not two unrelated calls from the same prefix.
        original._preserve(state,previous,cfg)
        state=out.final_state
        require(state.neuron.logical_step==step+count,"diagnostic final logical step differs")
        chunk_steps.append(count);starts.append(step);ends.append(state.neuron.logical_step)
        scans.append(result["scans"]);hits.append(result["hits"]);observed.extend(result["maxima"])
        checkpoint_hashes.append(original._digest(state.to_sections(cfg)))
        del out
    one=delay_scan_plan(cfg.connectivity.edge_count,0,1)
    expect=one["original_config_tuple_scans"]
    require(scans==([expect,expect] if arm==BASELINE else [0,0])
            and hits==([0,0] if arm==BASELINE else [expect,expect])
            and observed==[4]*(2*expect),
            "actual per-continuation delay scans/hits differ")
    _validate_binding(c,cfg,arm,descriptor)
    require(original._digest(_graphs(c))==before_graph
            and exact_equal(original._storage(c),before_storage)
            and original._digest(checkpoint)==start_sha
            and (original._digest(drive),original._digest(signal))==input_sha,
            "diagnostic changed graph, storage or input")
    clock.check()
    e=cfg.connectivity.edge_count
    return {"separate_disposable_preparation":True,
            "continued_chunk_steps":chunk_steps,
            "chunk_start_logical_steps":starts,"chunk_end_logical_steps":ends,
            "observed_configuration_tuple_scans_per_chunk":scans,
            "observed_candidate_cache_hits_per_chunk":hits,"observed_max_delay":observed[0],
            "source_level_logical_tuple_entries_visited":sum(scans)*e,
            "modeled_original_tuple_entries_per_two_chunk_stream":
                delay_scan_plan(e,0,2)["original_tuple_entries_visited"],
            "same_tuple_identity_and_original_descriptor":True,
            "restores_and_checkpoint_serialization_outside_instrumentation":True,
            "initial_and_middle_checkpoint_preserved":True,
            "canonical_and_original_guard_unchanged":True,
            "patches_removed_after_each_chunk":True,"start_checkpoint_sha256":start_sha,
            "middle_checkpoint_sha256":checkpoint_hashes[0],"final_checkpoint_sha256":checkpoint_hashes[1],
            "graph_guard_digest_sha256":before_graph}


def _case(clock,p,n,regime,index):
    cfg,drive,signal,start,reference,digest,all_drive,all_signal=original._workload(clock,n,regime)
    require(exact_equal(cfg.excitatory_budget_nS,expected_budget_nS(n)),
            "frozen workload configured budget differs")
    offset=index%2
    order=ordered_pairs(2,offset)[0]
    diagnostics={};discarded=[]
    for arm in order:
        d,descriptor,_elapsed=_prepare(clock,cfg,arm,timed=False)
        require(_elapsed is None,"diagnostic preparation was timed")
        discarded.append(weakref.ref(d))
        diagnostics[arm]=_diagnostic(clock,d,cfg,drive,signal,start,n,arm,descriptor)
        del d,descriptor
    # No diagnostic prepared instance or patch remains at measured prep.
    gc.collect()
    require(all(r() is None for r in discarded),"diagnostic circuit not released")
    del discarded
    _unpatched()
    clock.check()

    circuits={};descriptors={};prep={}
    for arm in order:
        circuits[arm],descriptors[arm],prep[arm]=_prepare(clock,cfg,arm,timed=True)
    base,candidate=circuits[BASELINE],circuits[CANDIDATE]
    require(all(c.config_fingerprint==digest["configuration_fingerprint"] for c in circuits.values()),
            "prepared configuration fingerprint differs")
    storage=_storage_pair(base,candidate,n)
    graph_digest=original._digest(_graphs(base))
    require(original._digest(_graphs(candidate))==graph_digest,"arm graph guard digest differs")

    # Full original independent reference and exact pair/split/cross parity
    # before any timing; no scan instrumentation on these prepared instances.
    final,parity=original._parity(clock,cfg,drive,signal,start,reference,base,candidate)
    pins={"start_checkpoint_sha256":digest["start_checkpoint_sha256"],
          "middle_checkpoint_sha256":parity["middle_checkpoint_sha256"],
          "final_checkpoint_sha256":parity["final_checkpoint_sha256"],
          "graph_guard_digest_sha256":graph_digest}
    require(exact_equal(diagnostics,{arm:expected_diagnostic(n,arm,pins)
                     for arm in (BASELINE,CANDIDATE)}),
            "disposable diagnostic differs from ordinary parity checkpoint or graph")
    activity=parity["measured_activity"]
    require(all(activity[k]>0 for k in ("emitted_spikes","changed_batch_edges_from_start",
                "nonzero_arrival_trace_final","nonzero_post_trace_final","nonzero_eligibility_final")),
            "actual learning nonvacuity failed")
    require(activity["reward_nonzero_steps"]==2
            and exact_equal(activity["configured_budget_nS"],expected_budget_nS(n)),
            "frozen reward or budget differs")

    warmup=[]
    for pair in ordered_pairs(p.warmups,offset):
        for arm in pair:
            _unpatched(circuits[arm],arm,descriptors[arm])
            original._timed_stream(clock,circuits[arm],drive,signal,start,final,cfg)
            _unpatched(circuits[arm],arm,descriptors[arm])
        warmup.append(list(pair))
    samples={BASELINE:[],CANDIDATE:[]};measured=[]
    for pair in ordered_pairs(p.repeats,offset):
        for arm in pair:
            _unpatched(circuits[arm],arm,descriptors[arm])
            samples[arm].append(original._timed_stream(clock,circuits[arm],drive,signal,start,final,cfg))
            _unpatched(circuits[arm],arm,descriptors[arm])
        measured.append(list(pair))
    for arm in (BASELINE,CANDIDATE):
        _validate_binding(circuits[arm],cfg,arm,descriptors[arm])
        require(original._digest(_graphs(circuits[arm]))==graph_digest,
                "measured stream modified canonical graph or original guard")
    require(exact_equal(_storage_pair(base,candidate,n),storage),"retained backing varied during stream")
    require(cfg.fingerprint()==digest["configuration_fingerprint"]
            and original._digest(all_drive)==digest["full_stimulus_sha256"]
            and original._digest(all_signal)==digest["full_reward_sha256"]
            and original._digest(drive)==digest["timed_stimulus_sha256"]
            and original._digest(signal)==digest["timed_reward_sha256"]
            and original._digest(start)==digest["start_checkpoint_sha256"],
            "frozen measured configuration or input changed")
    clock.check()
    return {"neurons":n,"edges":cfg.connectivity.edge_count,"stimulus_profile":regime,
            "comparison":COMPARISON,"own_original_projection_mode":MODE,"arms":dict(ARMS),
            "never_combined":True,"input_and_start_pins":digest,"storage":storage,
            "delay_diagnostic":diagnostics,"exact_original_engine_and_binding_checks":True,
            "graph_guard_digest_sha256":graph_digest,"parity":parity,
            "single_preparation_ns_not_distribution":prep,"preparation_order":list(order),
            "warmup_order_discarded":warmup,"measured_pair_order":measured,
            "every_stream_full_final_and_start_checkpoint_exact":True,
            "timing":paired_distribution(samples[BASELINE],samples[CANDIDATE])}


def _runtime():
    return {"python":sys.version.split()[0],"torch":str(torch.__version__),
            "numpy":str(numpy.__version__),"system":platform.system(),"release":platform.release(),
            "machine":platform.machine(),"processor":platform.processor() or "unknown",
            "cpu_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
            "device":"cpu","dtype":"float32","cuda_build":torch.version.cuda,
            "hip_build":getattr(torch.version,"hip",None)}


def run(profile):
    p=plan(profile)
    require(torch.get_default_dtype()==torch.float32,"original float32 workload required")
    if profile=="screen":
        require(str(torch.__version__)=="2.16.0+cpu" and str(numpy.__version__)=="2.6.0"
                and torch.version.cuda is None and getattr(torch.version,"hip",None) is None
                and platform.system()=="Linux" and platform.machine()=="x86_64"
                and sys.version_info[:2]==(3,12),"screen requires reviewed Linux CPU-only build")
    else:
        require(str(torch.__version__) in REVIEWED_SMOKE_TORCH,"unreviewed smoke Torch build")
    previous=torch.get_num_threads()
    clock=original._Budget(p)
    try:
        torch.set_num_threads(THREADS)
        require(torch.get_num_threads()==THREADS,"cannot enforce CPU thread budget")
        validate_runtime_metadata(_runtime(),profile)
        _unpatched()
        rows=[]
        for n in p.sizes:
            for regime in p.regimes:
                rows.append(_case(clock,p,n,regime,len(rows)))
        require(len(rows)==len(p.sizes)*len(p.regimes)
                and clock.steps==p.max_simulated_outer_steps,"incomplete frozen row or step coverage")
        if "sparse" in p.regimes:
            for n in p.sizes:
                activity={r["stimulus_profile"]:r["parity"]["measured_activity"]
                          for r in rows if r["neurons"]==n}
                require(exact_equal(activity["sparse"]["configured_budget_nS"],
                                    activity["stress"]["configured_budget_nS"])
                        and activity["sparse"]["emitted_spikes"]<activity["stress"]["emitted_spikes"],
                        "actual sparse activity contrast differs")
        clock.check()
        _unpatched()
        return {"schema":SCHEMA,"status":"completed","profile":profile,
                "timing_measurement_claim_allowed":p.measurement_claim_allowed,
                "source_base_commit":BASE_COMMIT,"source_base_tree":BASE_TREE,
                "existing_source_blob_pins":dict(SOURCE_BLOBS),
                "measurement_source_sha256":measurement_hashes(ROOT),
                "runtime":_runtime(),"configuration":configuration(p,clock.steps),
                "rows":rows,"scope":list(SCOPE)}
    finally:
        torch.set_num_threads(previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("smoke","screen"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    threads=torch.get_num_threads()
    result=run(args.profile)
    require(torch.get_num_threads()==threads,"CPU thread count not restored")
    _unpatched()
    wire=(json.dumps(result,indent=2,allow_nan=False)+"\n").encode("utf-8")
    require(len(wire)<=MAX_RAW_BYTES,"delay measurement receipt byte cap")
    validate_receipt(wire,args.profile,measurement_hashes(ROOT))
    with args.output.open("xb") as out:
        out.write(wire)
    print("completed",args.profile,len(result["rows"]),"delay-cache matched rows")


if __name__=="__main__":
    main()
