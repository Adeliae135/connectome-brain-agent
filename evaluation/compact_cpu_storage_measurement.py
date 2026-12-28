"""CPU-only exact retained storage comparisons, independent baseline per opt-in mode.

No default promotion or large run. Screen requires reviewed free CPU access;
smoke is only tiny correctness/orchestration, not performance evidence.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

# Exact existing source files, not a total transitive import/environment proof.
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/__init__.py": "8f135acb6a6300987414104e8924a502d2c62814",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/event_driven_conductance.py": "39083c69d1c43fac2da7ffea4b03de06c08fcab0",
    "core/_legacy/event_driven_runtime.py": "66ea23039ce828317be477a5072314c3b3a34f1f",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/neuron_dynamics.py": "752e7b01f881c04ed00b516e99e15cddfd7f0de2",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/neuron_dynamics.py": "e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/event_driven_conductance.py": "c0fdfdf641c552062060173bfd12af740253e2e7",
    "core/execution/event_driven_runtime.py": "bb8e6b973d7e245d9459fcaae7f8705d25c157a9",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/__init__.py": "611654d7f130c5a3f7c8e987afeded9958fbedf8",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/compact_active_learning_group_plan.py": "7826ad37959d09b542abd2ea24d0442514e8b840",
    "evaluation/compact_active_learning_group_storage.py": "109732214692df2fd969846c2cb6e2a802d17712",
    "evaluation/compact_graph_guard_plan.py": "801f0beae8b50244bf54fd2d84a2bc8e334d0581",
    "evaluation/compact_graph_guard_storage.py": "9cec894afecec2a665cebf1c33641a59f448bc61",
    "evaluation/fused_active_projection_benchmark.py": "94883ddf5702c17d7683a2f129dff5ace3b085ca",
    "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
    "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
    "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5"
}

def verify_source_pins(root):
    for name, expected in SOURCE_BLOBS.items():
        raw = (Path(root)/name).read_bytes()
        got = hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if got != expected:
            raise RuntimeError("storage measurement source pin mismatch: "+name)


verify_source_pins(Path(__file__).resolve().parents[1])

import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState, simulate_heterogeneous_circuit
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from evaluation.compact_active_learning_group_storage import CompactActiveLearningGroups, unique_projection_storage_bytes
from evaluation.compact_graph_guard_storage import CompactGraphGuardLearningCPU, unique_guard_storage_bytes, unique_canonical_graph_bytes
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_learning_scaling import _stream
from evaluation.compact_cpu_storage_measurement_plan import (
    BASE_COMMIT, BASE_TREE, SEED, PREFIX, STEPS, CHUNK, EDGES_PER_CELL, THREADS, TILE,
    COMPARISONS, BASELINE, CANDIDATE, plan, ordered_pairs, paired_distribution,
)

FIELDS = ("voltage_mV", "adaptation_pA", "spikes", "excitatory_current_pA", "inhibitory_current_pA")
GRAPH_FIELDS = ("pre_indices", "post_indices", "weights_nS", "is_inhibitory")
CATEGORIES = ("group_projection", "global_projection", "graph_guard_and_sign", "canonical_graph")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class _Budget:
    def __init__(self, p):
        self.deadline = time.monotonic()+p.internal_seconds
        self.steps = 0
        self.limit = p.max_simulated_outer_steps

    def check(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("small CPU storage probe reached internal deadline")

    def count_steps(self, n):
        self.check()
        self.steps += n
        require(self.steps <= self.limit, "unreviewed simulation work")


def _raw(t):
    require(torch.is_tensor(t) and t.device.type == "cpu", "CPU tensor required")
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _digest(value):
    """Typed structure, raw native CPU bytes including signed-zero tensor bits."""
    h = hashlib.sha256()
    def write(raw):
        h.update(len(raw).to_bytes(8,"little")); h.update(raw)
    def add(v):
        if torch.is_tensor(v):
            write(b"tensor")
            write(str(v.dtype).encode())
            write(json.dumps(list(v.shape),separators=(",",":")).encode())
            write(bytes(_raw(v).tolist()))
        elif isinstance(v,dict):
            write(b"dict"); write(str(len(v)).encode())
            require(all(type(k) is str for k in v), "unexpected checkpoint keys")
            for k in sorted(v):
                add(k); add(v[k])
        elif isinstance(v,(tuple,list)):
            write(type(v).__name__.encode()); write(str(len(v)).encode())
            for x in v: add(x)
        else:
            require(v is None or type(v) in (int,float,str,bool), "unexpected checkpoint metadata")
            write(type(v).__name__.encode())
            write(json.dumps(v,allow_nan=False,separators=(",",":")).encode())
    add(value)
    return h.hexdigest()


def _compare(a,b,*,exact):
    require(type(a) is type(b), "checkpoint/trace type differs")
    if torch.is_tensor(a):
        require(a.dtype==b.dtype and a.shape==b.shape and a.device==b.device and a.device.type=="cpu",
                "checkpoint/trace tensor metadata differs")
        if exact or not a.is_floating_point():
            require(torch.equal(_raw(a),_raw(b)), "checkpoint/trace tensor bytes differ")
        else:
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-3)
    elif isinstance(a,dict):
        require(a.keys()==b.keys(), "checkpoint fields differ")
        for k in a: _compare(a[k],b[k],exact=exact)
    elif isinstance(a,(tuple,list)):
        require(len(a)==len(b), "checkpoint sequence differs")
        for x,y in zip(a,b,strict=True): _compare(x,y,exact=exact)
    else:
        require(a==b and (type(a) is not float or _digest(a)==_digest(b)),
                "checkpoint metadata differs")


def _check_trace(a,b,cfg,*,exact):
    for field in FIELDS: _compare(getattr(a,field),getattr(b,field),exact=exact)
    _compare(a.final_state.to_sections(cfg),b.final_state.to_sections(cfg),exact=exact)


def _restore(sections,cfg,step):
    s=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=step)
    _compare(s.to_sections(cfg),sections,exact=True)
    return s


def _simulate(budget,circuit,drive,signal,start):
    budget.count_steps(drive.shape[0])
    out=circuit.simulate(drive,initial_state=start,modulator=signal)
    budget.check()
    return out


def _ref(budget,cfg,drive,signal,start=None):
    budget.count_steps(drive.shape[0])
    out=simulate_heterogeneous_circuit(cfg,drive,initial_state=start,modulator=signal)
    budget.check()
    return out


def _preserve(state,snapshot,cfg):
    _compare(state.to_sections(cfg),snapshot,exact=True)


def _unique_storage(tensors):
    keys=set()
    for t in tensors:
        if t is None: continue
        require(torch.is_tensor(t) and t.device.type=="cpu", "expected retained CPU tensor")
        storage=t.untyped_storage()
        size=int(storage.nbytes())
        require(t.is_contiguous() and t.storage_offset()==0 and size==t.numel()*t.element_size(),
                "non-tight retained backing")
        if size:
            ptr=int(storage.data_ptr())
            require(ptr>0,"unavailable nonempty CPU storage")
            keys.add((str(t.device),ptr,size))
    return keys


def _storage(circuit):
    g=circuit._config.connectivity
    categories=dict(
        group_projection=_unique_storage([t for group in circuit._groups for t in group[2:]]
                         + [t for pair in circuit._outgoing for t in pair]),
        global_projection=_unique_storage((circuit._fused_index,circuit._global_order,circuit._global_ptr)),
        graph_guard_and_sign=_unique_storage((*circuit._graph_guard,circuit._weight_sign_guard)),
        canonical_graph=_unique_storage(getattr(g,k) for k in GRAPH_FIELDS),
    )
    all_keys=set()
    for keys in categories.values():
        require(not(all_keys & keys),"retained storage category alias")
        all_keys.update(keys)
    # Also reject distinct storage keys whose underlying CPU byte ranges overlap.
    by_device={}
    for device,ptr,size in all_keys: by_device.setdefault(device,[]).append((ptr,ptr+size))
    for ranges in by_device.values():
        ranges.sort()
        require(all(b[0]>=a[1] for a,b in zip(ranges,ranges[1:])),
                "retained storage byte-range overlap")
    amounts={name:sum(k[2] for k in keys) for name,keys in categories.items()}
    require(amounts["group_projection"]==unique_projection_storage_bytes(circuit) and
            amounts["graph_guard_and_sign"]==unique_guard_storage_bytes(circuit) and
            amounts["canonical_graph"]==unique_canonical_graph_bytes(circuit),
            "independent retained storage receipts disagree")
    amounts["four_category_subtotal"]=sum(amounts.values())
    return amounts


def _check_storage(name,base,candidate,edges):
    a,b=_storage(base),_storage(candidate)
    drop="group_projection" if name=="active_csr_group_copies" else "graph_guard_and_sign"
    removed=12*edges if drop=="group_projection" else 8*edges
    require(a["canonical_graph"]==b["canonical_graph"]==21*edges,"canonical bytes differ")
    require(a["graph_guard_and_sign"]==22*edges,"unexpected original guard bytes")
    require(all(a[k]-b[k]==(removed if k==drop else 0) for k in CATEGORIES),
            "unreviewed retained storage change")
    require(a["four_category_subtotal"]-b["four_category_subtotal"]==removed,
            "retained subtotal mismatch")
    require(candidate.released_tensor_references(),"removed tensor still retained")
    if drop=="group_projection":
        require(a["global_projection"]==b["global_projection"]==0,"unexpected global projection")
        receipt=candidate.storage_receipt()
        require(receipt["actual_before_unique_storage_bytes"]==a[drop] and
                receipt["actual_after_unique_storage_bytes"]==b[drop] and
                receipt["actual_removed_unique_storage_bytes"]==removed,"group receipt mismatch")
    else:
        require(a["group_projection"]==b["group_projection"]==0,"unexpected group projection")
        require(a["global_projection"]==b["global_projection"]==4*(2*edges+base._config.connectivity.n_pre+1),
                "unexpected original global i32 projection storage")
        receipt=candidate.storage_receipt()
        require(receipt["actual_old_unique_guard_bytes"]==a[drop] and
                receipt["actual_new_unique_guard_bytes"]==b[drop] and
                receipt["actual_removed_unique_guard_bytes"]==removed,"guard receipt mismatch")
    return {BASELINE:a,CANDIDATE:b,"removed_category":drop,
            "actual_removed_unique_backing_bytes":removed,
            "candidate_existing_receipt":receipt}


def _prepare(budget,cfg,name,mode,arm):
    budget.check()
    start=time.perf_counter_ns()
    if arm==BASELINE:
        c=PreparedLearningCircuit(cfg,projection_mode=mode)
        expected=PreparedLearningCircuit
    elif name=="active_csr_group_copies" and arm==CANDIDATE:
        c=CompactActiveLearningGroups(cfg,projection_mode=mode)
        expected=CompactActiveLearningGroups
    elif name=="fused_i32_endpoint_guards" and arm==CANDIDATE:
        c=CompactGraphGuardLearningCPU(cfg,projection_mode=mode,tile=TILE)
        expected=CompactGraphGuardLearningCPU
    else:
        raise AssertionError("unknown comparison arm")
    elapsed=time.perf_counter_ns()-start
    budget.check()
    require(type(c) is expected and c._projection_mode==mode and elapsed>0,
            "comparison scope/preparation clock invalid")
    return c,elapsed


def _parity(budget,cfg,drive,signal,checkpoint,reference,base,candidate):
    """Untimed full traces, full split and cross-restored checkpoints; exact within pair."""
    originals={}
    for arm,c in ((BASELINE,base),(CANDIDATE,candidate)):
        start=_restore(checkpoint,cfg,PREFIX)
        originals[arm]=_simulate(budget,c,drive,signal,start)
        _preserve(start,checkpoint,cfg)
        _check_trace(originals[arm],reference,cfg,exact=False)
    a,b=originals[BASELINE],originals[CANDIDATE]
    _check_trace(a,b,cfg,exact=True)
    require(a.final_state.neuron.logical_step==PREFIX+STEPS,"wrong measured final step")
    final=a.final_state.to_sections(cfg)
    left={}
    middle={}
    for arm,c in ((BASELINE,base),(CANDIDATE,candidate)):
        start=_restore(checkpoint,cfg,PREFIX)
        left[arm]=_simulate(budget,c,drive[:CHUNK],signal[:CHUNK],start)
        middle[arm]=left[arm].final_state.to_sections(cfg)
        _preserve(start,checkpoint,cfg)
    _check_trace(left[BASELINE],left[CANDIDATE],cfg,exact=True)
    for arm,other,c in ((BASELINE,CANDIDATE,base),(CANDIDATE,BASELINE,candidate)):
        restored=_restore(middle[other],cfg,PREFIX+CHUNK)
        tail=_simulate(budget,c,drive[CHUNK:],signal[CHUNK:],restored)
        for field in FIELDS:
            combined=torch.cat((getattr(left[arm],field),getattr(tail,field)))
            _compare(combined,getattr(originals[arm],field),exact=True)
        _compare(tail.final_state.to_sections(cfg),final,exact=True)
        _preserve(restored,middle[other],cfg)
        _preserve(left[arm].final_state,middle[arm],cfg)
    # Input checkpoint initial weight values (not base graph zero-step weights).
    start=_restore(checkpoint,cfg,PREFIX)
    p=a.final_state.plasticity
    initial=start.plasticity
    require(p is not None and initial is not None,"not a learned checkpoint")
    mask=cfg.connectivity.is_inhibitory
    _compare(p.weights_nS[:,mask],initial.weights_nS[:,mask],exact=True)
    changed=int((p.weights_nS!=initial.weights_nS).count_nonzero())
    spikes=int(a.spikes.sum())
    activity={"emitted_spikes":spikes,"spike_fraction":spikes/a.spikes.numel(),
              "changed_batch_edges_from_start":changed,
              "nonzero_arrival_trace_final":int(p.arrival_trace.count_nonzero()),
              "nonzero_post_trace_final":int(p.post_trace.count_nonzero()),
              "nonzero_eligibility_final":int(p.eligibility.count_nonzero()),
              "configured_budget_nS":cfg.excitatory_budget_nS,
              "reward_nonzero_steps":int(signal.count_nonzero())}
    return final,{"full_same_mode_trace_and_checkpoint_exact":True,
                  "full_independent_reference_existing_tolerances":True,
                  "split_checkpoint_exact":True,"cross_restore_exact":True,
                  "spike_comparisons_same_mode":a.spikes.numel(),
                  "analog_comparisons_same_mode":sum(getattr(a,f).numel() for f in FIELDS if f!="spikes"),
                  "middle_checkpoint_sha256":_digest(middle[BASELINE]),
                  "final_checkpoint_sha256":_digest(final),
                  "inhibitory_weights_unchanged":True,
                  "measured_activity":activity}


def _timed_stream(budget,c,drive,signal,checkpoint,final,cfg):
    start=_restore(checkpoint,cfg,PREFIX)
    # Reuse the original full public streaming helper, binding only its initial
    # state. All subsequent chunks receive the helper's returned checkpoint.
    def call(current,*,initial_state=None,modulator=None):
        budget.check()
        trace=c.simulate(current,initial_state=start if initial_state is None else initial_state,
                         modulator=modulator)
        budget.check()
        return trace
    budget.count_steps(STEPS)
    t=time.perf_counter_ns()
    got=_stream(call,drive,signal,CHUNK)
    elapsed=time.perf_counter_ns()-t
    budget.check()
    require(elapsed>0,"invalid elapsed timer")
    # Outside timing: whole canonical state, signed-zero included, every sample.
    _preserve(got,final,cfg)
    _preserve(start,checkpoint,cfg)
    return elapsed


def _workload(budget,n,regime):
    device=torch.device("cpu")
    base,all_drive,reward,cap=learning_workload(n,PREFIX+STEPS,device,edges_per_neuron=EDGES_PER_CELL)
    cfg,all_signal=condition(base,reward,cap,"competitive")
    if regime=="sparse":
        # Existing fused-active sparse-drive recipe: 50 pA background and
        # every third step a deterministic stride-101 pulse (100000 pA).
        drive=torch.full_like(all_drive,50.)
        for step in range(0,drive.shape[0],3):
            drive[step,0,(step//3)%101::101]=100000.
        all_drive=drive
    else:
        require(regime=="stress","unknown stimulus regime")
    g=cfg.connectivity
    require(all_drive.shape==(PREFIX+STEPS,1,n) and all_signal.shape==(PREFIX+STEPS,1)
            and g.edge_count==n*EDGES_PER_CELL and cfg.dt_ms==.2 and cfg.substeps==2 and cfg.max_delay==4 and
            g.device.type==all_drive.device.type==all_signal.device.type=="cpu"
            and g.dtype==all_drive.dtype==all_signal.dtype==torch.float32,
            "workload outside frozen shape/device/precision")
    fingerprint=cfg.fingerprint()
    drive,signal=all_drive[PREFIX:],all_signal[PREFIX:]
    first=_ref(budget,cfg,all_drive[:PREFIX],all_signal[:PREFIX])
    checkpoint=first.final_state.to_sections(cfg)
    digest={"configuration_fingerprint":fingerprint,
            "full_stimulus_sha256":_digest(all_drive),
            "full_reward_sha256":_digest(all_signal),
            "timed_stimulus_sha256":_digest(drive),"timed_reward_sha256":_digest(signal),
            "start_checkpoint_sha256":_digest(checkpoint)}
    initial=_restore(checkpoint,cfg,PREFIX)
    reference=_ref(budget,cfg,drive,signal,initial)
    _preserve(initial,checkpoint,cfg)
    return cfg,drive,signal,checkpoint,reference,digest,all_drive,all_signal


def _case(budget,p,n,regime,index):
    cfg,drive,signal,start,reference,digest,all_drive,all_signal=_workload(budget,n,regime)
    rows=[]
    for i,(name,mode,bytes_per_edge) in enumerate(COMPARISONS):
        # Alternate construction and order across cases/candidates; balanced
        # AB/BA within every warmup and retained distribution.
        offset=(index+i)%2
        order=ordered_pairs(2,offset)[0]
        circuits={}; prep={}
        for arm in order:
            circuits[arm],prep[arm]=_prepare(budget,cfg,name,mode,arm)
        base,candidate=circuits[BASELINE],circuits[CANDIDATE]
        require(all(c.config_fingerprint==digest["configuration_fingerprint"] for c in circuits.values()),
                "prepared fingerprint differs")
        storage=_check_storage(name,base,candidate,cfg.connectivity.edge_count)
        require(storage["actual_removed_unique_backing_bytes"]==bytes_per_edge*cfg.connectivity.edge_count,
                "storage plan differs")
        final,parity=_parity(budget,cfg,drive,signal,start,reference,base,candidate)
        actual=parity["measured_activity"]
        if regime=="stress":
            require(actual["emitted_spikes"]>0 and actual["changed_batch_edges_from_start"]>0
                    and actual["nonzero_arrival_trace_final"]>0
                    and actual["nonzero_post_trace_final"]>0
                    and actual["nonzero_eligibility_final"]>0, "stress learning nonvacuity not established")
        warmup=[]
        for pair in ordered_pairs(p.warmups,offset):
            for arm in pair:
                _timed_stream(budget,circuits[arm],drive,signal,start,final,cfg)
            warmup.append(list(pair))
        samples={BASELINE:[],CANDIDATE:[]}
        measured=[]
        for pair in ordered_pairs(p.repeats,offset):
            for arm in pair:
                samples[arm].append(_timed_stream(budget,circuits[arm],drive,signal,start,final,cfg))
            measured.append(list(pair))
        require(_check_storage(name,base,candidate,cfg.connectivity.edge_count)==storage,
                "retained storage changed during run")
        require(cfg.fingerprint()==digest["configuration_fingerprint"] and
                _digest(all_drive)==digest["full_stimulus_sha256"] and
                _digest(all_signal)==digest["full_reward_sha256"] and
                _digest(drive)==digest["timed_stimulus_sha256"] and
                _digest(signal)==digest["timed_reward_sha256"] and
                _digest(start)==digest["start_checkpoint_sha256"],"frozen inputs/checkpoint changed")
        rows.append({"neurons":n,"edges":cfg.connectivity.edge_count,"stimulus_profile":regime,
                     "comparison":name,"own_original_projection_mode":mode,
                     "never_combined":True,"input_and_start_pins":digest,"storage":storage,
                     "single_preparation_ns_not_distribution":prep,"preparation_order":list(order),
                     "parity":parity,"warmup_order_discarded":warmup,"measured_pair_order":measured,
                     "every_stream_full_final_and_start_checkpoint_exact":True,
                     "timing":paired_distribution(samples[BASELINE],samples[CANDIDATE])})
        del base,candidate,circuits
        budget.check()
    return rows


def run(profile="smoke"):
    p=plan(profile)
    previous=torch.get_num_threads()
    require(torch.get_default_dtype()==torch.float32,"requires original float32 default workload")
    clock=_Budget(p)
    try:
        torch.set_num_threads(THREADS)
        require(torch.get_num_threads()==THREADS,"cannot hold CPU thread budget")
        rows=[]
        for n in p.sizes:
            for regime in p.regimes:
                rows.extend(_case(clock,p,n,regime,len(rows)//len(COMPARISONS)))
        expected=len(p.sizes)*len(p.regimes)*len(COMPARISONS)
        require(len(rows)==expected and clock.steps==p.max_simulated_outer_steps,
                "incomplete row/work coverage")
        if "sparse" in p.regimes:
            for n in p.sizes:
                for name,_,_ in COMPARISONS:
                    ao=[x["parity"]["measured_activity"] for x in rows
                         if x["neurons"]==n and x["comparison"]==name and x["stimulus_profile"]=="stress"]
                    bo=[x["parity"]["measured_activity"] for x in rows
                         if x["neurons"]==n and x["comparison"]==name and x["stimulus_profile"]=="sparse"]
                    require(len(ao)==len(bo)==1 and bo[0]["emitted_spikes"]<ao[0]["emitted_spikes"],
                            "different actual activity regimes not established")
        clock.check()
        return {"schema":"compact_cpu_storage_measurement_v1","status":"completed",
                "profile":profile,"timing_measurement_claim_allowed":p.measurement_claim_allowed,
                "source_base_commit":BASE_COMMIT,"source_base_tree":BASE_TREE,"existing_source_blob_pins":SOURCE_BLOBS,
                "measurement_source_sha256":{name:hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()
                    for name in ("compact_cpu_storage_measurement.py","compact_cpu_storage_measurement_plan.py")},
                "runtime":{"python":sys.version.split()[0],"torch":str(torch.__version__),
                           "system":platform.system(),"release":platform.release(),
                           "machine":platform.machine(),"processor":platform.processor() or "unknown",
                           "cpu_threads":torch.get_num_threads(),"torch_interop_threads":torch.get_num_interop_threads(),
                           "device":"cpu","dtype":"float32"},
                "configuration":{"seed":SEED,"prefix_steps":PREFIX,"timed_steps":STEPS,"chunk_steps":CHUNK,
                    "dt_ms":.2,"substeps":2,"batch":1,"edges_per_neuron":EDGES_PER_CELL,
                    "sizes":list(p.sizes),"regimes":list(p.regimes),"rule":"competitive",
                    "warmups_per_arm":p.warmups,"repeats_per_arm":p.repeats,"guard_tile":TILE,
                    "all_simulated_outer_steps":clock.steps,"internal_deadline_seconds":p.internal_seconds},
                "rows":rows,"scope":["Independent own-mode baselines; not an additive or combined experiment.",
                    "Retained explicit backing storage only, excluding complete circuit, allocator, RSS and peaks.",
                    "Preparation single sample separately; small warmed CPU full-learning chunk time only.",
                    "Exact checkpoint metadata/tensor bytes within a pair; existing reference float tolerance only.",
                    "No default, promotion/speed threshold, biological equivalence, large or GPU claim."] }
    finally:
        torch.set_num_threads(previous)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("smoke","screen"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error("output already exists")
    original_threads=torch.get_num_threads()
    result=run(args.profile)
    require(torch.get_num_threads()==original_threads,"CPU thread count not restored")
    wire=json.dumps(result,indent=2,allow_nan=False)+"\n"
    with args.output.open("x",encoding="utf-8") as f: f.write(wire)
    print("completed",args.profile,len(result["rows"]),"independent matched rows")


if __name__=="__main__":
    main()
