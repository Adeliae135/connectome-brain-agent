"""Bounded actual CPU Torch fixed-weight quiet-span proof, not a runtime API.

A certificate is local to one synchronous invocation with controlled,
deterministic CPU Torch, exact reference source and immutable snapshot.
No production defaults, learning integration, GPU or timing claims.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha1
from pathlib import Path

import torch

from core.adaptive_dynamics import AdExParameters, AdExState, ConductanceState, ConductanceSynapseParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron
from core.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState, SECTION as NEURON_SECTION
from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, HeterogeneousCircuitState,
    HeterogeneousCircuitTrace, SECTION as CIRCUIT_SECTION,
    simulate_heterogeneous_circuit,
)
from core.sparse_connectivity import SparseConnectivity

ROOT=Path(__file__).resolve().parents[1]
MAX_PHASE=16
MAX_STEPS=256
MAX_NEURONS=64
MAX_EDGES=256
MAX_BATCH=4
MAX_SUBSTEPS=16
MAX_STEP=2**63-1
TRACE_FIELDS=("voltage_mV","adaptation_pA","spikes",
              "excitatory_current_pA","inhibitory_current_pA")
GRAPH_FIELDS=("pre_indices","post_indices","weights_nS","is_inhibitory")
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
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0"
}


def verify_sources(root=ROOT):
    for path,want in SOURCE_BLOBS.items():
        raw=(root/path).read_bytes()
        if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=want:
            raise RuntimeError("quiet-span actual source drift: "+path)


def clone(t):
    return t.detach().clone().contiguous()


def bitwise_tensor(a,b):
    if not (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype==b.dtype
            and a.shape==b.shape and a.device==b.device and a.layout==b.layout==torch.strided):
        return False
    # Compare bytes rather than numerical equality (signed zeros matter).
    return bool(torch.equal(a.detach().contiguous().view(torch.uint8),
                            b.detach().contiguous().view(torch.uint8)))


def same_tree(a,b):
    if torch.is_tensor(a) or torch.is_tensor(b):return bitwise_tensor(a,b)
    if type(a) is not type(b):return False
    if type(a) is dict:return a.keys()==b.keys() and all(same_tree(a[k],b[k]) for k in a)
    if type(a) in (tuple,list):return len(a)==len(b) and all(same_tree(x,y) for x,y in zip(a,b))
    return a==b


def same_state_except_step(origin,next_sections,want_step):
    if set(origin)!={NEURON_SECTION,CIRCUIT_SECTION} or set(next_sections)!=set(origin):
        return False
    # The only omitted state is the same validated logical_step in both
    # exact known sections. All unknown schema or missing fields reject.
    if any(type(next_sections[k].get("logical_step")) is not int
           or next_sections[k]["logical_step"]!=want_step for k in origin):
        return False
    return all(same_tree({n:v for n,v in origin[k].items() if n!="logical_step"},
                         {n:v for n,v in next_sections[k].items() if n!="logical_step"})
               for k in origin)


def positive_zero(t):
    return bool((t==0).all() and not torch.signbit(t).any())


def controlled_cpu():
    # No environment change here. Tests explicitly enter and restore the
    # deterministic, single-threaded, non-autocast environment.
    # Version-compatible with torch>=2.3; refuse CPU autocast rather
    # than silently certify arithmetic under an unexpected dtype policy.
    try:cpu_autocast=torch.is_autocast_enabled("cpu")
    except TypeError:cpu_autocast=torch.is_autocast_cpu_enabled()
    return (torch.get_num_threads()==1 and torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled()
            and not torch.is_autocast_enabled() and not cpu_autocast
            and not torch.is_inference_mode_enabled())


@dataclass(frozen=True)
class Result:
    trace:HeterogeneousCircuitTrace
    evaluated_reference_steps:int
    replayed_logical_steps:int


def _refuse_or_validate_inputs(config,state,current):
    if type(config) is not HeterogeneousCircuitConfiguration or type(state) is not HeterogeneousCircuitState:
        raise ValueError("actual reference configuration/state required")
    if config.plasticity_parameters is not None or state.plasticity is not None:
        return "learning_requires_regular_runtime"
    graph=config.connectivity
    if (type(graph) is not SparseConnectivity or graph.device.type!="cpu" or
            graph.dtype not in (torch.float32,torch.float64)):
        return "unsupported_reference_backend"
    if not controlled_cpu():return "uncertain_cpu_execution_mode"
    if (type(config.neurons) is not HeterogeneousAdExConfiguration
            or type(config.conductance) is not ConductanceSynapseParameters
            or any(type(k) is not AdExParameters for k in config.neurons.parameters)
            or type(state.neuron) is not HeterogeneousAdExRuntimeState
            or type(state.neuron.neuron) is not AdExState
            or type(state.synapse) is not ConductanceState):
        return "uncertain_reference_type"
    if not (type(current) is torch.Tensor and current.layout==torch.strided
            and current.device==graph.device and current.dtype==graph.dtype
            and not current.requires_grad and current.ndim==3
            and 1<=current.shape[0]<=MAX_STEPS and 1<=current.shape[1]<=MAX_BATCH
            and 1<=current.shape[2]<=MAX_NEURONS and current.shape[2]==graph.n_pre
            and graph.edge_count<=MAX_EDGES and 1<=config.max_delay<=MAX_PHASE
            and 1<=config.substeps<=MAX_SUBSTEPS and torch.isfinite(current).all()):
        raise ValueError("bounded actual reference current/configuration required")
    tensors=[current,*(getattr(graph,k) for k in GRAPH_FIELDS),
             state.neuron.neuron.voltage_mV,state.neuron.neuron.adaptation_pA,
             state.synapse.excitatory_nS,state.synapse.inhibitory_nS,
             state.pending_excitatory_nS,state.pending_inhibitory_nS]
    if any(type(t) is not torch.Tensor or t.layout!=torch.strided or
           not t.is_contiguous() or t.requires_grad for t in tensors):
        return "uncertain_reference_tensor_layout"
    shape=tuple(current.shape[1:])
    queue_shape=(config.max_delay,*shape)
    if (type(state.neuron.logical_step) is not int or not 0<=state.neuron.logical_step<=MAX_STEP
            or state.neuron.logical_step+current.shape[0]>MAX_STEP
            or any(t.shape!=shape for t in tensors[5:9])
            or any(t.shape!=queue_shape for t in tensors[9:11])):
        raise ValueError("bounded state time/shape mismatch")
    state.validate(config)
    if current.shape[0]<=config.max_delay:return "no_steps_beyond_full_phase_witness"
    if not positive_zero(current):return "drive_not_canonical_zero_for_entire_span"
    if not all(positive_zero(t) for t in (state.synapse.excitatory_nS,state.synapse.inhibitory_nS)):
        return "stored_conductance_not_canonical_zero"
    if not all(positive_zero(t) for t in (state.pending_excitatory_nS,state.pending_inhibitory_nS)):
        return "pending_ring_not_canonical_empty"
    if bool(torch.signbit(graph.weights_nS).any()):return "noncanonical_weight_zero"
    return None


@torch.no_grad()
def attempt_quiet_span(config,state,current,*,modulator=None):
    """Return (Result or None, reason), never an unqualified fallback result.

    Only the caller's controlled test invocation may use the result.
    No cross-call, cross-device or checkpoint certificate cache; rejected
    calls leave the caller's state, graph and input untouched. We do not
    handle concurrent or reentrant mutation of these inputs.
    """
    verify_sources()
    if modulator is not None:return None,"modulation_requires_regular_runtime"
    reason=_refuse_or_validate_inputs(config,state,current)
    if reason is not None:return None,reason
    orig=state.to_sections(config)
    original_fingerprint=config.fingerprint()
    g=config.connectivity
    original_graph={k:clone(getattr(g,k)) for k in GRAPH_FIELDS}
    # Copy exact static config and all raw graph tensors; no mutable caller
    # input becomes an implicit shared binding.
    cfg=replace(deepcopy(config),connectivity=SparseConnectivity(
        original_graph["pre_indices"].clone(),original_graph["post_indices"].clone(),
        original_graph["weights_nS"].clone(),original_graph["is_inhibitory"].clone(),
        g.n_pre,g.n_post))
    drive=clone(current)
    start=state.neuron.logical_step
    if cfg.fingerprint()!=original_fingerprint:
        raise RuntimeError("snapshot configuration differs")
    def unchanged():
        verify_sources()
        if not controlled_cpu():raise RuntimeError("CPU execution mode changed during witness")
        if (config.fingerprint()!=original_fingerprint or cfg.fingerprint()!=original_fingerprint
                or not same_tree(orig,state.to_sections(config))
                or not bitwise_tensor(current,drive)
                or any(not bitwise_tensor(getattr(g,k),original_graph[k]) or
                       not bitwise_tensor(getattr(cfg.connectivity,k),original_graph[k])
                       for k in GRAPH_FIELDS)):
            raise RuntimeError("reference binding/input/state changed during witness")
    live=HeterogeneousCircuitState.from_sections(orig,cfg,expected_logical_step=start)
    # Every phase is a genuine actual reference invocation with full
    # configuration/state validation, not a mirrored or approximate step.
    phase=[]
    for i in range(cfg.max_delay):
        actual=simulate_heterogeneous_circuit(cfg,drive[i:i+1],initial_state=live)
        s=actual.final_state.to_sections(cfg)
        if bool(actual.spikes.any()):
            unchanged()
            return None,"spontaneous_or_other_spike_under_zero_input"
        if not same_state_except_step(orig,s,start+i+1):
            unchanged()
            return None,"nonstationary_actual_reference_state"
        for name in TRACE_FIELDS:
            if name!="spikes" and not bool(torch.isfinite(getattr(actual,name)).all()):
                unchanged();return None,"nonfinite_actual_reference_trace"
        phase.append(tuple(clone(getattr(actual,name)) for name in TRACE_FIELDS))
        live=actual.final_state
    unchanged()
    # Replay witnessed analog/spike values, preserving negative zero and
    # allocating independent output tensors. No fabrication of zero currents.
    outputs=[torch.cat([phase[i%cfg.max_delay][j].clone() for i in range(drive.shape[0])],dim=0)
             for j in range(len(TRACE_FIELDS))]
    final_sections=deepcopy(orig)
    for section in (CIRCUIT_SECTION,NEURON_SECTION):
        final_sections[section]["logical_step"]=start+drive.shape[0]
    final=HeterogeneousCircuitState.from_sections(
        final_sections,cfg,expected_logical_step=start+drive.shape[0])
    final.validate(config)
    if not same_state_except_step(orig,final.to_sections(config),start+drive.shape[0]):
        raise AssertionError("replayed final state differs")
    unchanged()
    result=HeterogeneousCircuitTrace(*outputs,final)
    return Result(result,cfg.max_delay,drive.shape[0]-cfg.max_delay),"certified_actual_reference_span"


def initial_state(config,batch=2,step=0):
    graph=config.connectivity
    neural=HeterogeneousAdExNeuron(config.neurons).initial_state(batch,device=graph.device,dtype=graph.dtype)
    zero=torch.zeros((batch,graph.n_pre),device=graph.device,dtype=graph.dtype)
    pending=torch.zeros(config.pending_shape(batch),device=graph.device,dtype=graph.dtype)
    learner=config.learner()
    state=HeterogeneousCircuitState(
        HeterogeneousAdExRuntimeState.capture(neural,configuration=config.neurons,
            logical_step=step,dt_ms=config.dt_ms,substeps=config.substeps),
        ConductanceState(zero.clone(),zero.clone()),pending.clone(),pending.clone(),
        config.fingerprint(),learner.initial_state(batch) if learner is not None else None)
    state.validate(config)
    return state


def fixture(dtype,*,stationary=True,empty=False):
    # Deliberately engineered numerical stationarity; not physiological
    # parameter calibration. FP32 and FP64 fixtures are separate.
    cap=1e9 if dtype==torch.float32 else 1e20
    default=AdExParameters(capacitance_pF=cap,adaptation_coupling_nS=0.) if stationary else AdExParameters()
    params=tuple(replace(default,resting_potential_mV=v) for v in (-65.,-63.,-62.))
    nc=HeterogeneousAdExConfiguration(("proof:0","proof:1","proof:2"),params)
    e=[] if empty else [(0,1,.5,False,1),(1,2,.75,False,3),
                         (2,0,.25,True,4),(0,2,.2,False,2)]
    graph=SparseConnectivity(
        torch.tensor([x[0] for x in e],dtype=torch.int64),
        torch.tensor([x[1] for x in e],dtype=torch.int64),
        torch.tensor([x[2] for x in e],dtype=dtype),
        torch.tensor([x[3] for x in e],dtype=torch.bool),3,3)
    return HeterogeneousCircuitConfiguration(nc,graph,tuple(x[4] for x in e),.2)


def compare_traces(a,b,config):
    return (all(bitwise_tensor(getattr(a,k),getattr(b,k)) for k in TRACE_FIELDS)
            and same_tree(a.final_state.to_sections(config),b.final_state.to_sections(config)))
