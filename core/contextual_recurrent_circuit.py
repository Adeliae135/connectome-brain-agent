"""Opt-in, read-only spike-context prediction on the existing recurrent circuit.

The sidecar observes actual output spikes after the existing circuit step.
It never changes sensory routing, synaptic delivery, plasticity, rewards, or
neuron dynamics. A reserved code represents confirmed silent steps; it is
not a neuron, and predictions are diagnostic until a separately validated
feedback policy is developed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping,Any
import torch
from core.memory.context_sequence_memory import (
    ContextSequenceConfig,ContextSequenceMemory,ContextSequenceState,ContextObservation,
)
from core.recurrent_predictive_conductance_circuit import (
    RecurrentPredictiveConductanceCircuit,RecurrentPredictiveConductanceState,
    RecurrentPredictiveConductanceResult,
)

@dataclass(frozen=True)
class ContextualRecurrentState:
    circuit:RecurrentPredictiveConductanceState
    contexts:tuple[ContextSequenceState,...]

@dataclass(frozen=True)
class ContextualRecurrentResult:
    circuit:RecurrentPredictiveConductanceResult
    patterns:tuple[tuple[int,...],...]
    observations:tuple[ContextObservation,...]

class ContextualRecurrentCircuit:
    def __init__(self,circuit:RecurrentPredictiveConductanceCircuit,config:ContextSequenceConfig):
        if not isinstance(circuit,RecurrentPredictiveConductanceCircuit):raise TypeError("recurrent circuit required")
        self.circuit=circuit
        self.neurons=circuit.recurrent_connectivity.n_post
        if config.features!=self.neurons+1:raise ValueError("feature count must include explicit silence code")
        self.memory=ContextSequenceMemory(config)

    def _validate(self,state):
        if not isinstance(state,ContextualRecurrentState):raise TypeError("contextual state required")
        if state.circuit.config_fingerprint!=self.circuit.config_fingerprint:raise ValueError("circuit configuration mismatch")
        batch=state.circuit.sensory.conductance.voltage_mV.shape[0]
        if type(state.contexts) is not tuple or not 1<=batch<=64 or len(state.contexts)!=batch:raise ValueError("context batch mismatch")
        # Bound aggregate state, not merely each stream.
        c=self.memory.config
        if batch*c.max_transitions*(c.context_length+1)*c.max_active>8_000_000:raise ValueError("context batch storage limit")
        for s in state.contexts:
            self.memory._validate(s)
            if s.step!=state.circuit.logical_step:raise ValueError("context/circuit logical steps differ")

    def initial_state(self,batch_size):
        if type(batch_size) is not int or not 1<=batch_size<=64:raise ValueError("batch bound")
        c=self.memory.config
        if batch_size*c.max_transitions*(c.context_length+1)*c.max_active>8_000_000:raise ValueError("context batch storage limit")
        s=ContextualRecurrentState(self.circuit.initial_state(batch_size),tuple(self.memory.initial_state() for _ in range(batch_size)))
        self._validate(s);return s

    def _patterns(self,event_indices,spikes,batch):
        if (not isinstance(event_indices,torch.Tensor) or event_indices.dtype!=torch.int64
            or event_indices.ndim!=2 or event_indices.shape[1]!=2
            or not isinstance(spikes,torch.Tensor) or spikes.dtype!=torch.bool or spikes.shape!=(event_indices.shape[0],)
            or spikes.device!=event_indices.device):
            raise ValueError("malformed sparse neural event indices")
        if len(event_indices)>batch*self.neurons:raise ValueError("event index count exceeds population")
        rows=event_indices.detach().cpu().tolist()
        if len(rows)!=len({tuple(row) for row in rows}) or any(not 0<=b<batch or not 0<=i<self.neurons for b,i in rows):
            raise ValueError("duplicate or invalid neural event index")
        observed=[[] for _ in range(batch)]
        for (b,i),fired in zip(rows,spikes.detach().cpu().tolist(),strict=True):
            if fired:observed[b].append(i)
        result=tuple(tuple(sorted(p)) if p else (self.neurons,) for p in observed)
        for p in result:self.memory._pattern(p)
        return result

    def step(self,actual_features,state,*,step_index,dt_ms,learn_context=True,reset_context_streams=(),**kwargs):
        self._validate(state)
        if type(learn_context) is not bool:raise ValueError("learn_context must be bool")
        batch=len(state.contexts)
        if (type(reset_context_streams) is not tuple
            or any(type(i) is not int or not 0<=i<batch for i in reset_context_streams)
            or len(set(reset_context_streams))!=len(reset_context_streams)):
            raise ValueError("invalid context episode boundaries")
        # The underlying circuit is the sole source of spikes and state.
        next_circuit,result=self.circuit.step(actual_features,state.circuit,step_index=step_index,dt_ms=dt_ms,**kwargs)
        patterns=self._patterns(result.neural.event_indices,result.neural.spikes,batch)
        next_contexts=[];observations=[]
        for i,(s,p) in enumerate(zip(state.contexts,patterns,strict=True)):
            if i in reset_context_streams:s=self.memory.begin_episode(s)
            t,o=self.memory.observe(p,s,step_index=step_index,learn=learn_context)
            next_contexts.append(t);observations.append(o)
        next_state=ContextualRecurrentState(next_circuit,tuple(next_contexts));self._validate(next_state)
        return next_state,ContextualRecurrentResult(result,patterns,tuple(observations))

    def to_sections(self,state):
        self._validate(state)
        return {"circuit":state.circuit.to_sections(),"contextual_recurrent":{"version":1,
            "circuit_fingerprint":self.circuit.config_fingerprint,
            "memory_fingerprint":self.memory.fingerprint,
            "contexts":[self.memory.to_sections(s) for s in state.contexts]}}

    def restore_state(self,sections:Mapping[str,Any]):
        try:
            if set(sections)!={"circuit","contextual_recurrent"}:raise ValueError("unexpected checkpoint sections")
            m=sections["contextual_recurrent"]
            if set(m)!={"version","circuit_fingerprint","memory_fingerprint","contexts"} or type(m["version"]) is not int or m["version"]!=1:raise ValueError("invalid checkpoint schema")
            if m["circuit_fingerprint"]!=self.circuit.config_fingerprint or m["memory_fingerprint"]!=self.memory.fingerprint:raise ValueError("checkpoint configuration mismatch")
            if type(m["contexts"]) is not list or not 1<=len(m["contexts"])<=64:raise ValueError("invalid context count")
            c=self.memory.config
            if len(m["contexts"])*c.max_transitions*(c.context_length+1)*c.max_active>8_000_000:raise ValueError("checkpoint capacity")
            s=ContextualRecurrentState(self.circuit.restore_state(sections["circuit"]),tuple(self.memory.from_sections(v) for v in m["contexts"]))
            self._validate(s);return s
        except (KeyError,TypeError,AttributeError) as exc:raise ValueError("invalid contextual recurrent checkpoint") from exc
