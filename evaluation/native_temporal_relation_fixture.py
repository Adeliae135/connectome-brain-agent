"""Prospective exact graph and independent input renderer for relation v1.

Source only. No generated TASK/HELD instances, graph construction, simulation,
training or scoring on import. Actual owner must separately authorize the
sealed plan, source pins, backend and data roles before invoking functions.
The deliberately artificial engineering graph is NOT a fitted human circuit.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import struct

import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters,ConductanceSynapseParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.plasticity.eligibility_traces import ThreeFactorSTDPParameters
from core.execution.receipt_bound_learning import (
    fingerprint,digest_ok,identity,integer,checked_config,tensor_id,
)
from evaluation.native_temporal_relation_plan import (
    PROTOCOL,TRAIN_SEEDS,TRAIN_ARMS,ACTIONS,TrainSlot,EvaluatorRecipe,InputCommitment,
    memoryless_signature,require,
)
from evaluation.native_temporal_relation_authority import (
    action_command_digest,quiet_reward_command_digest,
)

# Ordered neurons and edge tuples are the exact preregistered hypothesis.
NEURON_IDS=('context-A','context-B','relay-A','relay-B','query-A','query-B',
            'conjunction-00','conjunction-01','conjunction-10','conjunction-11',
            'choice-SAME','choice-DIFFERENT','endogenous-inhibitor',
            'observed-action-SAME','observed-action-DIFFERENT','observed-distractor')
EDGE_ROWS=(
    (0,2,100,1,False),(1,3,100,1,False),(2,0,100,7,False),(3,1,100,7,False),
    (2,12,100,8,False),(3,12,100,8,False),(12,2,100,16,True),(12,3,100,16,True),
    (0,6,30,1,False),(0,7,30,1,False),(1,8,30,1,False),(1,9,30,1,False),
    (4,6,30,1,False),(4,8,30,1,False),(5,7,30,1,False),(5,9,30,1,False),
    (6,10,5,1,False),(6,11,5,1,False),(7,10,5,1,False),(7,11,5,1,False),
    (8,10,5,1,False),(8,11,5,1,False),(9,10,5,1,False),(9,11,5,1,False),
    (13,10,100,1,False),(14,11,100,1,False),
    (15,6,5,1,False),(15,7,5,1,False),(15,8,5,1,False),(15,9,5,1,False),
)
RECURRENCE_CUT=(2,3)
INHIBITORY_CUT=(6,7)
CHOICE_EDGES=tuple(range(16,24))
WINDOW=8
N=16


def neuron_parameters():
    return AdExParameters(capacitance_pF=10.,exponential_threshold_mV=0.)


def synapse_parameters():
    return ConductanceSynapseParameters(excitatory_reversal_mV=0.,
        inhibitory_reversal_mV=-120.,excitatory_decay_ms=.1,inhibitory_decay_ms=.1)


def learning_parameters():
    return ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,tau_eligibility_ms=10.,
                                     learning_rate=1.,weight_min=0.,weight_max=200.)


def initial_relation_source(plan_sha,source_bundle_sha,seed,arm,source_id,mapping_version):
    """Expected actor-owned provenance, not approval by hash alone."""
    require(digest_ok(plan_sha) and digest_ok(source_bundle_sha) and seed in TRAIN_SEEDS
            and arm in TRAIN_ARMS+('initial-fixed',) and identity(source_id)
            and identity(mapping_version),'independently sealed relation provenance')
    return fingerprint({'schema':'relation-initial-native-source-v1','protocol':PROTOCOL,
                       'plan':plan_sha,'source_bundle':source_bundle_sha,'seed':seed,'arm':arm,
                       'source_id':source_id,'mapping_version':mapping_version,
                       'ordered_graph':EDGE_ROWS,'ordered_neurons':NEURON_IDS})


def relation_configuration(provenance):
    """Initial exact CPU FP32 native graph; no simulation or learning."""
    require(digest_ok(provenance),'exact preapproved relation provenance')
    pre,post,weights,delays,polarity=zip(*EDGE_ROWS)
    graph=SparseConnectivity(torch.tensor(pre,dtype=torch.int64,device='cpu'),
                             torch.tensor(post,dtype=torch.int64,device='cpu'),
                             torch.tensor(weights,dtype=torch.float32,device='cpu'),
                             torch.tensor(polarity,dtype=torch.bool,device='cpu'),N,N)
    neurons=HeterogeneousAdExConfiguration(NEURON_IDS,tuple(neuron_parameters() for _ in NEURON_IDS))
    c=HeterogeneousCircuitConfiguration(neurons,graph,delays,.2,substeps=1,
        conductance=synapse_parameters(),provenance_fingerprint=provenance,
        plasticity_parameters=learning_parameters(),excitatory_budget_nS=None)
    return verify_relation_configuration(c,provenance,initial=True)


def verify_relation_configuration(configuration,provenance,*,initial):
    """Exact fixed geometry/rule; inherited excitatory weights alone vary."""
    require(type(initial) is bool,'relation configuration role')
    c=checked_config(configuration,provenance,WINDOW); g=c.connectivity
    require(g.n_pre==g.n_post==N and g.edge_count==len(EDGE_ROWS)==30
            and c.neurons.neuron_ids==NEURON_IDS
            and c.neurons.parameters==tuple(neuron_parameters() for _ in NEURON_IDS)
            and c.dt_ms==.2 and c.substeps==1 and c.conductance==synapse_parameters()
            and c.plasticity_parameters==learning_parameters() and c.excitatory_budget_nS is None,
            'exact preregistered relation geometry/rule')
    pre,post,w,delay,inh=zip(*EDGE_ROWS)
    require(tuple(g.pre_indices.tolist())==pre and tuple(g.post_indices.tolist())==post
            and tuple(c.delay_steps)==delay and tuple(g.is_inhibitory.tolist())==inh,
            'exact ordered relation edges, polarity, delay')
    expected=torch.tensor(w,dtype=torch.float32,device='cpu')
    words=g.weights_nS.view(torch.int32); ew=expected.view(torch.int32)
    require(torch.equal(words[g.is_inhibitory],ew[g.is_inhibitory])
            and bool(((g.weights_nS>=0.)&(g.weights_nS<=200.)).all())
            and (not initial or torch.equal(words,ew)),'initial/inherited relation weights')
    return c


@dataclass(frozen=True)
class RawCurrent:
    """Immutable input-only raw little-endian FP32 cells, no target or outcome."""
    steps: int
    raw: bytes

    def digest(self):
        require(integer(self.steps,1,32) and type(self.raw) is bytes
                and len(self.raw)==4*self.steps*N,'exact raw observed current backing')
        values=struct.unpack('<'+str(self.steps*N)+'f',self.raw)
        require(all(math.isfinite(v) and 0.<=v<=5000. for v in values),'current range')
        return fingerprint({'dtype':'torch.float32','shape':[self.steps,1,N],
                            'raw_sha256':sha256(self.raw).hexdigest()})

    def tensor(self):
        h=self.digest()
        t=torch.tensor(struct.unpack('<'+str(self.steps*N)+'f',self.raw),
                       dtype=torch.float32,device='cpu').reshape(self.steps,1,N).clone()
        require(tensor_id(t,(self.steps,1,N),torch.float32)==h,'actual renderer tensor identity')
        return t


def literal_observation(steps,events):
    """Exact sparse observed pulses; independent raw layout, no native state."""
    require(integer(steps,1,32) and type(events) is tuple,'observed input geometry')
    raw=bytearray(4*steps*N); locations=set()
    for tick,neuron,amplitude in events:
        require(integer(tick,0,steps-1) and integer(neuron,0,N-1)
                and type(amplitude) is int and amplitude in (4500,4750,5000)
                and (tick,neuron) not in locations,'observed pulse outside declared geometry')
        locations.add((tick,neuron))
        struct.pack_into('<f',raw,4*(tick*N+neuron),amplitude)
    result=RawCurrent(steps,bytes(raw))
    result.digest()
    return result


@dataclass(frozen=True)
class TrainCommand:
    """Manufactured environment command; no label or reward."""
    sequence: int
    kind: str
    symbol: int | None
    choice: str | None


def scheduled_command(slot,sequence):
    require(type(slot) is TrainSlot,'externally sealed TRAIN slot')
    slot.validate()
    require(integer(sequence,0,slot.reward_sequence),'TRAIN observation chronology')
    if sequence==0:
        return TrainCommand(sequence,'context',slot.context,None)
    if sequence<slot.delay//WINDOW:
        return TrainCommand(sequence,'wait',None,None)
    if sequence==slot.delay//WINDOW:
        return TrainCommand(sequence,'query',slot.query,None)
    if sequence==slot.action_sequence:
        return TrainCommand(sequence,'applied-choice',None,slot.exploration_action)
    require(sequence==slot.reward_sequence,'quiet reward sequence')
    return TrainCommand(sequence,'reward-quiet',None,None)


def command_digest(task_id,command):
    require(identity(task_id) and type(command) is TrainCommand,'typed manufactured command')
    if command.kind=='applied-choice':
        return action_command_digest(task_id,command.choice)
    if command.kind=='reward-quiet':
        return quiet_reward_command_digest(task_id)
    require(command.kind in ('context','wait','query'),'declared observed TRAIN command')
    return fingerprint({'schema':'relation-observation-command-v1','task_id':task_id,
                        'sequence':command.sequence,'kind':command.kind,'symbol':command.symbol})


def expected_train_observation(slot,command):
    """Pure independent reference for observed input/efference bytes.

    This is not an executed command or a recovered numerical trace.
    No outcome or truth label is calculated here.
    """
    require(type(command) is TrainCommand and command==scheduled_command(slot,command.sequence),
            'foreign applied manufactured command')
    kind=command.kind
    if kind=='context':
        events=((0,command.symbol,5000),)
    elif kind=='query':
        events=((0,4+command.symbol,5000),)
    elif kind=='applied-choice':
        events=((0,13 if command.choice=='SAME' else 14,5000),)
    else:
        events=()
    return literal_observation(WINDOW,events)


class SyntheticRelationEnvironment:
    """Actor-owned deterministic manufactured command application.

    Not a live world API. A successful invocation actually changes this
    environment's observed context/query/answer state once, emits its
    observed input buffer, and advances its local command clock.
    Only actor owner may access the true outcome.
    """
    def __init__(self,slot):
        require(type(slot) is TrainSlot,'independent synthetic environment slot')
        slot.validate()
        self._slot=slot; self._next=0; self._context=None; self._query=None
        self._answer=None; self._failed=False

    def apply(self,command):
        require(not self._failed and type(command) is TrainCommand
                and command==scheduled_command(self._slot,self._next),
                'synthetic command order/identity')
        try:
            if command.kind=='context':
                require(self._context is None,'context already applied')
                self._context=command.symbol
                actual=TrainCommand(self._next,'context',self._context,None)
                events=((0,self._context,5000),)
            elif command.kind=='wait':
                require(self._context is not None and self._query is None,'actual context/wait state')
                actual=TrainCommand(self._next,'wait',None,None); events=()
            elif command.kind=='query':
                require(self._context is not None and self._query is None,'actual context/query state')
                self._query=command.symbol
                actual=TrainCommand(self._next,'query',self._query,None)
                events=((0,4+self._query,5000),)
            elif command.kind=='applied-choice':
                require(self._query is not None and self._answer is None,'actual query/choice state')
                self._answer=command.choice
                actual=TrainCommand(self._next,'applied-choice',None,self._answer)
                events=((0,13 if self._answer=='SAME' else 14,5000),)
            else:
                require(command.kind=='reward-quiet' and self._answer is not None,
                        'actual action before reward quiet observation')
                actual=TrainCommand(self._next,'reward-quiet',None,None); events=()
            raw=literal_observation(WINDOW,events)
            require(raw==expected_train_observation(self._slot,actual),'actual environment observation mismatch')
            self._next+=1
            return actual,raw
        except BaseException:
            self._failed=True
            raise

    def true_feedback(self,actual_answer):
        require(not self._failed and self._next==self._slot.reward_sequence+1
                and actual_answer==self._answer and self._context in (0,1) and self._query in (0,1),
                'actual applied context/query/answer feedback state')
        return 1. if self._answer==('SAME' if self._context==self._query else 'DIFFERENT') else -1.


@dataclass(frozen=True)
class RenderedCase:
    """Evaluator runner sees only this commitment and raw observed bytes."""
    commitment: InputCommitment
    current: RawCurrent

    def validate(self):
        require(type(self.commitment) is InputCommitment and type(self.current) is RawCurrent,
                'input-only rendered case')
        self.commitment.validate()
        require(self.current.steps==self.commitment.steps
                and self.current.digest()==self.commitment.current_digest,
                'rendered immutable current identity')


def render_evaluator_case(recipe):
    """Evaluator-owner ONLY. Never invoke in trainer or ordinary CI.

    This function renders an independently approved recipe when the actual
    experiment is later authorized; never generates a recipe list or label.
    """
    require(type(recipe) is EvaluatorRecipe,'independent evaluator recipe')
    recipe.validate()
    events=tuple((0,i,recipe.context_pA) for i in recipe.context)
    if recipe.query is not None:
        events+=((recipe.delay,4+recipe.query,recipe.query_pA),)
    if recipe.distractor_step is not None:
        events+=((recipe.distractor_step,15,5000),)
    current=literal_observation(recipe.steps,events)
    result=RenderedCase(InputCommitment(recipe.case_id(),recipe.input_signature(),current.digest(),
                                       recipe.steps,recipe.query_step),current)
    result.validate()
    return result


def verify_evaluator_case(recipe,case):
    """External deterministic reference check before the manifest is sealed."""
    require(type(case) is RenderedCase,'evaluator input-only case')
    case.validate()
    require(case==render_evaluator_case(recipe),'actual renderer differs from independent recipe')


def memoryless_evaluator_case(recipe,normal):
    """Fresh query-only exact observed suffix; no invented absent query."""
    verify_evaluator_case(recipe,normal)
    start=recipe.delay*4*N
    current=RawCurrent(4,normal.current.raw[start:start+4*4*N])
    h=current.digest(); row=normal.commitment
    result=RenderedCase(InputCommitment(row.case_id,memoryless_signature(row,h),h,4,
                                       0 if row.query_step is not None else None),current)
    result.validate()
    return result
