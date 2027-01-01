"""Prospective native excitatory recurrent temporal readout.

Manufactured CPU pilot with feedforward inhibition only; not a closed E/I circuit.

No ANN SSM call, live agent, actor, reward inference or mixed checkpoint.
The existing receipt learner is the sole native commit/authority boundary.
"""
from dataclasses import dataclass

import torch

from core.execution.receipt_bound_learning import (
    ReceiptBoundLearningSession, NATIVE, CIRCUIT, fields, need,
    digest_ok, identity, integer, fingerprint, trace_payload_id,
    check_precision,
)

WINDOW=4
NEURON_IDS=('context-a','context-b','relay-a','relay-b','cue','output-a','output-b','inhibitory')
N=len(NEURON_IDS)
MAPPING='receipt-temporal-recurrent-v1'
READOUT_OFFSET=1
OUTPUT_A=5
OUTPUT_B=6
CURRENT_SCALE_PA=1000.
MAX_CURRENT_PA=100000.


@dataclass(frozen=True)
class TemporalContract:
    authority_id: str
    session_id: str
    source_id: str
    synthetic_source_sha256: str
    native_config_fingerprint: str

    def scope(self):
        need(all(identity(x) for x in (self.authority_id,self.session_id,self.source_id))
             and digest_ok(self.synthetic_source_sha256)
             and digest_ok(self.native_config_fingerprint),'manufactured temporal contract')
        return fingerprint({
            'schema':'receipt-bound-synthetic-v1','authority':self.authority_id,
            'session':self.session_id,'source':self.source_id,'mapping':MAPPING,
            'provenance':self.synthetic_source_sha256,'config':self.native_config_fingerprint,
            'window':WINDOW,'dtype':'float32','device':'cpu','batch':1,
        })


@dataclass(frozen=True,eq=False)
class TemporalWindow:
    native_anchor: str
    logical_step: int
    trace_digest: str
    features: torch.Tensor
    # Caller-owned mutable features and trace tensors, not an immutable
    # payload. The ledger's canonical digest remains authoritative and
    # does not change if the caller edits its copies. This is not a
    # recovered trace, live session update or checkpoint.
    trace: dict


def _window_entry(record,contract,sequence,experience_digest,current_digest):
    fields(record,{'scope','ledger','native'})
    need(record['scope']==contract.scope() and type(record['ledger']) is list
         and len(record['ledger'])==sequence+1,'temporal ledger scope/clock')
    native=record['native']
    need(native[CIRCUIT]['config_fingerprint']==contract.native_config_fingerprint
         and native[CIRCUIT]['logical_step']==(sequence+1)*WINDOW
         and native[NATIVE]['logical_step']==(sequence+1)*WINDOW
         and tuple(native[NATIVE]['neuron_ids'])==NEURON_IDS
         and native[NATIVE]['voltage_mV'].shape==(1,N),
         'temporal native geometry/clock')
    entry=record['ledger'][-1]
    fields(entry,{'experience','outcome','native_after','trace'})
    ex=entry['experience']
    need(fingerprint(ex)==experience_digest and ex['current']==current_digest
         and ex['seq']==sequence and ex['step']==sequence*WINDOW
         and ex['role']=='TRAIN' and digest_ok(entry['trace']),
         'exact temporal observation/trace binding')
    return entry


def _readout(owned):
    """Fixed four lanes: actual later output spikes and signed currents.

    Neither input identity, previous labels nor stored synaptic weights
    enter this map. No softmax, across-lane normalization or learned head.
    """
    spikes=owned['spikes'][READOUT_OFFSET,0]
    currents=owned['excitatory_current_pA'][READOUT_OFFSET,0]
    need(bool((owned['excitatory_current_pA'].abs()<=MAX_CURRENT_PA).all()),
         'temporal readout current bound')
    a=float(currents[OUTPUT_A].item())
    b=float(currents[OUTPUT_B].item())
    result=torch.tensor([[float(spikes[OUTPUT_A].item()),float(spikes[OUTPUT_B].item()),
                          a/(CURRENT_SCALE_PA+abs(a)),b/(CURRENT_SCALE_PA+abs(b))]],
                        dtype=torch.float32,device='cpu')
    need(bool(torch.isfinite(result).all()),'temporal readout nonfinite')
    return result


def commit_temporal_window(learner, *, contract, candidate_digest, grant,
                           sequence, experience_digest, current_digest):
    """Consume exactly one normal #657 native commit into a representation.

    Caller independently applies/observes a synthetic command, obtains
    admission, uses describe_offer/propose, and asks the actor to review
    staged_record before supplying its distinct commit grant. A mismatch
    before commit leaves any native stage outstanding; retire this pilot
    on failure, never fabricate a cancellation or grant. An ambiguous
    native commit may be reconciled only via the #657 authority API; this
    helper has NO reconcile-to-readout path. After canonical commit, a
    secondary check failure never recreates a trace or rewinds native
    state. This helper does not publish any caller/agent state.
    """
    need(type(learner) is ReceiptBoundLearningSession and type(contract) is TemporalContract
         and learner.scope==contract.scope() and integer(sequence,0,63)
         and all(digest_ok(x) for x in (candidate_digest,experience_digest,current_digest)),
         'temporal scope or receipt identity')
    check_precision()
    stage=learner.staged_record(candidate_digest)
    staged_entry=_window_entry(stage,contract,sequence,experience_digest,current_digest)
    stage_digest=fingerprint(staged_entry)
    # This is the actual native commit, never a caller-supplied trace.
    trace=learner.commit(grant,candidate_digest)
    # On successful #657 commit, native state has already been consumed.
    # Nothing returns here unless the canonical snapshot and exact trace
    # agree. No retry, ANN fallback, or numerical call.
    anchor,record=learner.snapshot()
    entry=_window_entry(record,contract,sequence,experience_digest,current_digest)
    need(anchor==candidate_digest and fingerprint(entry)==stage_digest,
         'canonical temporal record mismatch')
    td=trace_payload_id(trace,WINDOW,N)
    owned={name:t.detach().clone() for name,t in trace.items()}
    need(td==entry['trace']==trace_payload_id(owned,WINDOW,N)
         and trace_payload_id(trace,WINDOW,N)==td,
         'canonical temporal trace mismatch')
    features=_readout(owned)
    check_precision()
    need(trace_payload_id(owned,WINDOW,N)==td and learner.scope==contract.scope(),
         'temporal readout drift')
    return TemporalWindow(anchor,(sequence+1)*WINDOW,td,features,owned)
