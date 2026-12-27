"""Prospective CPU AdEx bridge for the privately re-extracted TEN graph.

No raw data or graph edges are embedded. Real-source run requires the
verified private archive and exact private reference receipt; the CI fixture
must use an unrelated synthetic graph. Torch unavailable in authoring
environment: actual engine execution/validation is deferred.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import fish1_ten_recurrent_reference as source

REFERENCE_SOURCE_SHA = "8c6e3a95984c9cf5f8eb888b7639aec3432738fc2f04b107d4b0a1a92f3b8a14"
BASE = "a815f95eea764206be98bd0edefc26538930a90c"
ADEx_DT_MS = 0.2
ADEx_SUBSTEPS = 4
MODEL_WEIGHT_NS = 2.0
MODEL_DELAY_STEPS = 1
MODEL_PULSE_PA = 1e6
STEPS = 64
SPLITS = (1, 32)
FIELDS = ("voltage_mV", "adaptation_pA", "spikes",
          "excitatory_current_pA", "inhibitory_current_pA")
MAX_PRIVATE_RECEIPT = 64 * 1024


def verify_private_graph(archive, prior_report, receipt_path, receipt_sha):
    source.require(source.digest(Path(source.__file__).read_bytes())==REFERENCE_SOURCE_SHA,
                   "frozen reference source pin mismatch")
    source.require(type(receipt_sha) is str and len(receipt_sha)==64
                   and all(c in "0123456789abcdef" for c in receipt_sha),
                   "exact private receipt SHA256 required")
    with receipt_path.open("rb") as f:
        raw=f.read(MAX_PRIVATE_RECEIPT+1)
    source.require(len(raw)<=MAX_PRIVATE_RECEIPT and source.digest(raw)==receipt_sha,
                   "private reference receipt byte pin mismatch")
    receipt=json.loads(raw,object_pairs_hook=source.no_duplicate_keys)
    source.require(receipt["base_commit"]==BASE
                   and receipt["status"]=="bounded_source_topology_model_experiment_completed"
                   and receipt["source_archive"]==source.qc.PINS["TEN"]
                   and receipt["prior_crosscheck"]["sha256"]==source.PRIOR_SHA
                   and receipt["actual_adex_runtime_executed"] is False
                   and receipt["physiological_sign_weight_delay_established"] is False
                   and receipt["functional_integration_ready"] is False,
                   "private reference scope/provenance mismatch")
    graph, topology=source.source_graph(archive,prior_report)
    source.require(graph is not None and topology==receipt["topology"],"frozen selected graph mismatch")
    return graph


def configuration(g, sign, provenance):
    # Import lazily: standard-library source selection remains independently
    # usable. No weight derived from per-edge source row multiplicity.
    import torch
    from core.adaptive_dynamics import AdExParameters
    from core.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
    from core.sparse_connectivity import SparseConnectivity
    source.validate_graph(g)
    source.require(type(sign) is int and sign in (-1,1),"explicit unknown-sign model scenario")
    edges=g.edges
    pre=torch.tensor([i for i,j,c in edges],dtype=torch.int64,device="cpu")
    post=torch.tensor([j for i,j,c in edges],dtype=torch.int64,device="cpu")
    weight=torch.full((len(edges),),MODEL_WEIGHT_NS,dtype=torch.float64,device="cpu")
    inh=torch.full((len(edges),),sign<0,dtype=torch.bool,device="cpu")
    conn=SparseConnectivity(pre,post,weight,inh,g.n,g.n)
    neurons=HeterogeneousAdExConfiguration(
        tuple(f"anonymous-slot-{i}" for i in range(g.n)),
        tuple(AdExParameters() for _ in range(g.n)))
    # Source binding stays inside runtime; do not emit its digest or edges.
    fp=source.digest(source.canonical({"context":provenance,"n":g.n,"edges":g.edges,
                                       "scenario_sign":sign,"reference_script_sha":REFERENCE_SOURCE_SHA}))
    cfg=HeterogeneousCircuitConfiguration(
        neurons,conn,(MODEL_DELAY_STEPS,)*len(edges),ADEx_DT_MS,substeps=ADEx_SUBSTEPS,
        provenance_fingerprint=fp)
    source.require(cfg.connectivity.pre_indices.tolist()==[i for i,j,c in edges]
                   and cfg.connectivity.post_indices.tolist()==[j for i,j,c in edges]
                   and cfg.connectivity.weights_nS.tolist()==[MODEL_WEIGHT_NS]*len(edges)
                   and cfg.connectivity.is_inhibitory.tolist()==[sign<0]*len(edges)
                   and cfg.delay_steps==(MODEL_DELAY_STEPS,)*len(edges)
                   and cfg.plasticity_parameters is None,
                   "exact chosen graph transfer or model assumption mismatch")
    return cfg


def exact_tensor(a,b):
    import torch
    source.require(torch.is_tensor(a) and torch.is_tensor(b) and a.dtype==b.dtype
                   and a.shape==b.shape and a.device==b.device and torch.equal(a,b),
                   "AdEx trace/state exact mismatch")
    if torch.is_floating_point(a):
        source.require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item()
                       and torch.equal(torch.signbit(a),torch.signbit(b)),
                       "AdEx nonfinite value or signed-zero mismatch")


def exact_sections(a,b):
    import torch
    if torch.is_tensor(a) or torch.is_tensor(b):
        exact_tensor(a,b)
    elif type(a) is dict or type(b) is dict:
        source.require(type(a) is dict and type(b) is dict and set(a)==set(b),
                       "AdEx section key mismatch")
        for k in a:
            exact_sections(a[k],b[k])
    elif type(a) in (list,tuple) or type(b) in (list,tuple):
        source.require(type(a)==type(b) and len(a)==len(b),"AdEx section sequence mismatch")
        for x,y in zip(a,b):
            exact_sections(x,y)
    else:
        source.require(type(a)==type(b) and a==b,"AdEx section scalar mismatch")


def probe_graph(g, sign, provenance):
    import torch
    from core.heterogeneous_adex import HeterogeneousAdExNeuron
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState, simulate_heterogeneous_circuit
    from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
    cfg=configuration(g,sign,provenance)
    # Batch one pulse per anonymous seed and one silent batch. Bounded CPU.
    drive=torch.zeros((STEPS,g.n+1,g.n),dtype=torch.float64,device="cpu")
    for i in range(g.n):
        drive[0,i,i]=MODEL_PULSE_PA
    original=drive.clone()
    ref=simulate_heterogeneous_circuit(cfg,drive)
    dense=PreparedFixedCircuit(cfg,projection_mode="dense")
    sparse=PreparedFixedCircuit(cfg,projection_mode="active_csr")
    traces=(dense.simulate(drive),sparse.simulate(drive))
    ref_sections=ref.final_state.to_sections(cfg)
    checks=0
    for tr in traces:
        for field in FIELDS:
            exact_tensor(getattr(tr,field),getattr(ref,field)); checks+=1
        exact_sections(tr.final_state.to_sections(cfg),ref_sections)
    # Require actual injected seed spikes, no cross-batch events, and nonzero
    # appropriate delayed current/pending where the source graph has edges.
    first_expected=torch.eye(g.n,dtype=torch.bool,device="cpu")
    exact_tensor(ref.spikes[0,:g.n],first_expected)
    source.require(not ref.spikes[:,g.n].any().item(),"silent batch unexpectedly spikes")
    source.require(ref.excitatory_current_pA[:,g.n].count_nonzero().item()==0
                   and ref.inhibitory_current_pA[:,g.n].count_nonzero().item()==0,
                   "silent batch receives recurrent current")
    curr=ref.excitatory_current_pA if sign>0 else ref.inhibitory_current_pA
    other=ref.inhibitory_current_pA if sign>0 else ref.excitatory_current_pA
    source.require(other.count_nonzero().item()==0,"opposite model polarity current")
    source.require(curr[0].count_nonzero().item()==0,"arrival before synthetic delay")
    if g.edges:
        source.require(curr[1:].count_nonzero().item()>0,"nonvacuous delayed current required")
    else:
        source.require(curr.count_nonzero().item()==0,"disconnected graph has current")
        independent=HeterogeneousAdExNeuron(cfg.neurons).simulate(drive,dt_ms=cfg.dt_ms,substeps=cfg.substeps)
        for field in ("voltage_mV","adaptation_pA","spikes"):
            exact_tensor(getattr(ref,field),getattr(independent,field))

    roundtrips=0
    for split in SPLITS:
        for first_path,second_path in ((dense,sparse),(sparse,dense)):
            first=first_path.simulate(drive[:split])
            sections=first.final_state.to_sections(cfg)
            if split==1 and g.edges:
                queue=first.final_state.pending_excitatory_nS if sign>0 else first.final_state.pending_inhibitory_nS
                source.require(queue.count_nonzero().item()>0,"pending-event restore fixture vacuous")
            restored=HeterogeneousCircuitState.from_sections(sections,cfg,expected_logical_step=split)
            exact_sections(restored.to_sections(cfg),sections)
            second=second_path.simulate(drive[split:],initial_state=restored)
            for field in FIELDS:
                exact_tensor(torch.cat((getattr(first,field),getattr(second,field))),getattr(ref,field))
                checks+=1
            exact_sections(second.final_state.to_sections(cfg),ref_sections)
            exact_sections(restored.to_sections(cfg),sections)
            roundtrips+=1
    exact_tensor(drive,original)
    source.require(roundtrips==4 and checks==30,"AdEx parity/restore coverage")
    return {
        "actual_engine_executed":True,
        "vertices":g.n,"edges":len(g.edges),"pulsed_batches":g.n,
        "silent_batches":1,"steps":STEPS,
        "exact_full_trace_tensor_checks":checks,"section_restore_cross_mode_checks":roundtrips,
        "initial_pulse_spikes":int(ref.spikes[0].sum().item()),
        "post_initial_modeled_spikes":int(ref.spikes[1:].sum().item()),
        "delayed_current_nonzero":bool(curr[1:].count_nonzero().item()),
        "runtime_changed":False,"physiological_validation":False,
    }


def probe_all(graph, provenance):
    # Fixed feedback-cut and disconnected controls; no edge or source count
    # export. Selection is unchanged and occurs outside the engine.
    dag=source.Graph(graph.n,tuple(e for e in graph.edges if e[0]<e[1]))
    empty=source.Graph(graph.n,())
    return {name:{"all_positive_modeled":probe_graph(g,1,provenance),
                  "all_negative_modeled":probe_graph(g,-1,provenance)}
            for name,g in (("selected",graph),("feedback_cut_dag",dag),("disconnected",empty))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ten",type=Path,required=True)
    p.add_argument("--prior-report",type=Path,required=True)
    p.add_argument("--private-reference-receipt",type=Path,required=True)
    p.add_argument("--private-reference-sha256",required=True)
    a=p.parse_args()
    graph=verify_private_graph(a.ten,a.prior_report,a.private_reference_receipt,a.private_reference_sha256)
    import torch
    prior_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        results=probe_all(graph,source.qc.PINS["TEN"]["sha256"])
    finally:
        torch.set_num_threads(prior_threads)
    print(json.dumps({"status":"private_source_adex_opt_in_probe_completed",
                      "unknown_sign_model_assumptions_only":True,
                      "source_model_promotion":False,"results":results},
                     indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
