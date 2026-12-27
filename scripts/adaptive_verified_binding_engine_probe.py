"""Prospective real CPU continuation gate for the verified-binding owner.
Test-only adaptation of the original #540 proof harness; no runtime imports
until requested. This new probe has not been executed in the local Dot.
"""
import json
import tempfile
from pathlib import Path
import numpy as np
from scripts import procedural_checkpoint_bridge as bridge
from scripts import adaptive_checkpoint_boundary_probe as boundary
from scripts import adaptive_verified_binding_lifecycle as lifecycle
from evaluation import adaptive_exact_field_storage as adaptive
from scripts.procedural_connectivity_proof import Spec,materialize_reference

def engine_probe():
    """Mandatory prospective small actual CPU test; import fails without Torch."""
    boundary.verify_source_blobs(actual=True)
    lifecycle.verify_sources()
    import torch
    from core.adaptive_dynamics import AdExParameters
    from core.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.sparse_connectivity import SparseConnectivity
    from core.synaptic_plasticity import PairSTDPParameters
    from core.eligibility_traces import ThreeFactorSTDPParameters
    from core.heterogeneous_adex_circuit import (
        HeterogeneousCircuitConfiguration,HeterogeneousCircuitState,
        simulate_heterogeneous_circuit,SECTION,
    )
    from core.brain_state import BrainStateManager,BrainStateSnapshot
    if SECTION!=bridge.CIRCUIT:
        raise RuntimeError("circuit section changed")
    old_threads=torch.get_num_threads()
    torch.set_num_threads(1)
    def to_np(x):
        if torch.is_tensor(x):
            if x.device.type!="cpu":raise ValueError("CPU-only proof")
            return x.detach().contiguous().numpy()
        return x
    def from_np(x):return torch.from_numpy(x.copy())
    reports=[]
    try:
        # Keep the established #538 actual bridge proof stimulus, generator
        # and learning configuration identical. It has passed on three OS
        # before; this independent adaptive boundary layer is unrun here.
        spec=Spec(13,9,3,7)
        expected=bridge.generated_arrays(spec)
        reference=tuple(e for row in materialize_reference(spec) for e in row)
        arrays=(np.asarray([e.pre for e in reference],dtype=np.int64),
                np.asarray([e.post for e in reference],dtype=np.int64),
                np.asarray([e.inhibitory for e in reference],dtype=np.bool_),
                np.asarray([e.delay for e in reference],dtype=np.int64),
                np.asarray([e.base_weight for e in reference],dtype=np.float32)*bridge.BASE_SCALE)
        for a,b in zip(arrays,expected):bridge.assert_tree_exact(a,b)
        graph=SparseConnectivity(from_np(arrays[0]),from_np(arrays[1]),from_np(arrays[4]),
                                 from_np(arrays[2]),spec.n,spec.n)
        neurons=HeterogeneousAdExConfiguration(tuple(f"synthetic:{i}" for i in range(spec.n)),
                                                 tuple(AdExParameters() for _ in range(spec.n)))
        target=reference[0];delay=target.delay
        if target.pre!=0 or target.inhibitory or target.post==0:
            raise AssertionError("existing proof fixture topology mismatch")
        current=torch.zeros((48,2,spec.n),dtype=torch.float32,device="cpu")
        reward=torch.zeros((48,2),dtype=torch.float32,device="cpu")
        for t in (0,12,24,36):
            current[t,0,0]=1e6
            current[t,0,spec.n_exc]=1e6
            current[t+delay+1,0,target.post]=1e6
            current[t+delay+3,0,0]=1e6
            reward[t+delay+2,0]=1.0
            reward[t+delay+4,0]=-0.5
        max_initial_incoming=max(float(arrays[4][(~arrays[2]) & (arrays[1]==j)].sum())
                                 for j in range(spec.n))
        modes=(("pair",PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=2.0),None),
               ("three_factor_budget",ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,
                        learning_rate=1.0,weight_max=2.0),max_initial_incoming+.125))
        def actual_args(cfg):
            # Fresh actual graph arrays and fingerprint at each boundary;
            # never give the owner stale fixture arrays as authority.
            return (spec,cfg.fingerprint(),2,
                (to_np(graph.pre_indices),to_np(graph.post_indices),to_np(graph.is_inhibitory),
                 np.asarray(cfg.delay_steps,dtype=np.int64),to_np(graph.weights_nS)))
        def bind(cfg):
            return bridge.verify_binding(*actual_args(cfg))
        for name,params,budget in modes:
            cfg=HeterogeneousCircuitConfiguration(neurons,graph,tuple(int(d) for d in arrays[3]),.2,
                provenance_fingerprint=spec.fingerprint,plasticity_parameters=params,excitatory_budget_nS=budget)
            owner=lifecycle.VerifiedBindingOwner(*actual_args(cfg))
            binding=owner.binding;is_reward=name=="three_factor_budget"
            previous_lease=previous_frame=None
            stale_epoch_refusals=0
            def mod(a,b):return {"modulator":reward[a:b]} if is_reward else {}
            full=simulate_heterogeneous_circuit(cfg,current,**mod(0,48))
            full_sections=full.final_state.to_sections(cfg)
            seen={"learned":False,"arrival":False,"post":False,"history":False,
                  "eligibility":False,"pending_exc":False,"pending_inh":False}
            split_records={}
            for split in sorted({1,delay+2,delay+3,20,33}):
                first=simulate_heterogeneous_circuit(cfg,current[:split],**mod(0,split))
                sections=first.final_state.to_sections(cfg)
                if sections[SECTION]["logical_step"]!=split:raise AssertionError("circuit logical step mismatch")
                plastic=sections[SECTION]["plasticity"]
                weights=to_np(plastic["weights_nS"])
                lease=owner.open_epoch(split,weights,*actual_args(cfg))
                if previous_lease is not None:
                    try:
                        owner.materialize(previous_lease,previous_frame,*actual_args(cfg))
                    except ValueError as exc:
                        if "stale or foreign" not in str(exc):raise
                        stale_epoch_refusals+=1
                    else:
                        raise AssertionError("actual old epoch lease remained materializable")
                changed=int(np.count_nonzero(bridge._le32(to_np(plastic["weights_nS"]))
                    !=np.broadcast_to(bridge._le32(arrays[4]),binding.shape)))
                seen["learned"]|=changed>0
                for fld,label in (("arrival_trace","arrival"),("post_trace","post"),
                                  ("spike_history","history"),("eligibility","eligibility")):
                    if fld in plastic:seen[label]|=bool(torch.count_nonzero(plastic[fld]))
                seen["pending_exc"]|=bool(torch.count_nonzero(sections[SECTION]["pending_excitatory_nS"]))
                seen["pending_inh"]|=bool(torch.count_nonzero(sections[SECTION]["pending_inhibitory_nS"]))
                version="adaptive-verified-binding-engine-probe-v1"
                metadata={"scope":"actual_synthetic_cpu_weight_boundary"}
                canonical_tensor_bytes=boundary.tensor_payload_bytes(sections,to_np)
                # Disk payload size is recorded, not a throughput or storage
                # subsystem benchmark. Canonical load must remain exact.
                with tempfile.TemporaryDirectory(prefix="adelie-adaptive-canonical-") as d:
                    manager=BrainStateManager(Path(d))
                    canonical_manifest=manager.save(BrainStateSnapshot(sections=sections,logical_step=split,
                        model_version=version,metadata=metadata))
                    canonical_loaded=manager.load(map_location="cpu")
                    if (canonical_loaded.logical_step!=split or canonical_loaded.model_version!=version
                            or canonical_loaded.metadata!=metadata):
                        raise AssertionError("canonical checkpoint envelope mismatch")
                    bridge.assert_tree_exact(sections,dict(canonical_loaded.sections),to_np)
                reference_packed=bridge.pack_sections(sections,binding,split,to_np,from_np)
                resident_records=[]
                for mode in (adaptive.SPARSE,adaptive.DENSE):
                    frame=owner.prepare(lease,weights,mode,*actual_args(cfg))
                    required=len(frame.payload)+weights.nbytes
                    before=frame.payload
                    try:
                        owner.materialize(lease,frame,*actual_args(cfg),packed_limit_bytes=required-1)
                    except MemoryError:
                        pass
                    else:
                        raise AssertionError("actual owner cap refusal failed")
                    if frame.payload!=before:
                        raise AssertionError("actual refusal mutated immutable frame")
                    canonical,used=owner.materialize(lease,frame,*actual_args(cfg),packed_limit_bytes=required)
                    if used!=required or frame.payload!=before:
                        raise AssertionError("actual owner changed packed frame")
                    bridge.assert_tree_exact(weights,canonical)
                    circuit,part=bridge._section_parts(sections,binding,split)
                    materialized=bridge._replace_only(sections,circuit,part,"weights_nS","weights_nS",from_np(canonical))
                    bridge.assert_tree_exact(sections,materialized,to_np)
                    old_record=reference_packed[SECTION]["plasticity"][bridge.KEY]
                    v1_payload_bytes=int(old_record["payload"].numel())
                    record=dict(resident_mode="sparse" if mode==adaptive.SPARSE else "dense",
                           changed_bit_count=frame.frame.count,v1_transport_mode=old_record["mode"],
                           canonical_weight_bytes=int(canonical.nbytes),
                           canonical_checkpoint_tensor_bytes=canonical_tensor_bytes,
                           expected_v1_checkpoint_tensor_bytes=canonical_tensor_bytes-int(canonical.nbytes)+v1_payload_bytes,
                           v1_payload_bytes=v1_payload_bytes,cap_refusal_verified=True,
                           packed_coexistence_lower_bound_bytes=required,
                           retained_owner_base_bytes=owner.retained_base_bytes,logical_step=lease.step)
                    previous_lease,previous_frame=lease,frame
                    if record["changed_bit_count"]!=changed:raise AssertionError("actual occupancy mismatch")
                    packed=bridge.pack_sections(materialized,binding,split,to_np,from_np)
                    bridge.assert_tree_exact(reference_packed,packed,to_np)
                    if (boundary.tensor_payload_bytes(packed,to_np)!=record["expected_v1_checkpoint_tensor_bytes"]
                            or record["canonical_checkpoint_tensor_bytes"]!=canonical_tensor_bytes):
                        raise AssertionError("actual checkpoint tensor byte count mismatch")
                    # Only weights travel through the adaptive helper. The
                    # exact original bridge and disk manager remain intact.
                    with tempfile.TemporaryDirectory(prefix="adelie-adaptive-boundary-") as d:
                        manager=BrainStateManager(Path(d))
                        packed_manifest=manager.save(BrainStateSnapshot(sections=packed,logical_step=split,
                                     model_version=version,metadata=metadata))
                        loaded=manager.load(map_location="cpu")
                        if (loaded.logical_step!=split or loaded.model_version!=version or loaded.metadata!=metadata):
                            raise AssertionError("actual checkpoint envelope mismatch")
                        decoded=bridge.unpack_sections(dict(loaded.sections),binding,split,to_np,from_np)
                    record["canonical_serialized_payload_bytes"]=int(canonical_manifest.payload_bytes)
                    record["v1_serialized_payload_bytes"]=int(packed_manifest.payload_bytes)
                    if min(record["canonical_serialized_payload_bytes"],record["v1_serialized_payload_bytes"])<=0:
                        raise AssertionError("empty actual checkpoint serialization")
                    bridge.assert_tree_exact(sections,decoded,to_np)
                    restored=HeterogeneousCircuitState.from_sections(decoded,cfg,expected_logical_step=split)
                    bridge.assert_tree_exact(sections,restored.to_sections(cfg),to_np)
                    second=simulate_heterogeneous_circuit(cfg,current[split:],initial_state=restored,**mod(split,48))
                    for name_field in ("voltage_mV","adaptation_pA","spikes",
                                       "excitatory_current_pA","inhibitory_current_pA"):
                        result=torch.cat((getattr(first,name_field),getattr(second,name_field)))
                        bridge.assert_tree_exact(result,getattr(full,name_field),to_np)
                    bridge.assert_tree_exact(full_sections,second.final_state.to_sections(cfg),to_np)
                    bridge.assert_tree_exact(sections,restored.to_sections(cfg),to_np)
                    resident_records.append(record)
                if (len(resident_records)!=2 or resident_records[0]["v1_transport_mode"]!=resident_records[1]["v1_transport_mode"]):
                    raise AssertionError("resident modes affect canonical v1 mode")
                split_records[str(split)]=resident_records
            required=["learned","arrival","post","history","pending_exc","pending_inh"]
            if is_reward:required.append("eligibility")
            if not all(seen[k] for k in required):
                raise AssertionError("vacuous actual adaptive boundary probe: "+str(seen))
            bind(cfg)
            owner.invalidate()
            if owner.active or owner.retained_base_bytes!=0 or stale_epoch_refusals!=4:
                raise AssertionError("actual owner lifecycle invalidation was not exercised")
            report=dict(mode=name,actual_engine_executed=True,fp32_bitwise_continuation=True,
                        both_resident_modes=True,nonvacuous=seen,splits=split_records,
                        budget_configured=is_reward,additional_runtime_trace_codec=False,
                        stale_epoch_refusals=stale_epoch_refusals,owner_closed=True)
            reports.append(report)
        return reports
    finally:
        torch.set_num_threads(old_threads)


if __name__=="__main__":print(json.dumps(engine_probe(),sort_keys=True))
