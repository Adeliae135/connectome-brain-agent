"""Independent CPU checkpoint-boundary proof; never imported by runtime.

Default: synthetic NumPy fixture tests (no Torch needed).
Actual CPU probe: --engine-probe, exact merged bridge/core and staged
adaptive source required. No learning trace codec, default or GPU change.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha1,sha256
from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
from scripts import procedural_checkpoint_bridge as bridge
from scripts.procedural_connectivity_proof import Spec,materialize_reference
from evaluation import adaptive_exact_field_storage as adaptive

SOURCE_BLOBS={
    "scripts/procedural_checkpoint_bridge.py":"3955750cd641716b5d35617e313f338b4ab270a8",
    "scripts/procedural_connectivity_proof.py":"4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "evaluation/adaptive_exact_field_storage.py":"52a5506477135a568e10d0d209d66cee5c010555",
}
ROOT=Path(__file__).resolve().parents[1]


def verify_source_blobs(root=ROOT,*,actual=False):
    for f,expected in SOURCE_BLOBS.items():
        data=(root/f).read_bytes()
        if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=expected:
            raise RuntimeError("adaptive boundary source blob drift: "+f)
    if actual:bridge.verify_source_pins(root)


def namespace(binding):
    return sha256(bridge._j({
        "contract":"adaptive-boundary-canonical-fp32-v1",
        "topology":binding.spec.fingerprint,
        "engine":binding.engine_fingerprint,
        "graph":binding.graph_digest,
        "batch":binding.batch,
    })).digest()


def immutable_base(binding):
    base,_=bridge._base(binding)
    return np.broadcast_to(bridge._le32(base),binding.shape).ravel().astype("<u4",copy=True).tobytes()


@dataclass(frozen=True)
class BoundaryFixtureField:
    # Test-only checked context; not a new engine state or wire schema.
    field:adaptive.PackedField
    graph_namespace:bytes
    base_sha256:bytes
    state_epoch:int


def fixture_field(weight,binding,step,mode,page_neurons=4):
    """Build either packed resident representation from a checked canonical tensor."""
    original=bridge.encode_weights(weight,binding,step) # domain/binding/step validation first
    layout=adaptive.Layout(binding.spec.n,binding.spec.fanout,binding.batch,page_neurons)
    base=immutable_base(binding)
    bits=bridge._le32(weight).ravel()
    # The exact staged codec bounds apply; no unbounded allocation.
    field=adaptive.PackedField.from_values(layout,4,
          lambda i:base[i*4:(i+1)*4],
          (adaptive.WEIGHT.pack(int(v)) for v in bits),mode)
    if field.count!=original["changed_count"]:
        raise AssertionError("adaptive field and v1 bitwise occupancy differ")
    return BoundaryFixtureField(field,namespace(binding),sha256(base).digest(),step),original


def materialize_canonical(context,binding,step,packed_limit_bytes=None):
    """Allocate canonical weight bits only after the test's packed lower bound.

    This is a test helper, not a production peak-memory admission. The lower
    bound covers retained packed weight field and one canonical dense result;
    Python/NumPy/Torch scratch and full checkpoint copies are additional.
    """
    if not isinstance(context,BoundaryFixtureField):
        raise ValueError("expected bound test context")
    if (type(step) is not int or not 0<=step<=2**63-1
            or context.state_epoch!=step or context.graph_namespace!=namespace(binding)):
        raise ValueError("boundary namespace or logical step mismatch")
    field=context.field;layout=field.layout
    if (layout.neurons,layout.fanout,layout.batches,field.size)!=(
            binding.spec.n,binding.spec.fanout,binding.batch,4):
        raise ValueError("boundary weight field layout mismatch")
    required=len(field.payload)+4*layout.slots
    if packed_limit_bytes is not None:
        if type(packed_limit_bytes) is not int or packed_limit_bytes<0:
            raise ValueError("invalid packed coexistence bound")
        if required>packed_limit_bytes:
            raise MemoryError("insufficient packed weight materialization coexistence lower bound")
    base=immutable_base(binding)
    if context.base_sha256!=sha256(base).digest():
        raise ValueError("boundary immutable base mismatch")
    words=b"".join(field.values())
    if len(words)!=4*layout.slots:
        raise AssertionError("canonical FP32 size mismatch")
    weight=bridge._array_from_bits(np.frombuffer(words,dtype="<u4"),binding.shape)
    # This second original validation is intentionally retained even when
    # the independent raw field codec can preserve unusual invalid words.
    record=bridge.encode_weights(weight,binding,step)
    if record["changed_count"]!=field.count:
        raise AssertionError("materialized canonical bit occupancy changed")
    return weight,required


def tensor_payload_bytes(value,to_np=lambda x:x):
    """Logical tensor/array payload only, not allocation or serialized bytes."""
    if isinstance(value,dict):
        return sum(tensor_payload_bytes(v,to_np) for v in value.values())
    if isinstance(value,(list,tuple)):
        return sum(tensor_payload_bytes(v,to_np) for v in value)
    array=to_np(value)
    return int(array.nbytes) if type(array) is np.ndarray else 0


def canonical_sections(sections,binding,step,mode,to_np=lambda x:x,from_np=lambda x:x):
    """Proof-only unchanged section replacement using canonical dense FP32."""
    circuit,plastic=bridge._section_parts(sections,binding,step)
    context,reference=fixture_field(to_np(plastic["weights_nS"]),binding,step,mode)
    required=len(context.field.payload)+4*context.field.layout.slots
    before=context.field.payload
    # Refuse before building the dense result, leaving source field untouched.
    try:
        materialize_canonical(context,binding,step,required-1)
    except MemoryError:
        pass
    else:
        raise AssertionError("insufficient packed memory was admitted")
    if context.field.payload!=before:
        raise AssertionError("refused materialization mutated original field")
    weight,used=materialize_canonical(context,binding,step,required)
    if used!=required or context.field.payload!=before:
        raise AssertionError("packed context changed during materialization")
    bridge.assert_tree_exact(to_np(plastic["weights_nS"]),weight)
    result=bridge._replace_only(sections,circuit,plastic,"weights_nS","weights_nS",from_np(weight))
    bridge.assert_tree_exact(sections,result,to_np)
    canonical_tensor_bytes=tensor_payload_bytes(result,to_np)
    canonical_weight_bytes=4*context.field.layout.slots
    if canonical_tensor_bytes<=canonical_weight_bytes:
        raise AssertionError("vacuous checkpoint: nonweight tensor payload absent")
    return result,dict(canonical_weight_bytes=canonical_weight_bytes,
                       canonical_checkpoint_tensor_bytes=canonical_tensor_bytes,
                       expected_v1_checkpoint_tensor_bytes=canonical_tensor_bytes-canonical_weight_bytes+int(reference["payload"].size),
                       resident_mode="sparse" if mode==adaptive.SPARSE else "dense",
                       resident_payload_bytes=len(context.field.payload),
                       required_packed_coexistence_lower_bound_bytes=required,
                       cap_refusal_verified=True,v1_transport_mode=reference["mode"],
                       changed_bit_count=context.field.count,
                       v1_payload_bytes=int(reference["payload"].size),
                       signed_zero_weight_words=int(np.count_nonzero(bridge._le32(weight)==0x80000000)))


class AdaptiveBoundaryFixtures(unittest.TestCase):
    """Standalone synthetic cross-proof and admission; not an engine fixture."""
    def test_exact_source_pins(self):
        verify_source_blobs()

    def test_all_occupancies_both_modes_canonical_checkpoint_fields(self):
        binding,arrays=bridge.fixture_binding()
        base=np.broadcast_to(bridge._le32(arrays[4]),binding.shape).ravel().copy()
        eligible=np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())
        self.assertEqual(len(eligible),30)
        mode_differences=[]
        for count in range(len(eligible)+1):
            raw=base.copy()
            for i in eligible[:count]:
                raw[i]=0x80000000 if int(base[i])!=0x80000000 else 0x3e800000
            w=bridge._array_from_bits(raw,binding.shape)
            sections=bridge.fixture_sections(binding,w,step=5,three=True)
            original_v1=bridge.pack_sections(sections,binding,5)
            orig=original_v1[bridge.CIRCUIT]["plasticity"][bridge.KEY]
            self.assertEqual(orig["changed_count"],count)
            for mode in (adaptive.SPARSE,adaptive.DENSE):
                canonical,measurement=canonical_sections(sections,binding,5,mode)
                self.assertTrue(measurement["cap_refusal_verified"])
                packed=bridge.pack_sections(canonical,binding,5)
                bridge.assert_tree_exact(original_v1,packed)
                self.assertEqual(tensor_payload_bytes(packed),measurement["expected_v1_checkpoint_tensor_bytes"])
                self.assertEqual(measurement["canonical_weight_bytes"],4*42)
                restored=bridge.unpack_sections(packed,binding,5)
                bridge.assert_tree_exact(sections,restored)
                self.assertEqual(measurement["changed_bit_count"],count)
            context,_=fixture_field(w,binding,5,adaptive.SPARSE)
            selected=adaptive.choose_mode(context.field.layout,count,4)
            if (selected==adaptive.SPARSE)!=(orig["mode"]=="sparse_absolute_bits"):
                mode_differences.append(count)
        self.assertEqual(mode_differences,[19,20])
        print("synthetic 31 occupancies, both resident modes, 2604 logical weight positions; cap refusal in 62 cases")

    def test_signed_zero_and_canonical_no_alias(self):
        binding,arrays=bridge.fixture_binding()
        w=np.broadcast_to(arrays[4],binding.shape).copy()
        idx=int(np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())[0])
        w.reshape(-1)[idx]=np.float32(-0.0)
        context,_=fixture_field(w,binding,9,adaptive.SPARSE)
        out,_=materialize_canonical(context,binding,9)
        self.assertEqual(int(bridge._le32(out).ravel()[idx]),0x80000000)
        out.reshape(-1)[idx]=np.float32(1)
        again,_=materialize_canonical(context,binding,9)
        self.assertEqual(int(bridge._le32(again).ravel()[idx]),0x80000000)
        self.assertEqual(int(bridge._le32(w).ravel()[idx]),0x80000000)

    def test_cap_refusal_before_canonical_value_enumeration(self):
        binding,arrays=bridge.fixture_binding()
        w=np.broadcast_to(arrays[4],binding.shape).copy()
        context,_=fixture_field(w,binding,3,adaptive.SPARSE)
        original=context.field
        class NoMaterialization:
            layout=original.layout
            size=original.size
            payload=original.payload
            def values(self):
                raise AssertionError("canonical enumeration occurred despite cap refusal")
        guarded=BoundaryFixtureField(NoMaterialization(),context.graph_namespace,context.base_sha256,3)
        required=len(original.payload)+4*original.layout.slots
        with self.assertRaisesRegex(MemoryError,"insufficient packed"):
            materialize_canonical(guarded,binding,3,required-1)
        # A valid cap subsequently permits exact normal materialization.
        result,_=materialize_canonical(context,binding,3,required)
        bridge.assert_tree_exact(result,w)

    def test_binding_shape_step_domain_and_direct_wire_rejection(self):
        binding,arrays=bridge.fixture_binding()
        words=np.broadcast_to(bridge._le32(arrays[4]),binding.shape).ravel().copy()
        ids=np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())[:20]
        words[ids]=0x80000000
        w=bridge._array_from_bits(words,binding.shape)
        context,record=fixture_field(w,binding,5,adaptive.SPARSE)
        self.assertEqual(record["payload"].size,160)
        self.assertEqual(len(context.field.payload),180)
        bad=dict(record);bad["payload"]=np.frombuffer(context.field.payload,dtype=np.uint8).copy()
        bad["payload_sha256"]=bridge._payload_hash(bridge._meta(binding,5,record["mode"],20),bad["payload"])
        with self.assertRaisesRegex(ValueError,"packed byte payload"):
            bridge.decode_weights(bad,binding,5)
        with self.assertRaisesRegex(ValueError,"namespace or logical step"):
            materialize_canonical(context,binding,6)
        with self.assertRaisesRegex(ValueError,"immutable base"):
            materialize_canonical(BoundaryFixtureField(context.field,context.graph_namespace,b"\0"*32,5),binding,5)
        wrong=adaptive.Layout(14,3,1,page_neurons=4)
        vals=[adaptive.WEIGHT.pack(0)]*wrong.slots
        wrong_field=adaptive.PackedField.from_values(wrong,4,lambda i:vals[i],vals,adaptive.DENSE)
        with self.assertRaisesRegex(ValueError,"layout mismatch"):
            materialize_canonical(BoundaryFixtureField(wrong_field,context.graph_namespace,context.base_sha256,5),binding,5)
        with self.assertRaises(ValueError):fixture_field(w.astype(np.float64),binding,5,adaptive.DENSE)
        with self.assertRaises(ValueError):fixture_field(w.reshape(-1),binding,5,adaptive.DENSE)
        with self.assertRaises(ValueError):materialize_canonical(context,binding,5,True)
        for bits in (0x7fc0beef,0x7f800000,0xbf800000):
            changed=words.copy();changed[ids[0]]=bits
            with self.assertRaises(ValueError):
                fixture_field(bridge._array_from_bits(changed,binding.shape),binding,5,adaptive.DENSE)
        wrong_arrays=tuple(x[::-1].copy() for x in arrays)
        with self.assertRaises(ValueError):
            bridge.verify_binding(binding.spec,binding.engine_fingerprint,binding.batch,wrong_arrays)


def engine_probe():
    """Mandatory prospective small actual CPU test; import fails without Torch."""
    verify_source_blobs(actual=True)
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
        def bind(cfg):
            return bridge.verify_binding(spec,cfg.fingerprint(),2,
                (to_np(graph.pre_indices),to_np(graph.post_indices),to_np(graph.is_inhibitory),
                 np.asarray(cfg.delay_steps,dtype=np.int64),to_np(graph.weights_nS)))
        for name,params,budget in modes:
            cfg=HeterogeneousCircuitConfiguration(neurons,graph,tuple(int(d) for d in arrays[3]),.2,
                provenance_fingerprint=spec.fingerprint,plasticity_parameters=params,excitatory_budget_nS=budget)
            binding=bind(cfg);is_reward=name=="three_factor_budget"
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
                changed=int(np.count_nonzero(bridge._le32(to_np(plastic["weights_nS"]))
                    !=np.broadcast_to(bridge._le32(arrays[4]),binding.shape)))
                seen["learned"]|=changed>0
                for fld,label in (("arrival_trace","arrival"),("post_trace","post"),
                                  ("spike_history","history"),("eligibility","eligibility")):
                    if fld in plastic:seen[label]|=bool(torch.count_nonzero(plastic[fld]))
                seen["pending_exc"]|=bool(torch.count_nonzero(sections[SECTION]["pending_excitatory_nS"]))
                seen["pending_inh"]|=bool(torch.count_nonzero(sections[SECTION]["pending_inhibitory_nS"]))
                version="adaptive-checkpoint-boundary-probe-v1"
                metadata={"scope":"actual_synthetic_cpu_weight_boundary"}
                canonical_tensor_bytes=tensor_payload_bytes(sections,to_np)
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
                    materialized,record=canonical_sections(sections,binding,split,mode,to_np,from_np)
                    if record["changed_bit_count"]!=changed:raise AssertionError("actual occupancy mismatch")
                    packed=bridge.pack_sections(materialized,binding,split,to_np,from_np)
                    bridge.assert_tree_exact(reference_packed,packed,to_np)
                    if (tensor_payload_bytes(packed,to_np)!=record["expected_v1_checkpoint_tensor_bytes"]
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
            report=dict(mode=name,actual_engine_executed=True,fp32_bitwise_continuation=True,
                        both_resident_modes=True,nonvacuous=seen,splits=split_records,
                        budget_configured=is_reward,additional_runtime_trace_codec=False)
            reports.append(report)
        return reports
    finally:
        torch.set_num_threads(old_threads)


if __name__=="__main__":
    if sys.argv[1:]==["--engine-probe"]:
        print(json.dumps(engine_probe(),sort_keys=True))
    else:
        unittest.main(verbosity=2)
