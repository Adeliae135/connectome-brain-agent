"""Opt-in checkpoint-codec bridge; never an implicit runtime representation.

Run synthetic fixtures: python -m scripts.procedural_checkpoint_bridge
Run the separately gated real engine probe (CPU Torch checkout):
    python -m scripts.procedural_checkpoint_bridge --engine-probe
"""
from dataclasses import dataclass
from hashlib import sha1, sha256
from pathlib import Path
from copy import deepcopy
import json
import sys
import tempfile
import unittest
import numpy as np

from scripts.procedural_connectivity_proof import (
    Spec, neighborhood, materialize_reference,
)

CODEC = "procedural-fp32-weight-only-checkpoint-v1"
CIRCUIT = "heterogeneous_adex_circuit"
KEY = "weights_overlay_v1"
MAX_ELEMENTS = 1_048_576
# Explicitly synthetic nS conversion; no empirical interpretation.
BASE_SCALE = np.float32(0.0625)
MAX_WEIGHT = np.float32(2.0)
POLICY = "strictly-smaller-logical-payload-only-v1"

def _j(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def _digest(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)

def _int(value,lo,hi):
    if type(value) is not int or not lo<=value<=hi:
        raise ValueError("integer outside codec bounds")
    return value

def _le32(array):
    if type(array) is not np.ndarray or array.dtype!=np.dtype("float32"):
        raise ValueError("FP32 ndarray required (no implicit dtype conversion)")
    # Native CPU float32 -> little-endian bytes; no float arithmetic.
    return array.view(np.uint32).astype("<u4",copy=True)

def _array_from_bits(bits,shape):
    return np.asarray(bits,dtype=np.uint32).reshape(shape).copy().view(np.float32)

def _finite_weight_check(array,base,inh):
    if not np.isfinite(array).all() or np.any(array<0) or np.any(array>MAX_WEIGHT):
        raise ValueError("invalid finite nonnegative weight range")
    bits=_le32(array)
    if np.any(bits[:,inh]!=np.broadcast_to(_le32(base)[inh],bits[:,inh].shape)):
        raise ValueError("inhibitory weight bits changed")

@dataclass(frozen=True)
class Binding:
    spec: Spec
    engine_fingerprint: str
    graph_digest: str
    batch: int
    def __post_init__(self):
        if not isinstance(self.spec,Spec) or not _digest(self.engine_fingerprint) or not _digest(self.graph_digest):
            raise ValueError("invalid static namespace")
        _int(self.batch,1,MAX_ELEMENTS//(self.spec.n*self.spec.fanout))
    @property
    def edge_count(self):
        return self.spec.n*self.spec.fanout
    @property
    def shape(self):
        return self.batch,self.edge_count

def generated_arrays(spec):
    if not isinstance(spec,Spec):
        raise ValueError("expected frozen Spec")
    _int(spec.n*spec.fanout,1,MAX_ELEMENTS)
    edges=tuple(e for p in range(spec.n) for e in neighborhood(spec,p))
    if len(edges)!=spec.n*spec.fanout:
        raise ValueError("unexpected generated edge count")
    for i,e in enumerate(edges):
        if e.key!=divmod(i,spec.fanout):
            raise ValueError("unexpected canonical edge identity")
    return (np.asarray([e.pre for e in edges],dtype=np.int64),
            np.asarray([e.post for e in edges],dtype=np.int64),
            np.asarray([e.inhibitory for e in edges],dtype=np.bool_),
            np.asarray([e.delay for e in edges],dtype=np.int64),
            np.asarray([e.base_weight for e in edges],dtype=np.float32)*BASE_SCALE)

def _graph_digest(arrays):
    pre,post,inh,delay,base=arrays
    h=sha256(b"ordered-generated-edge-fields-v1")
    for a in (pre.astype("<i8"),post.astype("<i8"),inh.astype(np.uint8),
              delay.astype("<i8"),_le32(base)):
        h.update(len(a).to_bytes(8,"little"));h.update(a.tobytes())
    return h.hexdigest()

def verify_binding(spec,engine_fingerprint,batch,arrays):
    """Reject changed topology, ordering, delay, polarity, or FP32 baseline."""
    expected=generated_arrays(spec)
    if len(arrays)!=5 or any(type(a) is not np.ndarray or a.dtype!=b.dtype
                             or a.shape!=b.shape or a.tobytes()!=b.tobytes()
                             for a,b in zip(arrays,expected)):
        raise ValueError("engine graph is not exact canonical generated graph")
    return Binding(spec,engine_fingerprint,_graph_digest(expected),batch)

def _base(binding):
    if not isinstance(binding,Binding):
        raise ValueError("invalid binding")
    arrays=generated_arrays(binding.spec)
    if _graph_digest(arrays)!=binding.graph_digest:
        raise ValueError("static graph digest mismatch")
    return arrays[4],arrays[2]

def _meta(binding,step,mode,changed_count):
    _int(step,0,2**63-1)
    return {"codec":CODEC,"policy":POLICY,"topology_fingerprint":binding.spec.fingerprint,
            "engine_fingerprint":binding.engine_fingerprint,"graph_digest":binding.graph_digest,
            "logical_step":step,"batch":binding.batch,"edge_count":binding.edge_count,
            "n":binding.spec.n,"fanout":binding.spec.fanout,
            "mode":mode,"changed_count":changed_count}

def _payload_hash(meta,payload):
    return sha256(_j(meta)+b"\0"+payload.tobytes()).hexdigest()

def encode_weights(weight,binding,step):
    base,inh=_base(binding)
    if type(weight) is not np.ndarray or weight.shape!=binding.shape or weight.dtype!=np.float32:
        raise ValueError("incompatible weight shape or dtype")
    _finite_weight_check(weight,base,inh)
    bits=_le32(weight).ravel()
    repeated=np.broadcast_to(_le32(base),binding.shape).ravel()
    changes=np.flatnonzero(bits!=repeated)
    count=int(changes.size)
    if 8*count<4*bits.size:
        mode="sparse_absolute_bits"
        # Flat ID is reversible batch*(n*fanout)+pre*fanout+slot.
        # Namespace includes the entire frozen topology/config digest.
        payload=np.empty((count,2),dtype="<u4")
        payload[:,0]=changes
        payload[:,1]=bits[changes]
        payload=payload.view(np.uint8).ravel().copy()
    else:
        mode="dense_absolute_bits"
        payload=bits.view(np.uint8).ravel().copy()
    meta=_meta(binding,step,mode,count)
    return {**meta,"payload_sha256":_payload_hash(meta,payload),"payload":payload}

def decode_weights(record,binding,step):
    base,inh=_base(binding)
    if type(record) is not dict:
        raise ValueError("weight overlay is not a mapping")
    mode=record.get("mode")
    if mode not in ("sparse_absolute_bits","dense_absolute_bits"):
        raise ValueError("unknown overlay mode")
    size=binding.batch*binding.edge_count
    count=_int(record.get("changed_count"),0,size)
    meta=_meta(binding,step,mode,count)
    if (set(record)!=set(meta)|{"payload","payload_sha256"}
            or any(type(record[k]) is not type(v) or record[k]!=v for k,v in meta.items())):
        raise ValueError("overlay namespace or shape mismatch")
    payload=record["payload"]
    expected_mode="sparse_absolute_bits" if 8*count<4*size else "dense_absolute_bits"
    if mode!=expected_mode:
        raise ValueError("noncanonical representation for explicit policy")
    expected_bytes=8*count if mode=="sparse_absolute_bits" else 4*size
    if (type(payload) is not np.ndarray or payload.dtype!=np.uint8
            or payload.shape!=(expected_bytes,) or not payload.flags.c_contiguous):
        raise ValueError("invalid packed byte payload")
    if record["payload_sha256"]!=_payload_hash(meta,payload):
        raise ValueError("weight overlay checksum mismatch")
    bits=np.broadcast_to(_le32(base),binding.shape).ravel().copy()
    words=payload.view("<u4")
    if mode=="sparse_absolute_bits":
        rows=words.reshape(count,2)
        ids=rows[:,0].astype(np.int64)
        if np.any(ids>=size) or np.any(ids[1:]<=ids[:-1]):
            raise ValueError("out-of-range, duplicate, or noncanonical stable IDs")
        if np.any(bits[ids]==rows[:,1]):
            raise ValueError("sparse no-op override")
        bits[ids]=rows[:,1]
    else:
        bits=words.copy()
    weights=_array_from_bits(bits,binding.shape)
    _finite_weight_check(weights,base,inh)
    if np.count_nonzero(_le32(weights)!=np.broadcast_to(_le32(base),binding.shape))!=count:
        raise ValueError("changed-bit count mismatch")
    return weights

def _section_parts(sections,binding,step,restore=False):
    if type(sections) is not dict:
        raise ValueError("expected checkpoint dictionary")
    try:
        circuit=sections[CIRCUIT]
        plastic=circuit["plasticity"]
        if type(circuit) is not dict or type(plastic) is not dict:
            raise ValueError("invalid circuit/plasticity section")
        if (type(circuit["logical_step"]) is not int or circuit["logical_step"]!=step
                or circuit["config_fingerprint"]!=binding.engine_fingerprint):
            raise ValueError("checkpoint step/configuration mismatch")
        common={"arrival_trace","post_trace","spike_history"}
        if not common.issubset(plastic):
            raise ValueError("missing nonweight plasticity state")
        present=KEY if restore else "weights_nS"
        absent="weights_nS" if restore else KEY
        if present not in plastic or absent in plastic:
            raise ValueError("missing/ambiguous weight representation")
        return circuit,plastic
    except (TypeError,KeyError) as exc:
        raise ValueError("invalid checkpoint sections") from exc

def _replace_only(sections,circuit,plastic,remove,add,value):
    # Remove old weight first; deepcopy all unchanged checkpoint fields.
    # No inference/reconstruction of any nonweight state.
    outer=dict(sections);inner=dict(circuit);part=dict(plastic)
    del part[remove]
    inner["plasticity"]=part
    outer[CIRCUIT]=inner
    result=deepcopy(outer)
    result[CIRCUIT]["plasticity"][add]=value
    return result

def pack_sections(sections,binding,step,to_np=lambda x:x,from_np=lambda x:x):
    circuit,plastic=_section_parts(sections,binding,step)
    record=encode_weights(to_np(plastic["weights_nS"]),binding,step)
    record["payload"]=from_np(record["payload"])
    return _replace_only(sections,circuit,plastic,"weights_nS",KEY,record)

def unpack_sections(sections,binding,step,to_np=lambda x:x,from_np=lambda x:x):
    circuit,plastic=_section_parts(sections,binding,step,restore=True)
    if type(plastic[KEY]) is not dict or "payload" not in plastic[KEY]:
        raise ValueError("missing packed overlay payload")
    record=dict(plastic[KEY]);record["payload"]=to_np(record["payload"])
    weight=decode_weights(record,binding,step)
    return _replace_only(sections,circuit,plastic,KEY,"weights_nS",from_np(weight))

def assert_tree_exact(a,b,to_np=lambda x:x):
    if type(a) is dict:
        if type(b) is not dict or set(a)!=set(b):
            raise AssertionError("checkpoint keys differ")
        for k in a: assert_tree_exact(a[k],b[k],to_np)
    elif type(a) in (list,tuple):
        if type(a)!=type(b) or len(a)!=len(b):
            raise AssertionError("sequence differs")
        for x,y in zip(a,b): assert_tree_exact(x,y,to_np)
    else:
        xa,xb=to_np(a),to_np(b)
        if type(xa) is np.ndarray:
            if (type(xb) is not np.ndarray or xa.dtype!=xb.dtype
                    or xa.shape!=xb.shape or xa.tobytes()!=xb.tobytes()):
                raise AssertionError("array bits differ")
        elif type(xa)!=type(xb) or _j(xa)!=_j(xb):
            raise AssertionError("scalar differs")


# Direct engine sources and compatibility aliases at #534, proof at its
# verified isolated commit. Opt-in fails closed on source drift; no imports
# of actual engine or filesystem writes on the standalone synthetic path.
SOURCE_BLOBS = {
    "scripts/procedural_connectivity_proof.py": "4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976"
}

def verify_source_pins(root):
    for path,expected in SOURCE_BLOBS.items():
        data=(root/path).read_bytes()
        blob=sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if blob!=expected:
            raise RuntimeError("actual engine source pin mismatch: "+path)

def engine_probe():
    """Run only in an exact pinned checkout with CPU Torch already available."""
    root=Path(__file__).resolve().parents[1]
    verify_source_pins(root)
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
    if SECTION!=CIRCUIT:
        raise RuntimeError("circuit section changed")
    torch.set_num_threads(1)
    def to_np(x):
        if torch.is_tensor(x):
            if x.device.type!="cpu":
                raise ValueError("CPU-only prototype")
            return x.detach().contiguous().numpy()
        return x
    def from_np(x):
        return torch.from_numpy(x.copy())
    spec=Spec(13,9,3,7)
    expected=generated_arrays(spec)
    # Independently materialized row oracle, not the generated arrays'
    # own output copied to the graph. Both share the frozen draw protocol.
    reference=tuple(e for row in materialize_reference(spec) for e in row)
    arrays=(np.asarray([e.pre for e in reference],dtype=np.int64),
            np.asarray([e.post for e in reference],dtype=np.int64),
            np.asarray([e.inhibitory for e in reference],dtype=np.bool_),
            np.asarray([e.delay for e in reference],dtype=np.int64),
            np.asarray([e.base_weight for e in reference],dtype=np.float32)*BASE_SCALE)
    for a,b in zip(arrays,expected):assert_tree_exact(a,b)
    graph=SparseConnectivity(from_np(arrays[0]),from_np(arrays[1]),from_np(arrays[4]),
                             from_np(arrays[2]),spec.n,spec.n)
    neurons=HeterogeneousAdExConfiguration(tuple(f"synthetic:{i}" for i in range(spec.n)),
                                             tuple(AdExParameters() for _ in range(spec.n)))
    # Repeated presynaptic and delayed postsynaptic pulses; silent batch 1.
    # Non-vacuity is checked below rather than assuming they cause learning.
    target=reference[0];delay=target.delay
    assert target.pre==0 and not target.inhibitory and target.post!=0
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
    modes=(
        ("pair",PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=2.0),None),
        ("three_factor_budget",ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,
                     learning_rate=1.0,weight_max=2.0),max_initial_incoming+.125),
    )
    for name,parameters,budget in modes:
        config=HeterogeneousCircuitConfiguration(neurons,graph,tuple(int(d) for d in arrays[3]),.2,
              provenance_fingerprint=spec.fingerprint,plasticity_parameters=parameters,
              excitatory_budget_nS=budget)
        actual=(to_np(graph.pre_indices),to_np(graph.post_indices),to_np(graph.is_inhibitory),
                np.asarray(config.delay_steps,dtype=np.int64),to_np(graph.weights_nS))
        binding=verify_binding(spec,config.fingerprint(),2,actual)
        is_reward=name=="three_factor_budget"
        def mod(a,b):
            return {"modulator":reward[a:b]} if is_reward else {}
        full=simulate_heterogeneous_circuit(config,current,**mod(0,48))
        full_sections=full.final_state.to_sections(config)
        seen={"learned":False,"arrival":False,"post":False,"history":False,
              "eligibility":False,"pending_exc":False,"pending_inh":False}
        modes_observed={}
        for split in sorted({1,delay+2,delay+3,20,33}):
            first=simulate_heterogeneous_circuit(config,current[:split],**mod(0,split))
            sections=first.final_state.to_sections(config)
            p=sections[CIRCUIT]["plasticity"]
            changed=int(np.count_nonzero(_le32(to_np(p["weights_nS"]))
                          !=np.broadcast_to(_le32(arrays[4]),binding.shape)))
            seen["learned"]|=changed>0
            for field,label in (("arrival_trace","arrival"),("post_trace","post"),
                                ("spike_history","history"),("eligibility","eligibility")):
                if field in p:
                    seen[label]|=bool(torch.count_nonzero(p[field]))
            seen["pending_exc"]|=bool(torch.count_nonzero(sections[CIRCUIT]["pending_excitatory_nS"]))
            seen["pending_inh"]|=bool(torch.count_nonzero(sections[CIRCUIT]["pending_inhibitory_nS"]))
            packed=pack_sections(sections,binding,split,to_np,from_np)
            record=packed[CIRCUIT]["plasticity"][KEY]
            if record["changed_count"]!=changed:
                raise AssertionError("record changed count disagrees with actual weights")
            modes_observed[split]=[record["mode"],changed,int(record["payload"].numel())]
            # Actual repository checkpoint manager covers all sections,
            # including nonweight fields and packed weight bytes.
            with tempfile.TemporaryDirectory(prefix="adelie-weight-bridge-") as directory:
                manager=BrainStateManager(Path(directory))
                model_version="procedural-weight-bridge-probe-v1"
                manager.save(BrainStateSnapshot(sections=packed,logical_step=split,
                           model_version=model_version,metadata={"scope":"synthetic_cpu_probe"}))
                snap=manager.load(map_location="cpu")
                if (snap.logical_step!=split or snap.model_version!=model_version
                        or snap.metadata!={"scope":"synthetic_cpu_probe"}):
                    raise AssertionError("checkpoint envelope mismatch")
                decoded=unpack_sections(dict(snap.sections),binding,split,to_np,from_np)
            assert_tree_exact(sections,decoded,to_np)
            restored=HeterogeneousCircuitState.from_sections(decoded,config,expected_logical_step=split)
            assert_tree_exact(sections,restored.to_sections(config),to_np)
            second=simulate_heterogeneous_circuit(config,current[split:],initial_state=restored,**mod(split,48))
            for field in ("voltage_mV","adaptation_pA","spikes",
                          "excitatory_current_pA","inhibitory_current_pA"):
                assert_tree_exact(torch.cat((getattr(first,field),getattr(second,field))),
                                  getattr(full,field),to_np)
            assert_tree_exact(full_sections,second.final_state.to_sections(config),to_np)
            assert_tree_exact(sections,restored.to_sections(config),to_np)
        required=("learned","arrival","post","history","pending_exc","pending_inh")
        if is_reward:required+=("eligibility",)
        if not all(seen[k] for k in required):
            raise AssertionError("vacuous actual-engine test: "+str(seen))
        verify_binding(spec,config.fingerprint(),2,
            (to_np(graph.pre_indices),to_np(graph.post_indices),to_np(graph.is_inhibitory),
             np.asarray(config.delay_steps,dtype=np.int64),to_np(graph.weights_nS)))
        print(json.dumps({"mode":name,"engine_executed":True,"splits":modes_observed,
                          "nonvacuous":seen,"fp32_bitwise_continuation":True},sort_keys=True))


def fixture_binding():
    spec=Spec(7,5,3,7)
    arrays=generated_arrays(spec)
    return verify_binding(spec,"a"*64,2,arrays),arrays

def fixture_sections(binding,weights,step=5,three=True):
    rows,edge_count=binding.shape
    n=binding.spec.n
    # Artificial checkpoint shapes and distinctive nonweight bit patterns;
    # not a sample of actual engine state or a simulated trajectory.
    arrival=np.arange(rows*edge_count,dtype=np.float32).reshape(binding.shape)*np.float32(.03125)
    arrival[0,0]=-0.0
    post=np.arange(rows*n,dtype=np.float32).reshape(rows,n)
    history=(np.arange(4*rows*n).reshape(4,rows,n)%3==0)
    pending=np.arange(4*rows*n,dtype=np.float32).reshape(4,rows,n)*np.float32(.015625)
    plastic={"weights_nS":weights.copy(),"arrival_trace":arrival,
             "post_trace":post,"spike_history":history}
    if three:plastic["eligibility"]=arrival*-np.float32(.125)
    return {CIRCUIT:{"schema_version":1,"logical_step":step,
                    "config_fingerprint":binding.engine_fingerprint,
                    "excitatory_nS":post.copy(),"inhibitory_nS":post.copy(),
                    "pending_excitatory_nS":pending.copy(),"pending_inhibitory_nS":pending.copy(),
                    "plasticity":plastic},
            "heterogeneous_adex":{"neuron_ids":[f"synthetic:{i}" for i in range(n)],
                     "logical_step":step,"config_fingerprint":"b"*64,
                     "voltage_mV":post.copy()-np.float32(65),"adaptation_pA":post.copy()},
            "extension":{"keep_exact":np.array([-0.,0.,1.],dtype=np.float32),
                         "metadata":[None,True,3,"preserve",-.0]}}

class BridgeFixtures(unittest.TestCase):
    def test_static_binding(self):
        binding,arrays=fixture_binding()
        spec=binding.spec
        ref=tuple(e for row in materialize_reference(spec) for e in row)
        for i,e in enumerate(ref):
            self.assertEqual(e.key,divmod(i,spec.fanout))
            self.assertEqual((e.pre,e.post,e.inhibitory,e.delay),
                             tuple(a[i].item() for a in arrays[:4]))
            self.assertEqual(e.base_weight*float(BASE_SCALE),arrays[4][i].item())
        bad=[]
        for idx in range(5):
            a=[x.copy() for x in arrays]
            a[idx][0]=(not a[idx][0]) if idx==2 else a[idx][0]+1
            bad.append(a)
        bad.append([a[::-1].copy() for a in arrays])
        a=[x.copy() for x in arrays];a[4]=a[4].astype(np.float64);bad.append(a)
        for a in bad:
            with self.assertRaises(ValueError):verify_binding(spec,binding.engine_fingerprint,binding.batch,a)

    def test_sparse_bits_and_arithmetic_counterexample(self):
        binding,arrays=fixture_binding()
        w=np.broadcast_to(arrays[4],binding.shape).copy()
        w[0,0]=-0.0
        w[0,1]=0.0
        tiny=np.nextafter(np.float32(0),np.float32(1))
        w[1,2]=tiny
        base=arrays[4][2]
        self.assertNotEqual(_le32(np.array([base+(tiny-base)],np.float32)).item(),
                            _le32(np.array([tiny],np.float32)).item())
        record=encode_weights(w,binding,3)
        self.assertEqual(record["mode"],"sparse_absolute_bits")
        self.assertEqual(record["changed_count"],3)
        self.assertEqual(record["payload"].nbytes,24)
        decoded=decode_weights(record,binding,3)
        assert_tree_exact(w,decoded)
        self.assertTrue(np.signbit(decoded[0,0]))
        self.assertFalse(np.signbit(decoded[0,1]))
        self.assertEqual(_le32(decoded)[1,2],1)
        # Packed identity explicitly decodes to (batch, presynaptic ID, slot).
        keys=record["payload"].view("<u4").reshape(-1,2)[:,0]
        unpacked=[(int(i)//binding.edge_count,*divmod(int(i)%binding.edge_count,binding.spec.fanout)) for i in keys]
        self.assertEqual(unpacked,[(0,0,0),(0,0,1),(1,0,2)])

    def test_dense_strict_crossover_and_reversion(self):
        binding,a=fixture_binding()
        w=np.broadcast_to(a[4],binding.shape).copy()
        # Change 20 then 21 of 42 weights: strict savings then equal-byte tie.
        allowed=np.flatnonzero(np.broadcast_to(~a[2],binding.shape))
        for count,mode in ((0,"sparse_absolute_bits"),(20,"sparse_absolute_bits"),
                           (21,"dense_absolute_bits"),(30,"dense_absolute_bits"),
                           (0,"sparse_absolute_bits")):
            w[:]=a[4]
            w.ravel()[allowed[:count]]=1.5
            record=encode_weights(w,binding,8)
            self.assertEqual(record["mode"],mode)
            self.assertEqual(record["changed_count"],count)
            self.assertEqual(record["payload"].nbytes,8*count if mode.startswith("sparse") else 168)
            assert_tree_exact(w,decode_weights(record,binding,8))

    def test_preserve_full_checkpoint_and_no_alias(self):
        binding,a=fixture_binding()
        for three in (False,True):
            w=np.broadcast_to(a[4],binding.shape).copy()
            w[1,1]=np.float32(1.125)
            sections=fixture_sections(binding,w,three=three)
            original=deepcopy(sections)
            packed=pack_sections(sections,binding,5)
            self.assertNotIn("weights_nS",packed[CIRCUIT]["plasticity"])
            self.assertIn(KEY,packed[CIRCUIT]["plasticity"])
            assert_tree_exact(original,sections)
            decoded=unpack_sections(packed,binding,5)
            assert_tree_exact(decoded,sections)
            # All nonweight fields are retained even if zero or signed zero.
            sections[CIRCUIT]["plasticity"]["arrival_trace"][:]=99
            sections["extension"]["keep_exact"][:]=99
            assert_tree_exact(original,unpack_sections(packed,binding,5))

    def test_reject_wrong_identity_or_envelope(self):
        binding,a=fixture_binding()
        w=np.broadcast_to(a[4],binding.shape).copy();w[0,0]=1.0
        record=encode_weights(w,binding,5)
        another=Spec(7,5,3,8)
        for b,step in ((Binding(binding.spec,"c"*64,binding.graph_digest,2),5),
                     (verify_binding(another,binding.engine_fingerprint,2,generated_arrays(another)),5),
                     (Binding(binding.spec,binding.engine_fingerprint,binding.graph_digest,1),5),
                     (binding,6),(Binding(binding.spec,binding.engine_fingerprint,"c"*64,2),5)):
            with self.assertRaises(ValueError):decode_weights(record,b,step)
        s=fixture_sections(binding,w)
        with self.assertRaises(ValueError):pack_sections(s,binding,6)
        packed=pack_sections(s,binding,5)
        packed[CIRCUIT]["plasticity"]["weights_nS"]=w
        with self.assertRaises(ValueError):unpack_sections(packed,binding,5)

    def test_reject_invalid_weights(self):
        binding,a=fixture_binding()
        base=np.broadcast_to(a[4],binding.shape).copy()
        for idx,value in ((0,np.nan),(0,np.inf),(0,-.1),(0,2.01),(15,.9)):
            w=base.copy();w.ravel()[idx]=value
            with self.assertRaises(ValueError):encode_weights(w,binding,5)
        with self.assertRaises(ValueError):encode_weights(base.astype(np.float64),binding,5)
        with self.assertRaises(ValueError):encode_weights(base[:1],binding,5)

    def test_reject_corrupt_payload_and_semantics(self):
        binding,a=fixture_binding()
        w=np.broadcast_to(a[4],binding.shape).copy();w[0,:2]=1.5
        record=encode_weights(w,binding,5)
        def rehash(r):
            meta={k:v for k,v in r.items() if k not in ("payload","payload_sha256")}
            r["payload_sha256"]=_payload_hash(meta,r["payload"])
            return r
        bad=deepcopy(record);bad["payload"][4]^=1
        with self.assertRaises(ValueError):decode_weights(bad,binding,5)
        for field,value in (("batch",True),("changed_count",-1),("codec","other"),("mode","unknown"),
                            ("graph_digest","x"*64),("logical_step",6),("policy","other")):
            bad=deepcopy(record);bad[field]=value
            with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)
        # Semantic corruptions even if the accidental-corruption hash is renewed.
        for first_key,second_key,first_value in (
             (0,0,0x3fc00000),(1,0,0x3fc00000),(42,43,0x3fc00000),
             (0,1,int(_le32(a[4])[0])),(0,15,0x3fc00000),
             (0,1,0x7fc00000),(0,1,0xbf800000),(0,1,0x40400000)):
            bad=deepcopy(record);words=bad["payload"].view("<u4").reshape(2,2)
            words[0]=[first_key,first_value];words[1,0]=second_key
            with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)
        bad=deepcopy(record);bad["payload"]=bad["payload"][:-1]
        with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)
        bad=deepcopy(record);bad["payload"]=bad["payload"].astype(np.int64)
        with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)

    def test_dense_changed_count_and_policy_validation(self):
        binding,a=fixture_binding();w=np.broadcast_to(a[4],binding.shape).copy()
        w[:,~a[2]]=1.5
        record=encode_weights(w,binding,5)
        self.assertEqual(record["mode"],"dense_absolute_bits")
        def rehash(r):
            meta={k:v for k,v in r.items() if k not in ("payload","payload_sha256")}
            r["payload_sha256"]=_payload_hash(meta,r["payload"])
            return r
        bad=deepcopy(record);bad["changed_count"]=29
        with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)
        bad=deepcopy(record);bad["changed_count"]=1
        with self.assertRaises(ValueError):decode_weights(rehash(bad),binding,5)

    def test_many_fixture_occupancies(self):
        binding,a=fixture_binding()
        rng=np.random.default_rng(20261227)
        allowed=np.flatnonzero(np.broadcast_to(~a[2],binding.shape))
        sparse=dense=0;bitchecks=0
        # Independent artificial checkpoint samples, no model inference or learning.
        for i in range(64):
            w=np.broadcast_to(a[4],binding.shape).copy()
            count=i%31
            ids=rng.choice(allowed,count,replace=False)
            w.ravel()[ids]=np.float32(1.0)+rng.random(count,dtype=np.float32)
            sections=fixture_sections(binding,w,step=i,three=bool(i%2))
            record=pack_sections(sections,binding,i)
            meta=record[CIRCUIT]["plasticity"][KEY]
            self.assertEqual(meta["changed_count"],count)
            sparse+=meta["mode"]=="sparse_absolute_bits";dense+=meta["mode"]=="dense_absolute_bits"
            decoded=unpack_sections(record,binding,i)
            assert_tree_exact(sections,decoded)
            bitchecks+=w.size
        self.assertEqual((sparse,dense),(44,20))
        print(json.dumps({"synthetic_fixture_checkpoints":64,"weight_bit_positions":bitchecks,
                           "sparse_records":sparse,"dense_records":dense},sort_keys=True))

if __name__=="__main__":
    if sys.argv[1:]==["--engine-probe"]:
        engine_probe()
    elif not sys.argv[1:]:
        unittest.main(verbosity=2)
    else:
        raise SystemExit("use no arguments (fixtures), or --engine-probe (actual CPU Torch)")
