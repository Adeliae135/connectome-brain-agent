"""Actual tiny synthetic prepared-CPU continuation gate; no timing or RSS claim."""
from copy import deepcopy
from hashlib import sha1
from pathlib import Path
import json
import tempfile
import numpy as np
import pytest
import torch
from core.adaptive_dynamics import AdExParameters
from core.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration, HeterogeneousCircuitState, simulate_heterogeneous_circuit, SECTION
from core.sparse_connectivity import SparseConnectivity
from core.synaptic_plasticity import PairSTDPParameters
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
from core.brain_state import BrainStateManager, BrainStateSnapshot
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation import page_bitmap_checkpoint_boundary as page
from scripts import procedural_checkpoint_bridge as b
from scripts.procedural_connectivity_proof import materialize_reference

ROOT=Path(__file__).resolve().parents[1]
PINS={
    'evaluation/page_bitmap_checkpoint_boundary.py':'0275041697754c0324a92eac20ba4b773c3a4e0c',
    'core/execution/prepared_heterogeneous_circuit.py':'8445756e0846bda7d20be29759bc52af1ca4f2ed',
    'core/_legacy/prepared_heterogeneous_circuit.py':'fd9d11aba94fbc426e7a8bc8baf87106072c8cc3',
    'core/execution/compiled_plasticity.py':'062a84da928db0c970c1ca035853cfffe3dc1976',
    'core/_legacy/compiled_plasticity.py':'c40f633bda0df0280c4ce575d1282ff77a5a163b',
    'evaluation/heterogeneous_circuit_benchmark.py':'13702ea72861458b448cb37d8a41f476b9314a1e',
}
FIELDS=('voltage_mV','adaptation_pA','spikes','excitatory_current_pA','inhibitory_current_pA')
BATCH=2
STEPS=48
META={'scope':'synthetic_prepared_page_checkpoint_continuation'}


def pins():
    page.verify_source_blobs(ROOT)
    for path,expected in PINS.items():
        raw=(ROOT/path).read_bytes()
        if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=expected:
            raise RuntimeError('prepared page continuation pin drift: '+path)


def to_np(x):
    if torch.is_tensor(x):
        if x.device.type!='cpu': raise ValueError('CPU only')
        return x.detach().contiguous().numpy()
    return x


def from_np(x): return torch.from_numpy(x.copy())


def circuit_arrays(cfg):
    g=cfg.connectivity
    return (to_np(g.pre_indices),to_np(g.post_indices),to_np(g.is_inhibitory),
            np.asarray(cfg.delay_steps,dtype=np.int64),to_np(g.weights_nS))


def fixture(mode):
    # Exact pre-existing #540 stimulus/topology; artificial high drive,
    # not a physiological pulse or biological fitting claim.
    spec=b.Spec(13,9,3,7)
    arrays=b.generated_arrays(spec)
    edges=tuple(e for row in materialize_reference(spec) for e in row)
    independent=(np.asarray([e.pre for e in edges],dtype=np.int64),
                 np.asarray([e.post for e in edges],dtype=np.int64),
                 np.asarray([e.inhibitory for e in edges],dtype=np.bool_),
                 np.asarray([e.delay for e in edges],dtype=np.int64),
                 np.asarray([e.base_weight for e in edges],dtype=np.float32)*b.BASE_SCALE)
    for actual,ref in zip(arrays,independent): b.assert_tree_exact(actual,ref)
    g=SparseConnectivity(from_np(arrays[0]),from_np(arrays[1]),from_np(arrays[4]),from_np(arrays[2]),spec.n,spec.n)
    neurons=HeterogeneousAdExConfiguration(tuple(f'synthetic:{i}' for i in range(spec.n)),tuple(AdExParameters() for _ in range(spec.n)))
    edge=edges[0];delay=edge.delay
    assert edge.pre==0 and not edge.inhibitory and edge.post!=0
    current=torch.zeros((STEPS,BATCH,spec.n),dtype=torch.float32,device='cpu')
    reward=torch.zeros((STEPS,BATCH),dtype=torch.float32,device='cpu')
    for t in (0,12,24,36):
        current[t,0,0]=1e6
        current[t,0,spec.n_exc]=1e6
        current[t+delay+1,0,edge.post]=1e6
        current[t+delay+3,0,0]=1e6
        reward[t+delay+2,0]=1.0
        reward[t+delay+4,0]=-0.5
    initial_max=max(float(arrays[4][(~arrays[2]) & (arrays[1]==j)].sum()) for j in range(spec.n))
    if mode=='pair':
        params=PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=2.0)
        signal=None;budget=None
    else:
        assert mode=='three_factor_budget'
        params=ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,learning_rate=1.0,weight_max=2.0)
        signal=reward;budget=initial_max+.125
    cfg=HeterogeneousCircuitConfiguration(neurons,g,tuple(int(d) for d in arrays[3]),.2,
        provenance_fingerprint=spec.fingerprint,plasticity_parameters=params,excitatory_budget_nS=budget)
    return spec,cfg,current,signal,delay


def manager_roundtrip(sections,step):
    with tempfile.TemporaryDirectory(prefix='page-prepared-continuation-') as d:
        manager=BrainStateManager(Path(d))
        model='prepared-page-continuation-v1'
        saved=BrainStateSnapshot(sections=sections,logical_step=step,model_version=model,metadata=META)
        manifest=manager.save(saved)
        loaded=manager.load(map_location='cpu')
        assert loaded.logical_step==step and loaded.model_version==model and loaded.metadata==META
        assert loaded.created_at==saved.created_at and manifest.payload_bytes>0
        result=dict(loaded.sections)
        b.assert_tree_exact(sections,result,to_np)
        return result,int(manifest.payload_bytes)


def strict_trace(first,second,full):
    for key in FIELDS:
        b.assert_tree_exact(torch.cat((getattr(first,key),getattr(second,key))),getattr(full,key),to_np)


def changed_count(weight,base):
    return int(np.count_nonzero(b._le32(to_np(weight))!=base))


@pytest.mark.parametrize('projection',['dense','active_csr'])
@pytest.mark.parametrize('mode',['pair','three_factor_budget'])
def test_page_prepared_actual_continuation(mode,projection):
    pins();assert SECTION==b.CIRCUIT
    old_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        spec,cfg,drive,signal,delay=fixture(mode)
        fingerprint=cfg.fingerprint()
        arrays=circuit_arrays(cfg)
        binding=b.verify_binding(spec,fingerprint,BATCH,arrays)
        base=np.broadcast_to(b._le32(arrays[4]),binding.shape)
        slots=BATCH*binding.edge_count
        def make():
            engine=PreparedLearningCircuit(cfg,skip_zero_reward=True,recheck_configuration=False,
                projection_mode=projection,validation_mode='reference',dynamics_mode='eager',learning_mode='eager',flat_history=False)
            assert engine.config_fingerprint==fingerprint
            # Test-only check of owned immutable graph snapshot, never mutate it.
            b.verify_binding(spec,fingerprint,BATCH,circuit_arrays(engine._config))
            assert engine.dynamics_backend_compile_calls==0 and engine.projection_backend_compile_calls==0 and not engine.learning_backend_compile_calls
            return engine
        def run(start,end,state=None):
            return make().simulate(drive[start:end],initial_state=state,modulator=None if signal is None else signal[start:end])
        full=run(0,STEPS)
        reference=simulate_heterogeneous_circuit(cfg,drive,modulator=signal)
        for key in FIELDS:
            actual,expected=getattr(full,key),getattr(reference,key)
            if key=='spikes': assert torch.equal(actual,expected)
            else: torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
        final_tree=full.final_state.to_sections(cfg)
        _assert_sections(final_tree,reference.final_state.to_sections(cfg),rtol=1e-5,atol=1e-5)
        assert torch.count_nonzero(full.spikes).item()>0
        final_weight=final_tree[SECTION]['plasticity']['weights_nS']
        assert changed_count(final_weight,base)>0
        b.encode_weights(to_np(final_weight),binding,STEPS)
        seen={k:False for k in ('learned','suffix_changed','arrival','post','history','pending_exc','pending_inh','eligibility')}
        report=[]
        for split in sorted({1,delay+2,delay+3,20,33}):
            first=run(0,split);sections=first.final_state.to_sections(cfg);original=deepcopy(sections)
            plastic=sections[SECTION]['plasticity'];weight=plastic['weights_nS']
            m=changed_count(weight,base)
            suffix_delta=int(np.count_nonzero(b._le32(to_np(weight))!=b._le32(to_np(final_weight))))
            seen['learned']|=m>0;seen['suffix_changed']|=suffix_delta>0
            for field,label in (('arrival_trace','arrival'),('post_trace','post'),('spike_history','history'),('eligibility','eligibility')):
                if field in plastic: seen[label]|=bool(torch.count_nonzero(plastic[field]))
            seen['pending_exc']|=bool(torch.count_nonzero(sections[SECTION]['pending_excitatory_nS']))
            seen['pending_inh']|=bool(torch.count_nonzero(sections[SECTION]['pending_inhibitory_nS']))
            canonical,bc=manager_roundtrip(sections,split)
            old_packed=b.pack_sections(sections,binding,split,to_np,from_np)
            old_loaded,bo=manager_roundtrip(old_packed,split)
            old=b.unpack_sections(old_loaded,binding,split,to_np,from_np)
            packed,enc=page.pack_sections(sections,spec,fingerprint,BATCH,arrays,split,packed_limit_bytes=page.pack_named_budget(slots))
            loaded,bp=manager_roundtrip(packed,split);packed_snapshot=deepcopy(loaded)
            frame_bytes=loaded[SECTION]['plasticity'][page.KEY].numel()
            decoded,dec=page.unpack_sections(loaded,spec,fingerprint,BATCH,arrays,split,packed_limit_bytes=page.unpack_named_budget(slots,frame_bytes))
            assert enc['changed_bit_count']==dec['changed_bit_count']==m
            assert enc['immutable_cold']==4*slots+frame_bytes
            for tree in (canonical,old,decoded):
                b.assert_tree_exact(original,tree,to_np)
                state=HeterogeneousCircuitState.from_sections(tree,cfg,expected_logical_step=split)
                b.assert_tree_exact(original,state.to_sections(cfg),to_np)
                second=run(split,STEPS,state)
                strict_trace(first,second,full)
                b.assert_tree_exact(final_tree,second.final_state.to_sections(cfg),to_np)
                b.assert_tree_exact(original,state.to_sections(cfg),to_np)
                b.assert_tree_exact(original,tree,to_np)
            b.assert_tree_exact(original,sections,to_np)
            b.assert_tree_exact(original,first.final_state.to_sections(cfg),to_np)
            b.assert_tree_exact(packed_snapshot,loaded,to_np)
            b.verify_binding(spec,fingerprint,BATCH,circuit_arrays(cfg))
            report.append(dict(split=split,changed_weights=m,suffix_changed_weights=suffix_delta,
                mode=enc['page_mode'],weight_bytes=4*slots,page_frame_bytes=frame_bytes,
                immutable_base_plus_frame_bytes=enc['immutable_cold'],
                canonical_serialized_bytes=bc,v1_serialized_bytes=bo,page_serialized_bytes=bp))
        mandatory=['learned','suffix_changed','arrival','post','history','pending_exc','pending_inh']
        if signal is not None: mandatory.append('eligibility')
        assert all(seen[k] for k in mandatory),seen
        print(json.dumps(dict(scope='actual_tiny_synthetic_prepared_cpu_continuation',mode=mode,projection=projection,
            nonvacuous=seen,independent_reference_pass=True,bitwise_same_mode_pass=True,
            budget_configured=signal is not None,budget_activity_claim=False,
            rows=report,performance_or_rss_measured=False),sort_keys=True))
    finally: torch.set_num_threads(old_threads)
