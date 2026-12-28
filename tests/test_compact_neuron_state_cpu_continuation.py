"""Mandatory bounded actual CPU checkpoint continuation in pinned repository.

Not executed locally where Torch is absent. Normal CI discovery must execute
these tests with existing CPU PyTorch and NumPy; no skip or fallback.
"""
from hashlib import sha1
from pathlib import Path
import tempfile
import unittest


def _git_blob(path):
    raw=path.read_bytes()
    return sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()


def _verify_existing_sources():
    root=Path(__file__).resolve().parents[1]
    if _git_blob(root/"scripts/procedural_checkpoint_bridge.py")!="3955750cd641716b5d35617e313f338b4ab270a8":
        raise RuntimeError("original procedural checkpoint bridge source changed")
    from scripts.procedural_checkpoint_bridge import verify_source_pins
    verify_source_pins(root)


class ProspectiveActualCPUContinuation(unittest.TestCase):
    def test_actual_torch_adapter_signed_words_only(self):
        _verify_existing_sources()
        # Fabricated finite voltage/adaptation values for actual storage-bit
        # checking, not a simulated biological trajectory.
        import struct
        import torch
        from core.adaptive_dynamics import AdExParameters, AdExState
        from core.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState
        from evaluation.compact_neuron_state_boundary import (
            binding_from_actual_configuration,pack_sections,unpack_sections,
            SECTION as NEURON,PACKED,
        )
        config=HeterogeneousAdExConfiguration(("a","b"),(AdExParameters(),AdExParameters()))
        binding=binding_from_actual_configuration(config,dt_ms=.2,substeps=4,batches=1,page_neurons=2)
        def tensor(words):
            data=bytearray(struct.pack("<II",*words))
            return torch.frombuffer(data,dtype=torch.float32).clone().reshape(1,2)
        def bits(t):
            return bytes(t.detach().contiguous().view(torch.uint8).reshape(-1).tolist())
        v=tensor((0x80000000,1))
        w=tensor((0,0x80000001))
        state=HeterogeneousAdExRuntimeState.capture(AdExState(v,w),configuration=config,
                                                   logical_step=1,dt_ms=.2,substeps=4)
        sections=state.to_sections()
        packed,_=pack_sections(sections,binding,expected_logical_step=1,packed_coexistence_cap=2**24)
        decoded=unpack_sections(packed,binding,expected_logical_step=1,packed_coexistence_cap=2**24)
        restored=HeterogeneousAdExRuntimeState.from_sections(
            decoded,configuration=config,dt_ms=.2,substeps=4,expected_logical_step=1)
        self.assertEqual(bits(v),bits(restored.neuron.voltage_mV))
        self.assertEqual(bits(w),bits(restored.neuron.adaptation_pA))
        self.assertEqual(bits(v),bits(sections[NEURON]["voltage_mV"]))
        self.assertEqual(bits(w),bits(sections[NEURON]["adaptation_pA"]))
        bad={NEURON:dict(packed[NEURON],voltage_mV=v)}
        with self.assertRaises(ValueError):
            unpack_sections(bad,binding,expected_logical_step=1,packed_coexistence_cap=2**24)
        bad={NEURON:dict(sections[NEURON],voltage_mV=tensor((0x7f800000,0)))}
        with self.assertRaises(ValueError):
            pack_sections(bad,binding,expected_logical_step=1,packed_coexistence_cap=2**24)
        bad={NEURON:dict(packed[NEURON])}
        bad[NEURON][PACKED]=packed[NEURON][PACKED].clone()
        bad[NEURON][PACKED][-1]^=1
        with self.assertRaises(ValueError):
            unpack_sections(bad,binding,expected_logical_step=1,packed_coexistence_cap=2**24)

    def test_original_checkpoint_and_all_state_exact(self):
        _verify_existing_sources()  # 22 original exact existing source blobs.
        from scripts.procedural_checkpoint_bridge import (
            assert_tree_exact, generated_arrays, verify_binding, BASE_SCALE,
        )
        import numpy as np
        import torch
        from scripts.procedural_connectivity_proof import Spec, materialize_reference
        from core.adaptive_dynamics import AdExParameters
        from core.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.sparse_connectivity import SparseConnectivity
        from core.synaptic_plasticity import PairSTDPParameters
        from core.eligibility_traces import ThreeFactorSTDPParameters
        from core.heterogeneous_adex_circuit import (
            HeterogeneousCircuitConfiguration, HeterogeneousCircuitState,
            simulate_heterogeneous_circuit, SECTION,
        )
        from core.brain_state import BrainStateManager, BrainStateSnapshot
        from evaluation.compact_neuron_state_boundary import (
            binding_from_actual_configuration, pack_sections, unpack_sections,
            SECTION as NEURON, PACKED, FIELD_NAMES,
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        def npvalue(x):
            if torch.is_tensor(x):
                self.assertEqual(x.device.type,"cpu")
                return x.detach().contiguous().numpy()
            return x
        def tensor(x): return torch.from_numpy(x.copy())

        # Exact preexisting bounded synthetic independent graph oracle fixture,
        # no human data or changed procedural generation.
        spec=Spec(13,9,3,7)
        reference=tuple(e for row in materialize_reference(spec) for e in row)
        arrays=(np.asarray([e.pre for e in reference],dtype=np.int64),
                np.asarray([e.post for e in reference],dtype=np.int64),
                np.asarray([e.inhibitory for e in reference],dtype=np.bool_),
                np.asarray([e.delay for e in reference],dtype=np.int64),
                np.asarray([e.base_weight for e in reference],dtype=np.float32)*BASE_SCALE)
        for a,b in zip(arrays,generated_arrays(spec),strict=True): assert_tree_exact(a,b)
        graph=SparseConnectivity(tensor(arrays[0]),tensor(arrays[1]),tensor(arrays[4]),
                                 tensor(arrays[2]),spec.n,spec.n)
        neurons=HeterogeneousAdExConfiguration(tuple(f"synthetic:{i}" for i in range(spec.n)),
                                                tuple(AdExParameters() for _ in range(spec.n)))
        target=reference[0]
        self.assertTrue(target.pre==0 and not target.inhibitory and target.post!=0)

        # Predeclare a budget-active synthetic stimulus before ever running
        # the actual test: choose the first maximum-incoming target, an
        # unsaturated known E edge into it, and cap at its exactly
        # representable initial total (weights are integer / 16).
        incoming=[float(arrays[4][(~arrays[2]) & (arrays[1]==j)].sum())
                  for j in range(spec.n)]
        budget=max(incoming)
        budget_target=incoming.index(budget)
        budget_edge=next(e for e in reference if not e.inhibitory
                         and e.post==budget_target and float(e.base_weight)*float(BASE_SCALE)<2.)
        self.assertGreater(budget,0.)

        def stimulus(edge):
            delay=edge.delay
            current=torch.zeros((48,2,spec.n),dtype=torch.float32,device="cpu")
            reward=torch.zeros((48,2),dtype=torch.float32,device="cpu")
            for t in (0,12,24,36):
                current[t,0,edge.pre]=1e6
                current[t,0,spec.n_exc]=1e6
                current[t+delay+1,0,edge.post]=1e6
                current[t+delay+3,0,edge.pre]=1e6
                reward[t+delay+2,0]=1.
                reward[t+delay+4,0]=-.5
            return current,reward,delay
        pair=PairSTDPParameters(a_plus=.1,a_minus=.12,weight_max=2.)
        three=ThreeFactorSTDPParameters(a_plus=.1,a_minus=.12,learning_rate=1.,weight_max=2.)
        modes=(("fixed",None,None),("pair",pair,None),("three_factor_budget",three,budget))
        for name,parameters,cap in modes:
            with self.subTest(mode=name):
                config=HeterogeneousCircuitConfiguration(
                    neurons,graph,tuple(int(d) for d in arrays[3]),.2,
                    provenance_fingerprint=spec.fingerprint,plasticity_parameters=parameters,
                    excitatory_budget_nS=cap,
                )
                actual=(npvalue(graph.pre_indices),npvalue(graph.post_indices),npvalue(graph.is_inhibitory),
                        np.asarray(config.delay_steps,dtype=np.int64),npvalue(graph.weights_nS))
                verify_binding(spec,config.fingerprint(),2,actual)
                binding=binding_from_actual_configuration(neurons,dt_ms=config.dt_ms,
                             substeps=config.substeps,batches=2,page_neurons=4)
                is_reward=name=="three_factor_budget"
                current,reward,delay=stimulus(budget_edge if is_reward else target)
                def mod(a,b): return {"modulator":reward[a:b]} if is_reward else {}
                full=simulate_heterogeneous_circuit(config,current,**mod(0,48))
                full_sections=full.final_state.to_sections(config)
                self.assertTrue(bool(full.spikes.any()),"vacuous spike fixture")
                if is_reward:
                    # Independently require the budget to actually matter; if
                    # this frozen fixture is inconclusive, report no gate pass.
                    without=HeterogeneousCircuitConfiguration(
                        neurons,graph,tuple(int(d) for d in arrays[3]),.2,
                        provenance_fingerprint=spec.fingerprint,
                        plasticity_parameters=parameters,excitatory_budget_nS=None)
                    # Measure immediately after the predeclared first
                    # positive reward (no outcome-dependent split choice).
                    check_step=delay+3
                    uncapped=simulate_heterogeneous_circuit(without,current[:check_step],
                                                             modulator=reward[:check_step])
                    capped=simulate_heterogeneous_circuit(config,current[:check_step],
                                                           modulator=reward[:check_step])
                    wc=capped.final_state.to_sections(config)[SECTION]["plasticity"]["weights_nS"]
                    wu=uncapped.final_state.to_sections(without)[SECTION]["plasticity"]["weights_nS"]
                    mask=(~graph.is_inhibitory) & (graph.post_indices==budget_target)
                    tol=budget*16*torch.finfo(torch.float32).eps
                    self.assertGreater(float(wu[0,mask].sum()),budget+tol,
                                       "uncapped target did not exceed declared budget; do not qualify")
                    self.assertLessEqual(float(wc[0,mask].sum()),budget+tol)
                    self.assertNotEqual(npvalue(wc).tobytes(),npvalue(wu).tobytes(),
                                        "budget effect not established; do not qualify")
                seen=dict(changed=False,pending_exc=False,pending_inh=False,
                          learned=False,arrival=False,post=False,history=False,eligibility=False)
                for split in sorted({1,delay+2,delay+3,20,33}):
                    first=simulate_heterogeneous_circuit(config,current[:split],**mod(0,split))
                    canonical=first.final_state.to_sections(config)
                    src=dict(canonical, extension={
                        "preserve_signed_zero":torch.tensor([-0.,0.,1.],dtype=torch.float32),
                        "metadata":[None,True,3,"fixture",-0.]})
                    encoded,stats=pack_sections(src,binding,expected_logical_step=split,
                                                packed_coexistence_cap=2**24)
                    seen["changed"]|=any(f["count"]>0 for f in stats["fields"])
                    seen["pending_exc"]|=bool(torch.count_nonzero(canonical[SECTION]["pending_excitatory_nS"]))
                    seen["pending_inh"]|=bool(torch.count_nonzero(canonical[SECTION]["pending_inhibitory_nS"]))
                    if parameters is not None:
                        p=canonical[SECTION]["plasticity"]
                        seen["learned"]|=npvalue(p["weights_nS"]).tobytes()!=np.broadcast_to(
                            arrays[4],p["weights_nS"].shape).tobytes()
                        for field,label in (("arrival_trace","arrival"),("post_trace","post"),
                                            ("spike_history","history"),("eligibility","eligibility")):
                            if field in p: seen[label]|=bool(torch.count_nonzero(p[field]))
                    self.assertIn(PACKED,encoded[NEURON])
                    self.assertTrue(all(f not in encoded[NEURON] for f in FIELD_NAMES))
                    self.assertEqual(set(encoded),set(src))
                    # The original engine API must never accept packed state.
                    with self.assertRaises(ValueError):
                        HeterogeneousCircuitState.from_sections(encoded,config,expected_logical_step=split)
                    with tempfile.TemporaryDirectory(prefix="adelie-neuron-state-") as d:
                        manager=BrainStateManager(Path(d))
                        manager.save(BrainStateSnapshot(sections=encoded,logical_step=split,
                            model_version="synthetic-neuron-field-proof-v1",
                            metadata={"scope":"prospective_small_cpu"}))
                        snap=manager.load(map_location="cpu")
                        self.assertEqual(snap.logical_step,split)
                        self.assertEqual(snap.model_version,"synthetic-neuron-field-proof-v1")
                        self.assertEqual(snap.metadata,{"scope":"prospective_small_cpu"})
                        decoded=unpack_sections(snap.sections,binding,expected_logical_step=split,
                                                packed_coexistence_cap=2**24)
                    assert_tree_exact(src,decoded,npvalue)
                    restored=HeterogeneousCircuitState.from_sections(decoded,config,expected_logical_step=split)
                    assert_tree_exact(canonical,restored.to_sections(config),npvalue)
                    second=simulate_heterogeneous_circuit(config,current[split:],initial_state=restored,**mod(split,48))
                    for field in ("voltage_mV","adaptation_pA","spikes","excitatory_current_pA","inhibitory_current_pA"):
                        assert_tree_exact(torch.cat((getattr(first,field),getattr(second,field))),
                                          getattr(full,field),npvalue)
                    assert_tree_exact(full_sections,second.final_state.to_sections(config),npvalue)
                    assert_tree_exact(canonical,restored.to_sections(config),npvalue)
                    assert_tree_exact(canonical,first.final_state.to_sections(config),npvalue)
                required=["changed","pending_exc","pending_inh"]
                if parameters is not None: required+=["learned","arrival","post","history"]
                if is_reward: required+=["eligibility"]
                self.assertTrue(all(seen[x] for x in required),f"vacuous fixture: {seen}")


if __name__=="__main__":
    unittest.main()
