"""Tiny actual-CUDA qualification fixtures; never provision a GPU.

A full 65K benchmark remains a separate future one-shot test. This module
contains no full-scale simulation or provider interaction.
"""
from dataclasses import replace
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch unavailable")
class ActualCudaTargetMajorTests(unittest.TestCase):
    def setUp(self):
        if (not torch.cuda.is_available() or torch.version.cuda is None
                or getattr(torch.version, "hip", None)):
            self.skipTest("requires actual NVIDIA CUDA")

    def test_tiny_modes_and_restore(self):
        from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
        from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
        from evaluation.heterogeneous_learning_benchmark import learning_workload, condition, _check_prepared
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_target_major_learning_circuit import NativeCudaTargetMajorLearningCircuit
        from evaluation.native_metal_tiled_validation import assert_exact_sections, cpu_sections
        raw, drive, reward, budget = learning_workload(32,16,torch.device("cuda"))
        fields = ("spikes","voltage_mV","adaptation_pA",
                  "excitatory_current_pA","inhibitory_current_pA")
        for mode in ("pair", "reward", "competitive"):
            for skip in (True, False):
                with self.subTest(mode=mode, skip_zero_reward=skip):
                    cfg, signal = condition(raw, reward, budget, mode)
                    base = NativeCudaChunkLearningCircuit(cfg, skip_zero_reward=skip,
                                                          skip_inactive_projection=True)
                    cand = NativeCudaTargetMajorLearningCircuit(cfg, skip_zero_reward=skip)
                    a = base.simulate(drive, modulator=signal)
                    b = cand.simulate(drive, modulator=signal)
                    ref = PreparedLearningCircuit(cfg, skip_zero_reward=skip).simulate(drive, modulator=signal)
                    _check_prepared(ref,b,cfg)
                    sections = lambda x: cpu_sections(x.final_state.to_sections(cfg))
                    assert_exact_sections(sections(a), sections(b))
                    for f in fields:
                        assert_exact_sections(getattr(a,f),getattr(b,f))
                    self.assertEqual(base.last_native_dispatches,cand.last_native_dispatches)
                    self.assertEqual(cand.last_native_host_calls,1)
                    left = None if signal is None else signal[:8]
                    right = None if signal is None else signal[8:]
                    first = cand.simulate(drive[:8],modulator=left)
                    restored = HeterogeneousCircuitState.from_sections(
                        first.final_state.to_sections(cfg),cfg,expected_logical_step=8)
                    last = cand.simulate(drive[8:],initial_state=restored,modulator=right)
                    assert_exact_sections(sections(b), sections(last))
                    for f in fields:
                        assert_exact_sections(getattr(b,f),torch.cat([getattr(first,f),getattr(last,f)]))
                    # Valid, distinct nonfactorable per-edge arrival values,
                    # including signed zero; eligibility only on excitatory
                    # edges. Both arms start from identical canonical state.
                    pl = restored.plasticity
                    e = cfg.connectivity.edge_count
                    ar = torch.arange(e,device=drive.device,dtype=torch.float32).reshape(1,e)/max(1,e)
                    ar[0,0] = -0.0
                    kwargs = dict(arrival_trace=ar)
                    if signal is not None:
                        el = ar.neg()
                        el[:,cfg.connectivity.is_inhibitory] = 0.0
                        kwargs["eligibility"] = el
                    perturbed = replace(restored, plasticity=replace(pl,**kwargs))
                    perturbed.validate(cfg)
                    frozen = cpu_sections(perturbed.to_sections(cfg))
                    ap = base.simulate(drive[8:],initial_state=perturbed,modulator=right)
                    bp = cand.simulate(drive[8:],initial_state=perturbed,modulator=right)
                    for f in fields:
                        assert_exact_sections(getattr(ap,f),getattr(bp,f))
                    assert_exact_sections(sections(ap),sections(bp))
                    assert_exact_sections(frozen,cpu_sections(perturbed.to_sections(cfg)))
                    # A corrupted but in-range private permutation must reject
                    # before native work and cannot mutate caller checkpoint.
                    old = cand._target_major_layout.private.order.clone()
                    cand._target_major_layout.private.order[0] = old[1]
                    try:
                        with self.assertRaises(ValueError):
                            cand.simulate(drive[8:],initial_state=perturbed,modulator=right)
                    finally:
                        cand._target_major_layout.private.order.copy_(old)
                    assert_exact_sections(frozen,cpu_sections(perturbed.to_sections(cfg)))

    def test_empty_and_non_power_of_two_delay(self):
        from core.sparse_connectivity import SparseConnectivity
        from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
        from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
        from evaluation.native_cuda_target_major_learning_circuit import NativeCudaTargetMajorLearningCircuit
        from evaluation.native_metal_tiled_validation import assert_exact_sections, cpu_sections
        raw, drive, reward, budget = learning_workload(32,8,torch.device("cuda"))
        g = raw.connectivity
        for empty in (True, False):
            with self.subTest(empty=empty):
                if empty:
                    graph = SparseConnectivity(g.pre_indices[:0],g.post_indices[:0],
                                               g.weights_nS[:0],g.is_inhibitory[:0],g.n_pre,g.n_post)
                    cfg = replace(raw,connectivity=graph,delay_steps=())
                else:
                    cfg = replace(raw,delay_steps=tuple(1+i%3 for i in range(g.edge_count)))
                cfg, _ = condition(cfg,reward,budget,"pair")
                a = NativeCudaChunkLearningCircuit(cfg,skip_inactive_projection=True).simulate(drive)
                b = NativeCudaTargetMajorLearningCircuit(cfg).simulate(drive)
                for f in ("spikes","voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"):
                    assert_exact_sections(getattr(a,f),getattr(b,f))
                assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),
                                      cpu_sections(b.final_state.to_sections(cfg)))


if __name__ == "__main__":
    unittest.main()
