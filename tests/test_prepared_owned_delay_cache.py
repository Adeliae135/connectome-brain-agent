"""Small opt-in CPU parity and rejection tests; never a speed benchmark."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from core.heterogeneous_adex_circuit import (
    HeterogeneousCircuitConfiguration, simulate_heterogeneous_circuit,
)
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation import compact_cpu_storage_measurement as original
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.prepared_delay_max_cache import DelayMaxCacheLearningCPU
from evaluation.prepared_owned_delay_cache import SingleOwnedDelayCacheLearningCPU

ARMS = (PreparedLearningCircuit, DelayMaxCacheLearningCPU, SingleOwnedDelayCacheLearningCPU)
CACHE_ARMS = ARMS[1:]
OPTIONS = dict(projection_mode="fused_active_csr_i32", dynamics_mode="eager",
               learning_mode="eager", validation_mode="reference",
               skip_zero_reward=True, recheck_configuration=False, flat_history=False)


def fixture(mode="competitive", steps=24):
    cfg, drive, reward, cap = learning_workload(32, steps, torch.device("cpu"), edges_per_neuron=16)
    cfg, signal = condition(cfg, reward, cap, mode)
    return cfg, drive, signal


def portion(signal, start, stop=None):
    return None if signal is None else signal[start:stop]


def create(cls, cfg):
    return cls(cfg, **OPTIONS)


def params(cfg):
    g = cfg.connectivity
    return tuple(getattr(g, field) for field in original.GRAPH_FIELDS)


class TestSingleOwnedCacheCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prior_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.prior_threads)

    def _ownership(self, cfg, arms):
        for cls, c in arms.items():
            self.assertIs(type(c), cls)
            self.assertIs(c._config, c._bound_config)
            self.assertIsNot(c._config, cfg)
            self.assertIs(c._config.delay_steps, cfg.delay_steps)
            self.assertIs(c._learner.delays, cfg.delay_steps)
            self.assertIs(c._learner.graph, c._config.connectivity)
            self.assertIsNot(c._config.connectivity, cfg.connectivity)
            self.assertEqual(c._config.max_delay, cfg.max_delay)
            self.assertEqual(c._learner.max_delay, cfg.max_delay)
            self.assertEqual(c.config_fingerprint, cfg.fingerprint())
            for n in ("neurons", "conductance", "plasticity_parameters"):
                self.assertIsNot(getattr(c._config, n), getattr(cfg, n))
            for a, b, guard in zip(params(cfg), params(c._config), c._graph_guard, strict=True):
                original._compare(a, b, exact=True)
                original._compare(b, guard, exact=True)
                if a.numel():
                    self.assertNotEqual(a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr())
                    self.assertNotEqual(b.untyped_storage().data_ptr(), guard.untyped_storage().data_ptr())
            original._compare(torch.signbit(cfg.connectivity.weights_nS), c._weight_sign_guard, exact=True)
            for name in ("_check_static_graph", "_validate_checkpoint", "_simulate_body", "_run_tensor_chunk"):
                self.assertIs(getattr(c, name).__func__, getattr(PreparedFixedCircuit, name))
            self.assertIs(c.simulate.__func__, PreparedLearningCircuit.simulate)
            c._check_static_graph()
        base = arms[ARMS[0]]
        for cls in CACHE_ARMS:
            self.assertEqual(original._storage(base), original._storage(arms[cls]))
            original._compare(params(base._config), params(arms[cls]._config), exact=True)

    def test_pair_and_three_factor_full_cross_restore(self):
        for mode in ("pair", "competitive"):
            with self.subTest(mode=mode):
                cfg, drive, signal = fixture(mode)
                prefix = simulate_heterogeneous_circuit(cfg, drive[:8], modulator=portion(signal, 0, 8))
                checkpoint = prefix.final_state.to_sections(cfg)
                start_hash = original._digest(checkpoint)
                continuation, reward = drive[8:], portion(signal, 8)
                rstart = original._restore(checkpoint, cfg, 8)
                reference = simulate_heterogeneous_circuit(cfg, continuation, initial_state=rstart, modulator=reward)
                original._preserve(rstart, checkpoint, cfg)
                arms = {cls: create(cls, cfg) for cls in ARMS}
                self._ownership(cfg, arms)
                traces = {}
                for cls, c in arms.items():
                    state = original._restore(checkpoint, cfg, 8)
                    traces[cls] = c.simulate(continuation, initial_state=state, modulator=reward)
                    original._preserve(state, checkpoint, cfg)
                    original._check_trace(traces[cls], reference, cfg, exact=False)
                baseline = traces[ARMS[0]]
                self.assertEqual(baseline.final_state.neuron.logical_step, 24)
                for cls in CACHE_ARMS:
                    original._check_trace(traces[cls], baseline, cfg, exact=True)
                plastic = baseline.final_state.plasticity
                initial = original._restore(checkpoint, cfg, 8).plasticity
                self.assertGreater(int(baseline.spikes.sum()), 0)
                self.assertGreater(int(plastic.arrival_trace.count_nonzero()), 0)
                self.assertGreater(int(plastic.post_trace.count_nonzero()), 0)
                self.assertGreater(int((plastic.weights_nS != initial.weights_nS).count_nonzero()), 0)
                if mode == "competitive":
                    self.assertGreater(int(plastic.eligibility.count_nonzero()), 0)
                mask = cfg.connectivity.is_inhibitory
                original._compare(plastic.weights_nS[:, mask], initial.weights_nS[:, mask], exact=True)
                left, middle = {}, {}
                for cls in CACHE_ARMS:
                    state = original._restore(checkpoint, cfg, 8)
                    left[cls] = arms[cls].simulate(continuation[:8], initial_state=state,
                                                   modulator=portion(reward, 0, 8))
                    original._preserve(state, checkpoint, cfg)
                    middle[cls] = left[cls].final_state.to_sections(cfg)
                original._check_trace(left[CACHE_ARMS[0]], left[CACHE_ARMS[1]], cfg, exact=True)
                for i, cls in enumerate(CACHE_ARMS):
                    other = CACHE_ARMS[1-i]
                    state = original._restore(middle[other], cfg, 16)
                    tail = arms[cls].simulate(continuation[8:], initial_state=state,
                                              modulator=portion(reward, 8))
                    for field in original.FIELDS:
                        original._compare(torch.cat((getattr(left[cls], field), getattr(tail, field))),
                                          getattr(traces[cls], field), exact=True)
                    original._compare(tail.final_state.to_sections(cfg),
                                      baseline.final_state.to_sections(cfg), exact=True)
                    original._preserve(state, middle[other], cfg)
                    original._preserve(left[cls].final_state, middle[cls], cfg)
                self.assertEqual(original._digest(checkpoint), start_hash)
                self._ownership(cfg, arms)

    def test_duplicate_and_empty_graph_control(self):
        cfg, drive, _ = fixture("pair", steps=8)
        g = cfg.connectivity
        pre, post, weights, mask = (x.clone() for x in params(cfg))
        pre[:2] = 1
        post[:2] = 2
        mask[:2] = False
        ds = list(cfg.delay_steps)
        ds[:2] = [1, 1]
        duplicate = replace(cfg, connectivity=replace(g, pre_indices=pre, post_indices=post,
                                                       weights_nS=weights, is_inhibitory=mask),
                            delay_steps=tuple(ds))
        empty = replace(cfg, connectivity=replace(g, pre_indices=pre[:0].clone(), post_indices=post[:0].clone(),
                                                   weights_nS=weights[:0].clone(), is_inhibitory=mask[:0].clone()),
                        delay_steps=())
        for variant in (duplicate, empty):
            with self.subTest(edges=variant.connectivity.edge_count):
                arms = {cls: create(cls, variant) for cls in ARMS}
                self._ownership(variant, arms)
                outputs = {cls: c.simulate(drive) for cls, c in arms.items()}
                ref = simulate_heterogeneous_circuit(variant, drive)
                for cls in ARMS:
                    original._check_trace(outputs[cls], ref, variant, exact=False)
                    original._check_trace(outputs[cls], outputs[ARMS[0]], variant, exact=True)

    def test_caller_graph_mutation_independent_and_owned_mutation_refused(self):
        cfg, drive, _ = fixture("pair", steps=8)
        immutable = deepcopy(cfg)
        arms = {cls: create(cls, cfg) for cls in CACHE_ARMS}
        ref = simulate_heterogeneous_circuit(immutable, drive)
        cfg.connectivity.weights_nS.data[0] = 123.
        outputs = {cls: arm.simulate(drive) for cls, arm in arms.items()}
        for cls in CACHE_ARMS:
            original._compare(params(arms[cls]._config), params(immutable), exact=True)
            original._check_trace(outputs[cls], ref, immutable, exact=False)
        original._check_trace(outputs[CACHE_ARMS[0]], outputs[CACHE_ARMS[1]], immutable, exact=True)
        for arm in arms.values():
            arm._config.connectivity.weights_nS.data[0] += .01
            with self.assertRaisesRegex(ValueError, "prepared static graph changed"):
                arm.simulate(drive)

    def test_rejected_inputs_and_original_graph_preserved(self):
        for bad in ("endpoint", "nan", "delay", "budget", "parameters", "substeps"):
            cfg, _, _ = fixture()
            if bad == "endpoint":
                cfg.connectivity.post_indices.data[0] = cfg.connectivity.n_post
            elif bad == "nan":
                cfg.connectivity.weights_nS.data[0] = float("nan")
            elif bad == "delay":
                object.__setattr__(cfg, "delay_steps", (True,) + cfg.delay_steps[1:])
            elif bad == "budget":
                object.__setattr__(cfg, "excitatory_budget_nS", 0.)
            elif bad == "parameters":
                object.__setattr__(cfg, "plasticity_parameters", object())
            else:
                object.__setattr__(cfg, "substeps", 0)
            snap = tuple(t.detach().clone() for t in params(cfg))
            for cls in CACHE_ARMS:
                with self.subTest(bad=bad, arm=cls.__name__), self.assertRaises((TypeError, ValueError, RuntimeError)):
                    create(cls, cfg)
                original._compare(params(cfg), snap, exact=True)
        cfg, _, _ = fixture("pair")
        g = cfg.connectivity
        wide = replace(cfg, connectivity=replace(g, weights_nS=g.weights_nS.to(torch.float64)))
        for cls in CACHE_ARMS:
            with self.subTest(arm=cls.__name__), self.assertRaises(ValueError):
                create(cls, wide)
            with self.assertRaises(ValueError):
                cls(cfg, projection_mode="dense")

    def test_disposable_constructor_call_counts(self):
        # No timing, and no patch remains on the production numerical path.
        cfg, _, _ = fixture()
        base = HeterogeneousCircuitConfiguration
        post_init, learner = base.__post_init__, base.learner
        for cls, expected in zip(ARMS, ((1, 3), (2, 4), (1, 3)), strict=True):
            counts = [0, 0]
            def track_post(obj):
                counts[0] += 1
                return post_init(obj)
            def track_learner(obj):
                counts[1] += 1
                return learner(obj)
            with patch.object(base, "__post_init__", track_post), patch.object(base, "learner", track_learner):
                c = create(cls, cfg)
            self.assertIs(base.__post_init__, post_init)
            self.assertIs(base.learner, learner)
            self.assertEqual(tuple(counts), expected)
            c._check_static_graph()
            del c


if __name__ == "__main__":
    unittest.main()
