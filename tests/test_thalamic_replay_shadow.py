import unittest
from dataclasses import replace

import torch
from evaluation.stochastic_thalamic_witness import _fixture, _new_gate, _SOURCE, _WINDOW_STEPS, _OFFSET_PA, _GAIN_PA
from evaluation.thalamic_replay_shadow import FixedReplaySpec, Observation, ReplaySnapshot, compare_thalamic_shadow


class ReplayShadowTests(unittest.TestCase):
    def setUp(self):
        config, self.ann, inputs, mask = _fixture()
        self.spec = FixedReplaySpec(config, _SOURCE, _WINDOW_STEPS, _OFFSET_PA, _GAIN_PA)
        self.inputs = (inputs[0], inputs[1], None)
        self.meta = (Observation("screen", 1, 100, "enc-screen", "1"), Observation("camera", 1, 100, "enc-camera", "1"), None)
        self.snap = ReplaySnapshot(self.inputs, self.meta, "a" * 64)

    def replay(self, s=None, prior=None, sid="shadow:test"):
        return compare_thalamic_shadow(s or self.snap, self.ann, self.spec, shadow_session_id=sid, prior_shadow=prior)

    def test_exact_deployed_ann_and_isolated_state(self):
        before_rng = torch.random.get_rng_state().clone()
        before_params = {k: v.clone() for k,v in self.ann.state_dict().items()}
        baseline, weights, _ = self.ann(*self.inputs[:2], torch.zeros_like(self.inputs[0]), modality_mask=torch.tensor([[True, True, False]]))
        r, c = self.replay()
        self.assertEqual(r.ann_weights, tuple(weights.reshape(-1).tolist()))
        self.assertEqual(r.start_steps, (0,0,0))
        self.assertEqual(r.end_steps, (16,16,0))
        self.assertEqual(r.dt_ms * r.window_steps, 16.0)
        self.assertEqual(r.rates_hz[2], 0.0)
        self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
        for k,v in self.ann.state_dict().items():
            self.assertTrue(torch.equal(before_params[k], v))
        r2, c2 = self.replay()
        self.assertEqual(r, r2)
        self.assertEqual(c.native_sha256, c2.native_sha256)
        self.assertIsNot(c.native, c2.native)

    def test_pause_and_continue(self):
        _, first = self.replay()
        empty = ReplaySnapshot((None,None,None), (None,None,None), self.snap.contract_sha256)
        r, paused = self.replay(empty, first)
        self.assertEqual(r.status, "NO_VALID_MODALITY")
        self.assertIsNone(r.ann_weights)
        self.assertEqual(r.start_steps, r.end_steps)
        self.assertEqual(first.native_sha256, paused.native_sha256)
        self.assertIsNot(first.latest[0], self.meta[0])
        self.assertIsNot(paused.latest[0], first.latest[0])
        self.assertEqual(paused.latest, first.latest)
        from dataclasses import fields, is_dataclass
        def storage_ptrs(value):
            if isinstance(value, torch.Tensor):
                return {value.untyped_storage().data_ptr()} if value.numel() else set()
            if is_dataclass(value):
                return set().union(*(storage_ptrs(getattr(value, f.name)) for f in fields(value)))
            if isinstance(value, (tuple, list)):
                return set().union(*(storage_ptrs(x) for x in value))
            if isinstance(value, dict):
                return set().union(*(storage_ptrs(x) for x in value.values()))
            return set()
        first_ptrs = storage_ptrs(first.native)
        self.assertTrue(first_ptrs)
        self.assertFalse(first_ptrs & storage_ptrs(paused.native))
        newer = replace(self.snap, observations=(replace(self.meta[0], sequence=2, timestamp_ns=200), replace(self.meta[1], sequence=2, timestamp_ns=200), None))
        r, _ = self.replay(newer, paused)
        self.assertEqual(r.start_steps, (16,16,0))
        self.assertEqual(r.end_steps, (32,32,0))

    def test_reject_stale_cross_session_and_missing_fake(self):
        _, first = self.replay()
        for snap, sid in ((self.snap,"shadow:test"), (self.snap,"shadow:other"), (replace(self.snap, contract_sha256="b"*64),"shadow:test")):
            with self.assertRaises(ValueError):
                self.replay(snap, first, sid)
        with self.assertRaises(ValueError):
            self.replay(replace(self.snap, embeddings=(self.inputs[0], self.inputs[1], self.inputs[0])))
        with self.assertRaises(ValueError):
            self.replay(replace(self.snap, embeddings=(torch.full_like(self.inputs[0], float("nan")), self.inputs[1], None)))
        self.assertEqual(first.native.logical_steps, (16,16,0))

    def test_no_authority_surface(self):
        r, _ = self.replay()
        for name in ("action", "prediction", "executor", "session", "publish", "checkpoint", "fused"):
            self.assertFalse(hasattr(r, name))

    def test_lineage_tamper_and_autocast_rejected(self):
        _, first = self.replay()
        altered = replace(first, latest=(replace(self.meta[0], sequence=0), self.meta[1], None))
        with self.assertRaises(ValueError):
            self.replay(prior=altered)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            with self.assertRaises(ValueError):
                self.replay()

    def test_finite_min_ann_and_infinite_mask_fixed_differ(self):
        with torch.no_grad():
            self.ann.spotlight_gate.weight.zero_()
            self.ann.spotlight_gate.bias.fill_(torch.finfo(self.ann.spotlight_gate.bias.dtype).min)
        r, _ = self.replay()
        self.assertAlmostEqual(r.ann_weights[2], 1.0 / 3.0)
        self.assertEqual(r.fixed_internal_ann_weights, (0.5, 0.5, 0.0))

    def test_no_spikes_is_explicit_abstention(self):
        config, _, _, _ = _fixture()
        self.spec = FixedReplaySpec(config, _SOURCE, _WINDOW_STEPS, 0.0, 0.0)
        r, _ = self.replay()
        self.assertEqual(r.status, "NO_SPIKE_RATE")
        self.assertEqual(r.rates_hz, (0.0, 0.0, 0.0))
        self.assertIsNone(r.snn_weights)
        self.assertIsNone(r.fused_l2)

    def test_decorated_gate_cannot_enter_fixed_replay(self):
        from evaluation.stochastic_thalamic_witness import _CurrentTape
        config, _, _, _ = _fixture()
        gate = _new_gate(config)
        lane = gate._prepared[0]
        tape = torch.zeros((_WINDOW_STEPS, 1, config.connectivity.n_pre), dtype=config.connectivity.dtype)
        # Test-only attempt to pass a #675 decorator; not used by adapter.
        gate._prepared = (_CurrentTape(lane, tape), *gate._prepared[1:])
        with self.assertRaisesRegex(ValueError, "pristine fixed specification"):
            compare_thalamic_shadow(self.snap, self.ann, gate, shadow_session_id="shadow:test")

    def test_ann_forward_hook_and_override_rejected(self):
        from unittest.mock import patch
        handle = self.ann.screen_proj.register_forward_hook(lambda *_: None)
        try:
            with self.assertRaisesRegex(ValueError, "forward hooks"):
                self.replay()
        finally:
            handle.remove()
        with patch.object(self.ann.screen_proj, "forward", wraps=self.ann.screen_proj.forward) as forward:
            with self.assertRaisesRegex(ValueError, "modified forward"):
                self.replay()
            forward.assert_not_called()

    def test_reduced_precision_rejected(self):
        if hasattr(torch.backends, "fp32_precision"):
            old = torch.backends.fp32_precision
            try:
                torch.backends.fp32_precision = "tf32"
                with self.assertRaisesRegex(ValueError, "reduced FP32"):
                    self.replay()
            finally:
                torch.backends.fp32_precision = old
        else:
            old = torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision("medium")
                with self.assertRaisesRegex(ValueError, "reduced FP32"):
                    self.replay()
            finally:
                torch.set_float32_matmul_precision(old)
