"""Manufactured small actual components; no full constructor, live sensors or training."""
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Torch not installed")
class FixedSpikingCortexBridgeTests(unittest.TestCase):
    def setUp(self):
        from main_agent import FullConnectomeAGIAgent
        from core.cognition.brain_model import HemisphericDualCortex, NeuromodulatorAndMetabolism
        from core.cognition.oscillatory_ssm import MultiTimescaleOscillatorySSM
        from core.cognition.volume_transmission import VolumeTransmissionField
        from core.connectivity.sparse_connectivity import SparseConnectivity
        from core.dynamics.adaptive_dynamics import AdExParameters
        from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from perception.contracts import SensorModality
        from perception.sensory_agent import SensoryAgentCoordinator
        from perception.sensory_cortex import EncoderDescriptor, EncodedSensorySignal, SensoryCortex
        from perception.spiking_thalamic_gate import FixedSpikingThalamicGate
        from perception.thalamus_gate import ThalamusAttentionGate

        # Use the exact agent class and entrypoint with deliberately small
        # actual components. Do not call its full data-loading constructor.
        self.agent = FullConnectomeAGIAgent.__new__(FullConnectomeAGIAgent)
        torch.nn.Module.__init__(self.agent)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20270101)
            self.agent.thalamus = ThalamusAttentionGate(4)
            self.agent.oscillatory_ssm = MultiTimescaleOscillatorySSM(4)
            self.agent.modulator = NeuromodulatorAndMetabolism(4)
            self.agent.cortex = HemisphericDualCortex(
                4, 4, torch.ones(4, 4), torch.eye(4), top_k=1)
            self.agent.volume_field = VolumeTransmissionField(4)
            self.agent.eval()
            self.screen = SensorModality.SCREEN
            self.cortex = SensoryCortex()
            descriptor = EncoderDescriptor(self.screen, "fabricated", "1", 4)
            def refused(*args, **kwargs):
                raise AssertionError("no live capture or encoding")
            self.cortex.register_encoder(SimpleNamespace(descriptor=descriptor, encode=refused))
            self.coordinator = SensoryAgentCoordinator(
                self.agent, SimpleNamespace(cortex=self.cortex, step=refused)).eval()
        with torch.no_grad():
            for layer in (self.agent.thalamus.screen_proj, self.agent.thalamus.camera_proj,
                          self.agent.thalamus.audio_proj, self.coordinator.projections[self.screen.value]):
                layer.weight.copy_(torch.eye(4))
                layer.bias.zero_()
            self.agent.thalamus.spotlight_gate.weight.zero_()
            self.agent.thalamus.spotlight_gate.bias.zero_()
        self.signal = EncodedSensorySignal(
            self.screen, "manufactured", 0, 100, "fabricated", "1",
            torch.tensor([1., -1., 2., -2.]),
        )
        self.source = hashlib.sha256(b"manufactured two-neuron cortical bridge fixture").hexdigest()
        p = AdExParameters(capacitance_pF=20., leak_conductance_nS=1.,
                           spike_cutoff_mV=-40., adaptation_coupling_nS=0., spike_adaptation_pA=0.)
        neurons = HeterogeneousAdExConfiguration(("e", "i"), (p, p))
        graph = SparseConnectivity(torch.tensor([0, 1]), torch.tensor([1, 0]),
                                   torch.tensor([.2, .1], dtype=torch.float32),
                                   torch.tensor([False, True]), 2, 2)
        self.config = HeterogeneousCircuitConfiguration(
            neurons, graph, (1, 2), 1.0, substeps=1, provenance_fingerprint=self.source)
        self.Gate = FixedSpikingThalamicGate
        self.gate = self.new_gate()

    def new_gate(self, gain=1000.):
        return self.Gate(self.config, synthetic_source_sha256=self.source,
                         window_steps=4, current_offset_pA=0., current_gain_pA=gain)

    def call(self, signals=None, gate=None, session="fixture", **kwargs):
        return self.agent.step_encoded_spiking(
            self.coordinator, (self.signal,) if signals is None else signals,
            circuit_gate=self.gate if gate is None else gate, session_id=session, **kwargs)

    def assert_tree_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(a.dtype, b.dtype)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_tree_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_actual_entrypoint_matches_direct_fixed_fusion_and_real_components(self):
        before = {k: v.detach().clone() for k, v in self.agent.state_dict().items()}
        projections = {k: v.detach().clone() for k,v in self.coordinator.state_dict().items()}
        rng = torch.random.get_rng_state().clone()
        reference = self.coordinator.project_signals_through_spiking_gate(
            (self.signal,), circuit_gate=self.gate, session_id="fixture")
        with torch.no_grad():
            x, ssm = self.agent.oscillatory_ssm(reference.fused)
            eg, fg, _ = self.agent.modulator(x)
            h, cs = self.agent.cortex(x, surprise=1., focus_gain=fg, explore_gain=eg,
                                      update_state=True, return_state=True)
            field = self.agent.volume_field(h)
        result = self.call()
        self.assertEqual(result.gate.status, "READY")
        self.assertTrue(torch.equal(reference.fused, result.gate.fused))
        self.assertTrue(torch.equal(h, result.cortical_output))
        self.assertTrue(torch.equal(field, result.field_output))
        self.assert_tree_equal(ssm, result.continuation.ssm_state)
        self.assertTrue(torch.equal(cs.hippocampus.fast_weights,
                                    result.continuation.cortex_state.hippocampus.fast_weights))
        self.assert_tree_equal(before, self.agent.state_dict())
        self.assert_tree_equal(projections, self.coordinator.state_dict())
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_abstention_never_calls_ann_and_only_observed_gate_clocks_advance(self):
        with patch.object(self.agent.oscillatory_ssm, "forward",
                          side_effect=AssertionError("ANN must not run")):
            absent = self.call(signals=())
            quiet = self.call(gate=self.new_gate(0.))
        self.assertEqual(absent.gate.status, "NO_VALID_MODALITY")
        self.assertEqual(absent.continuation.gate_state.logical_steps, (0, 0, 0))
        self.assertEqual(quiet.gate.status, "NO_SPIKE_RATE")
        self.assertEqual(quiet.continuation.gate_state.logical_steps, (4, 0, 0))
        for result in (absent, quiet):
            self.assertIsNone(result.cortical_output)
            self.assertIsNone(result.continuation.ssm_state)
            self.assertIsNone(result.continuation.cortex_state)

    def test_retention_and_snn_only_restore_reset_ann(self):
        first = self.call()
        prior = first.continuation
        saved = self.gate.to_sections(prior.gate_state)
        old_memory = prior.cortex_state.hippocampus.fast_weights.clone()
        second = self.call(continuation=prior)
        repeat = self.call(continuation=prior)
        self.assertEqual(second.continuation.ssm_state[2], 2)
        self.assertTrue(torch.equal(second.field_output, repeat.field_output))
        self.assert_tree_equal(self.gate.to_sections(second.continuation.gate_state),
                               self.gate.to_sections(repeat.continuation.gate_state))
        self.assert_tree_equal(saved, self.gate.to_sections(prior.gate_state))
        self.assertTrue(torch.equal(old_memory, prior.cortex_state.hippocampus.fast_weights))
        with self.assertRaises(ValueError):
            self.call(continuation=prior, session="other")
        fresh = self.new_gate()
        native = fresh.from_sections(saved, session_id="fixture")
        restored = self.call(gate=fresh, initial_gate_state=native)
        self.assert_tree_equal(fresh.to_sections(restored.continuation.gate_state),
                               self.gate.to_sections(second.continuation.gate_state))
        self.assertTrue(torch.equal(restored.gate.fused, second.gate.fused))
        self.assertEqual(restored.continuation.ssm_state[2], 1)  # explicit ANN reset

    def test_pause_and_later_ready_keep_ann_and_gate_prior_unmodified(self):
        first = self.call()
        paused = self.call(signals=(), continuation=first.continuation)
        self.assertIsNone(paused.field_output)
        self.assert_tree_equal(paused.continuation.ssm_state, first.continuation.ssm_state)
        self.assertNotEqual(paused.continuation.ssm_state[0].data_ptr(),
                            first.continuation.ssm_state[0].data_ptr())
        continued = self.call(continuation=paused.continuation)
        direct = self.call(continuation=first.continuation)
        self.assertTrue(torch.equal(continued.field_output, direct.field_output))

    def test_wrong_binding_metadata_and_training_refused(self):
        prior = self.call().continuation
        with self.assertRaises(ValueError):
            self.call(signals=(self.signal, self.signal))
        self.coordinator.train()
        with self.assertRaises(ValueError):
            self.call()
        self.coordinator.eval()
        with torch.no_grad():
            self.coordinator.projections[self.screen.value].weight.add_(1.)
        with self.assertRaises(ValueError):
            self.call(continuation=prior)

    def test_failed_ann_stage_does_not_publish_or_mutate_previous_state(self):
        prior = self.call().continuation
        saved = self.gate.to_sections(prior.gate_state)
        previous_ssm = tuple(x.clone() if torch.is_tensor(x) else x for x in prior.ssm_state)
        before = {k:v.detach().clone() for k,v in self.agent.state_dict().items()}
        with patch.object(self.agent.volume_field, "forward", side_effect=ValueError("fixture fail")):
            with self.assertRaisesRegex(ValueError, "fixture fail"):
                self.call(continuation=prior)
        self.assert_tree_equal(saved, self.gate.to_sections(prior.gate_state))
        self.assert_tree_equal(previous_ssm, prior.ssm_state)
        self.assert_tree_equal(before, self.agent.state_dict())

    def test_cpu_autocast_and_defaults_refused_before_native_gate(self):
        prior = self.call().continuation
        saved = self.gate.to_sections(prior.gate_state)
        # A no-grad decorator and FP32 input do NOT disable CPU autocast.
        with patch.object(self.coordinator, "project_signals_through_spiking_gate",
                          side_effect=AssertionError("gate must not run")):
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                with self.assertRaisesRegex(ValueError, "CPU FP32 defaults"):
                    self.call(continuation=prior)
                self.assertTrue(torch.is_autocast_enabled("cpu"))
            original_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                with self.assertRaisesRegex(ValueError, "CPU FP32 defaults"):
                    self.call(continuation=prior)
                self.assertEqual(torch.get_default_dtype(), torch.float64)
            finally:
                torch.set_default_dtype(original_dtype)
            original_device = torch.get_default_device()
            # A scoped context restores even the absence of a global
            # DeviceContext; setting the resolved CPU device would not.
            with torch.device("meta"):
                with self.assertRaisesRegex(ValueError, "CPU FP32 defaults"):
                    self.call(continuation=prior)
                self.assertEqual(torch.get_default_device().type, "meta")
            self.assertEqual(torch.get_default_device(), original_device)
        self.assert_tree_equal(saved, self.gate.to_sections(prior.gate_state))
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")

    def test_cpu_reduced_execution_precision_refused_without_setting_changes(self):
        from perception.spiking_cortex_bridge import _execution_precision
        before = _execution_precision()
        # PyTorch's public precision getters resolve inherited settings.
        # Restoring the observed effective string would pin an inherited
        # setting. Run actual mutations in a fresh, owned process instead.
        # One child, bounded wall time, no shell and no provider or device allocation.
        test_file = Path(__file__).resolve()
        child = subprocess.run(
            [sys.executable, "-B", "-c",
             "import runpy; runpy.run_path('tests/test_spiking_cortex_bridge.py', run_name='__main__')",
             "--isolated-precision-test"],
            cwd=test_file.parents[1], stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(child.returncode, 0, child.stdout[-4096:].decode("utf-8", errors="replace"))
        self.assertEqual(before, _execution_precision())

    def _check_reduced_execution_precision_in_owned_child(self):
        # All settings below belong to the disposable child interpreter.
        # Establish a known raw configuration before taking a continuation.
        backends = torch.backends
        modern = hasattr(backends, "fp32_precision")
        mkldnn = modern and backends.mkldnn.is_available()
        if modern:
            backends.fp32_precision = "ieee"
            if mkldnn:
                backends.mkldnn.fp32_precision = "none"
                for operator in ("matmul", "conv", "rnn"):
                    getattr(backends.mkldnn, operator).fp32_precision = "none"
        else:
            torch.set_float32_matmul_precision("highest")
        prior = self.call().continuation
        with patch.object(self.coordinator, "project_signals_through_spiking_gate",
                          side_effect=AssertionError("gate must not run")):
            if modern:
                backends.fp32_precision = "tf32"
                with self.assertRaisesRegex(ValueError, "reduced FP32 execution precision"):
                    self.call(continuation=prior)
                self.assertEqual(backends.fp32_precision, "tf32")
                backends.fp32_precision = "ieee"
                if mkldnn:
                    for operator in ("matmul", "conv", "rnn"):
                        with self.subTest(operator=operator):
                            setting = getattr(backends.mkldnn, operator)
                            setting.fp32_precision = "bf16"
                            with self.assertRaisesRegex(ValueError, "reduced FP32 execution precision"):
                                self.call(continuation=prior)
                            self.assertEqual(setting.fp32_precision, "bf16")
                            # Restore the *known raw* inherited setting, not
                            # its resolved getter value (which was IEEE).
                            setting.fp32_precision = "none"
                            backends.mkldnn.fp32_precision = "bf16"
                            self.assertEqual(setting.fp32_precision, "bf16")
                            backends.mkldnn.fp32_precision = "none"
            else:
                torch.set_float32_matmul_precision("medium")
                with self.assertRaisesRegex(ValueError, "reduced FP32 execution precision"):
                    self.call(continuation=prior)
                self.assertEqual(torch.get_float32_matmul_precision(), "medium")
                torch.set_float32_matmul_precision("highest")
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")

    def test_same_descriptor_encoder_replacement_refused_even_on_absence(self):
        original = self.cortex._encoders[self.screen]
        prior = self.call().continuation
        replacement = SimpleNamespace(descriptor=original.descriptor, encode=original.encode)
        self.cortex.register_encoder(replacement, replace=True)
        try:
            with patch.object(self.coordinator, "project_signals_through_spiking_gate",
                              side_effect=AssertionError("gate must not run")):
                for signals in ((), (self.signal,)):
                    with self.subTest(signals=len(signals)):
                        with self.assertRaisesRegex(ValueError, "another session or binding"):
                            self.call(signals=signals, continuation=prior)
        finally:
            self.cortex.register_encoder(original, replace=True)
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")

    def test_all_declared_encoder_fields_bound_and_nested_frame_copied(self):
        from perception.sensory_cortex import SpatialReference
        encoder = self.cortex._encoders[self.screen]
        frame = SpatialReference("origin", ("x", "y"), "px")
        original = replace(encoder.descriptor, coordinate_frame=frame)
        encoder.descriptor = original
        prior = self.call().continuation
        with patch.object(self.coordinator, "project_signals_through_spiking_gate",
                          side_effect=AssertionError("gate must not run")):
            # No signal on these calls: even idle continuation must be bound.
            for update in ({"version": "2"}, {"encoder_id": "alternate"},
                           {"normalized": True}, {"temporal_stride_ns": 100},
                           {"unit": "m"}, {"coordinate_frame": None}):
                with self.subTest(update=update):
                    encoder.descriptor = replace(original, **update)
                    with self.assertRaisesRegex(ValueError, "another session or binding"):
                        self.call(signals=(), continuation=prior)
            encoder.descriptor = original
            # Frozen dataclasses are not deep immutability guarantees in Python.
            # Verify the saved digest uses copied primitive values, not a live alias.
            object.__setattr__(frame, "unit", "mm")
            try:
                with self.assertRaisesRegex(ValueError, "another session or binding"):
                    self.call(signals=(), continuation=prior)
            finally:
                object.__setattr__(frame, "unit", "px")
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")

    def test_registry_projection_mismatch_refused_even_on_fresh_absent_call(self):
        from perception.contracts import SensorModality
        from perception.sensory_cortex import EncoderDescriptor
        original = self.cortex._encoders[self.screen]
        new = SimpleNamespace(descriptor=EncoderDescriptor(SensorModality.CAMERA, "new", "1", 4),
                              encode=original.encode)
        self.cortex.register_encoder(new)
        try:
            with self.assertRaisesRegex(ValueError, "registration differs"):
                self.call(signals=())
        finally:
            self.cortex.unregister_encoder(SensorModality.CAMERA)
        self.cortex.unregister_encoder(self.screen)
        try:
            with self.assertRaisesRegex(ValueError, "registration differs"):
                self.call(signals=())
        finally:
            self.cortex.register_encoder(original)
        self.assertEqual(self.call().gate.status, "READY")

    def test_midpass_encoder_identity_change_refuses_publication(self):
        original = self.cortex._encoders[self.screen]
        prior = self.call().continuation
        saved = self.gate.to_sections(prior.gate_state)
        previous_ssm = tuple(x.clone() if torch.is_tensor(x) else x for x in prior.ssm_state)
        forward = self.agent.volume_field.forward
        replacement = SimpleNamespace(descriptor=original.descriptor, encode=original.encode)

        def replace_after_forward(*args, **kwargs):
            result = forward(*args, **kwargs)
            self.cortex.register_encoder(replacement, replace=True)
            return result

        try:
            with patch.object(self.agent.volume_field, "forward", side_effect=replace_after_forward):
                with self.assertRaisesRegex(RuntimeError, "encoder binding changed"):
                    self.call(continuation=prior)
        finally:
            self.cortex.register_encoder(original, replace=True)
        self.assert_tree_equal(saved, self.gate.to_sections(prior.gate_state))
        self.assert_tree_equal(previous_ssm, prior.ssm_state)
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")

    def test_midpass_precision_change_refuses_publication_without_rollback(self):
        prior = self.call().continuation
        saved = self.gate.to_sections(prior.gate_state)
        original_dtype = torch.get_default_dtype()
        forward = self.agent.volume_field.forward

        def change_after_forward(*args, **kwargs):
            result = forward(*args, **kwargs)
            torch.set_default_dtype(torch.float64)
            return result

        try:
            with patch.object(self.agent.volume_field, "forward", side_effect=change_after_forward):
                with self.assertRaisesRegex(ValueError, "CPU FP32 defaults"):
                    self.call(continuation=prior)
                self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(original_dtype)
        self.assert_tree_equal(saved, self.gate.to_sections(prior.gate_state))
        self.assertEqual(self.call(continuation=prior).gate.status, "READY")


if __name__ == "__main__":
    if sys.argv[1:] == ["--isolated-precision-test"]:
        suite = unittest.TestSuite([FixedSpikingCortexBridgeTests(
            "_check_reduced_execution_precision_in_owned_child")])
        result = unittest.TextTestRunner().run(suite)
        raise SystemExit(0 if result.wasSuccessful() and result.testsRun == 1
                         and not result.skipped else 1)
    unittest.main()
