"""Tiny manufactured fixtures; no data acquisition, training or live actions."""
import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Torch not installed")
class FixedSpikingGateTests(unittest.TestCase):
    def setUp(self):
        from core.connectivity.sparse_connectivity import SparseConnectivity
        from core.dynamics.adaptive_dynamics import AdExParameters
        from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
        from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
        from perception.spiking_thalamic_gate import FixedSpikingThalamicGate
        from perception.thalamus_gate import ThalamusAttentionGate

        self.Gate = FixedSpikingThalamicGate
        self.source = hashlib.sha256(b"manufactured two-neuron gate fixture v1").hexdigest()
        p = AdExParameters(capacitance_pF=20.0, leak_conductance_nS=1.0,
                           spike_cutoff_mV=-40.0, adaptation_coupling_nS=0.,
                           spike_adaptation_pA=0.)
        neurons = HeterogeneousAdExConfiguration(("fixture-e", "fixture-i"), (p, p))
        graph = SparseConnectivity(torch.tensor([0, 1]), torch.tensor([1, 0]),
                                   torch.tensor([.2, .1], dtype=torch.float64),
                                   torch.tensor([False, True]), 2, 2)
        self.config = HeterogeneousCircuitConfiguration(
            neurons, graph, (1, 2), 1.0, substeps=1, provenance_fingerprint=self.source)
        self.thalamus = ThalamusAttentionGate(2).double().eval()
        with torch.no_grad():
            for layer in (self.thalamus.screen_proj, self.thalamus.camera_proj, self.thalamus.audio_proj):
                layer.weight.copy_(torch.eye(2, dtype=torch.float64))
                layer.bias.zero_()
            self.thalamus.spotlight_gate.weight.zero_()
            self.thalamus.spotlight_gate.bias.copy_(torch.tensor([4., -4., 0.], dtype=torch.float64))
        self.adapter = self.make_adapter()
        self.inputs = (torch.tensor([[1., -1.]], dtype=torch.float64),
                       torch.tensor([[5., 2.]], dtype=torch.float64), None)
        self.mask = torch.tensor([[True, True, False]])
        self.section = "fixed_spiking_thalamic_gate"
        self.native_section = "heterogeneous_adex_runtime"

    def make_adapter(self, *, gain=1000., config=None):
        return self.Gate(self.config if config is None else config,
                         synthetic_source_sha256=self.source, window_steps=4,
                         current_offset_pA=0., current_gain_pA=gain)

    def advance(self, adapter=None, *, inputs=None, mask=None, state=None, session="A"):
        return self.thalamus.forward_spiking(
            *(self.inputs if inputs is None else inputs),
            modality_mask=self.mask if mask is None else mask,
            circuit_gate=self.adapter if adapter is None else adapter,
            session_id=session, initial_state=state)

    def assert_tree_equal(self, a, b):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(a.dtype, b.dtype)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_tree_equal(a[k], b[k])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_tree_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_actual_adex_reference_and_legacy_forward(self):
        from core.dynamics.heterogeneous_adex_circuit import simulate_heterogeneous_circuit

        old_inputs = (*self.inputs[:2], torch.zeros_like(self.inputs[0]))
        original = self.thalamus(*old_inputs, modality_mask=self.mask)
        weights_before = {k: v.detach().clone() for k, v in self.thalamus.state_dict().items()}
        result = self.advance()
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.final_state.logical_steps, (4, 4, 0))
        self.assertTrue(torch.equal(result.baseline_weights, original[1]))
        self.assertGreater(float(result.rates_hz[0, 0]), 0.)
        self.assertEqual(float(result.rates_hz[0, 1]), 0.)
        self.assertIsNone(result.final_state.channels[2])
        # Direct unprepared reference on independently derived channel configs.
        expected_rates = torch.zeros((1, 3), dtype=torch.float64)
        for i, name in enumerate(("screen", "camera")):
            canonical = json.dumps([self.section, self.source, name],
                                   sort_keys=True, separators=(",", ":"), allow_nan=False)
            derived = hashlib.sha256(canonical.encode()).hexdigest()
            config = replace(self.config, provenance_fingerprint=derived)
            current = torch.full((4, 1, 2), 1000.*float(original[1][0, i]), dtype=torch.float64)
            reference = simulate_heterogeneous_circuit(config, current)
            # Boolean spike-to-rate conversion uses FP32 bins regardless
            # of the circuit state dtype. Independent count arithmetic
            # in the same declared numerical precision.
            per_neuron = reference.spikes.to(torch.float32).sum(dim=0) / .004
            expected_rates[0, i] = per_neuron[0].to(torch.float64).mean()
            self.assert_tree_equal(reference.final_state.to_sections(config),
                                   result.final_state.channels[i].to_sections(config))
        self.assertTrue(torch.equal(result.rates_hz, expected_rates))
        self.assertTrue(torch.equal(result.weights, expected_rates / expected_rates.sum()))
        expected_fusion = self.inputs[0] * result.weights[0, 0] + self.inputs[1] * result.weights[0, 1]
        self.assertTrue(torch.equal(result.fused, expected_fusion))
        self.assertFalse(torch.equal(result.fused, original[0]))
        self.assert_tree_equal(original, self.thalamus(*old_inputs, modality_mask=self.mask))
        self.assert_tree_equal(weights_before, self.thalamus.state_dict())

    def test_extreme_finite_valid_logit_never_allocates_absent_mass(self):
        from core.dynamics.heterogeneous_adex_circuit import simulate_heterogeneous_circuit

        minimum = torch.finfo(torch.float64).min
        with torch.no_grad():
            self.thalamus.spotlight_gate.bias.copy_(
                torch.tensor([minimum, 0., 0.], dtype=torch.float64))
        mask = torch.tensor([[True, False, False]])
        result = self.advance(inputs=(self.inputs[0], None, None), mask=mask)
        self.assertEqual(result.baseline_weights.tolist(), [[1., 0., 0.]])
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.final_state.logical_steps, (4, 0, 0))
        self.assertEqual(result.weights.tolist(), [[1., 0., 0.]])
        canonical = json.dumps([self.section, self.source, "screen"],
                               sort_keys=True, separators=(",", ":"), allow_nan=False)
        config = replace(self.config, provenance_fingerprint=hashlib.sha256(canonical.encode()).hexdigest())
        reference = simulate_heterogeneous_circuit(
            config, torch.full((4, 1, 2), 1000., dtype=torch.float64))
        self.assert_tree_equal(reference.final_state.to_sections(config),
                               result.final_state.channels[0].to_sections(config))
        expected_rate = (reference.spikes.to(torch.float32).sum(dim=0) / .004)[0].double().mean()
        self.assertEqual(result.rates_hz[0, 0].item(), expected_rate.item())
        # Two equally extreme valid logits divide mass only between them.
        with torch.no_grad():
            self.thalamus.spotlight_gate.bias.copy_(
                torch.tensor([minimum, minimum, 0.], dtype=torch.float64))
        both = self.advance()
        self.assertEqual(both.baseline_weights.tolist(), [[.5, .5, 0.]])
        self.assertEqual(both.final_state.logical_steps, (4, 4, 0))
        self.assertIsNone(both.final_state.channels[2])

    def test_distinct_pointer_overlapping_storage_rejected_and_adjacent_allowed(self):
        from perception.spiking_thalamic_gate import _digest

        state = self.advance().final_state
        initial = self.adapter.to_sections(state)
        # Two tensor storage objects, each dense and at offset zero within
        # its own storage, but backed by overlapping physical byte intervals.
        backing = bytearray(24)
        left = torch.frombuffer(backing, dtype=torch.float64, count=2, offset=0).reshape(1, 2)
        right = torch.frombuffer(backing, dtype=torch.float64, count=2, offset=8).reshape(1, 2)
        a, b = left.untyped_storage(), right.untyped_storage()
        self.assertTrue(left.is_contiguous() and right.is_contiguous())
        self.assertEqual((left.storage_offset(), right.storage_offset()), (0, 0))
        self.assertNotEqual(a.data_ptr(), b.data_ptr())
        self.assertLess(b.data_ptr(), a.data_ptr() + a.nbytes())
        saved = deepcopy(initial)
        envelope = saved[self.section]
        payload = envelope["payload"]
        native = payload["channels"][0]["native"][self.native_section]
        native["voltage_mV"], native["adaptation_pA"] = left, right
        envelope["sha256"] = _digest(payload)
        with self.assertRaisesRegex(ValueError, "aliased tensor storage"):
            self.adapter.from_sections(saved, session_id="A")
        # The same invalid native storage is refused in the direct state API.
        channel = state.channels[0]
        invalid_neuron = replace(channel.neuron, neuron=replace(
            channel.neuron.neuron, voltage_mV=left, adaptation_pA=right))
        invalid_state = replace(state, channels=(
            replace(channel, neuron=invalid_neuron), *state.channels[1:]))
        with self.assertRaisesRegex(ValueError, "aliased tensor storage"):
            self.advance(state=invalid_state)

        # Adjacent half-open intervals must not be mistaken for overlap.
        distinct = bytearray(32)
        v = torch.frombuffer(distinct, dtype=torch.float64, count=2, offset=0).reshape(1, 2)
        w = torch.frombuffer(distinct, dtype=torch.float64, count=2, offset=16).reshape(1, 2)
        self.assertEqual(v.untyped_storage().data_ptr() + v.untyped_storage().nbytes(),
                         w.untyped_storage().data_ptr())
        clean = deepcopy(initial)
        clean_envelope = clean[self.section]
        clean_payload = clean_envelope["payload"]
        clean_native = clean_payload["channels"][0]["native"][self.native_section]
        v.copy_(clean_native["voltage_mV"])
        w.copy_(clean_native["adaptation_pA"])
        clean_native["voltage_mV"], clean_native["adaptation_pA"] = v, w
        clean_envelope["sha256"] = _digest(clean_payload)
        restored = self.adapter.from_sections(clean, session_id="A")
        self.assert_tree_equal(initial, self.adapter.to_sections(restored))
        self.assertNotEqual(v.untyped_storage().data_ptr(),
                            restored.channels[0].neuron.neuron.voltage_mV.untyped_storage().data_ptr())

    def test_paused_missing_and_no_alias(self):
        first = self.advance()
        before = self.adapter.to_sections(first.final_state)
        screen_only = torch.tensor([[True, False, False]])
        # An invalid channel need not even be a tensor: it is never inspected.
        result = self.advance(inputs=(self.inputs[0], object(), float("nan")),
                              mask=screen_only, state=first.final_state)
        self.assertEqual(result.final_state.logical_steps, (8, 4, 0))
        after = self.adapter.to_sections(result.final_state)
        self.assert_tree_equal(before[self.section]["payload"]["channels"][1],
                               after[self.section]["payload"]["channels"][1])
        self.assert_tree_equal(before, self.adapter.to_sections(first.final_state))
        self.assertEqual(float(result.weights[0, 1]), 0.)
        self.assertNotEqual(first.final_state.channels[1].neuron.neuron.voltage_mV.data_ptr(),
                            result.final_state.channels[1].neuron.neuron.voltage_mV.data_ptr())

    def test_abstention_is_not_fabricated_fusion(self):
        quiet = self.advance(adapter=self.make_adapter(gain=0.))
        self.assertEqual(quiet.status, "NO_SPIKE_RATE")
        self.assertIsNone(quiet.fused)
        self.assertIsNone(quiet.weights)
        self.assertEqual(quiet.final_state.logical_steps, (4, 4, 0))
        self.assertTrue(torch.equal(quiet.rates_hz, torch.zeros_like(quiet.rates_hz)))
        first = self.advance()
        no_mask = torch.zeros_like(self.mask)
        absent = self.advance(inputs=(None, None, None), mask=no_mask, state=first.final_state)
        self.assertEqual(absent.status, "NO_VALID_MODALITY")
        self.assertIsNone(absent.baseline_weights)
        self.assertIsNone(absent.fused)
        self.assert_tree_equal(self.adapter.to_sections(absent.final_state),
                               self.adapter.to_sections(first.final_state))

    def test_interleaved_sessions_and_exact_resume(self):
        a = self.advance(session="A")
        a_before = self.adapter.to_sections(a.final_state)
        b = self.advance(session="B")
        a_next = self.advance(state=a.final_state, session="A")
        b_next = self.advance(state=b.final_state, session="B")
        fresh = self.make_adapter()
        resumed = fresh.from_sections(a_before, session_id="A")
        restarted = self.advance(adapter=fresh, state=resumed, session="A")
        self.assert_tree_equal(self.adapter.to_sections(a_next.final_state),
                               fresh.to_sections(restarted.final_state))
        self.assertTrue(torch.equal(a_next.fused, restarted.fused))
        self.assertTrue(torch.equal(a_next.fused, b_next.fused))
        self.assert_tree_equal(self.adapter.to_sections(a.final_state), a_before)
        # Export and restore are independent copies.
        saved_v = a_before[self.section]["payload"]["channels"][0]["native"][self.native_section]["voltage_mV"]
        resumed_v = resumed.channels[0].neuron.neuron.voltage_mV
        self.assertNotEqual(saved_v.data_ptr(), resumed_v.data_ptr())
        saved_v.add_(1.)
        self.assertFalse(torch.equal(saved_v, resumed_v))
        with self.assertRaises(ValueError):
            self.advance(state=a.final_state, session="B")

    def test_tampering_and_cross_channel_binding_rejected(self):
        from perception.spiking_thalamic_gate import _digest
        initial = self.adapter.to_sections(self.advance().final_state)
        with self.assertRaises(ValueError):
            self.adapter.from_sections(initial, session_id="B")
        with self.assertRaises(ValueError):
            self.make_adapter(gain=999.).from_sections(initial, session_id="A")
        for action in ("extra", "missing", "clock", "corrupt_tensor", "swap", "swap_rehashed", "manifest", "alias"):
            with self.subTest(action=action):
                saved = deepcopy(initial)
                envelope = saved[self.section]
                payload = envelope["payload"]
                entries = payload["channels"]
                if action == "extra":
                    entries[0]["native"][self.native_section]["extra"] = 1
                elif action == "missing":
                    del entries[0]["native"][self.native_section]["adaptation_pA"]
                elif action == "clock":
                    entries[0]["logical_step"] += 4
                elif action == "corrupt_tensor":
                    entries[0]["native"][self.native_section]["voltage_mV"].add_(1.)
                elif action == "manifest":
                    payload["manifest"]["source_sha256"] = "0"*64
                elif action == "alias":
                    nested = entries[0]["native"][self.native_section]
                    nested["adaptation_pA"] = nested["voltage_mV"]
                    envelope["sha256"] = _digest(payload)
                elif action == "swap":
                    entries[0], entries[1] = entries[1], entries[0]
                else:
                    entries[0]["native"], entries[1]["native"] = entries[1]["native"], entries[0]["native"]
                    envelope["sha256"] = _digest(payload)
                with self.assertRaises(ValueError):
                    self.adapter.from_sections(saved, session_id="A")

    def test_failure_does_not_publish_or_mutate_input(self):
        first = self.advance().final_state
        before = self.adapter.to_sections(first)
        # Fail the second valid numerical channel after the first has advanced
        # in its local copy. The caller still owns the unchanged input.
        with patch.object(self.adapter._prepared[1], "simulate", side_effect=ValueError("fixture failure")):
            with self.assertRaisesRegex(ValueError, "fixture failure"):
                self.advance(state=first)
        self.assert_tree_equal(before, self.adapter.to_sections(first))

    def test_config_snapshot_and_invalid_inputs(self):
        before = self.advance()
        with torch.no_grad():
            self.config.connectivity.weights_nS.fill_(10.)
        self.assert_tree_equal(self.adapter.to_sections(before.final_state),
                               self.adapter.to_sections(self.advance().final_state))
        with self.assertRaises(ValueError):
            self.make_adapter(config=replace(self.config, provenance_fingerprint="0"*64))
        with self.assertRaises(ValueError):
            self.advance(mask=torch.ones((1, 3), dtype=torch.int64))
        with self.assertRaises(ValueError):
            self.advance(inputs=(torch.full((1, 2), float("nan"), dtype=torch.float64),
                                 self.inputs[1], None))
        with self.assertRaises(ValueError):
            self.advance(inputs=(self.inputs[0].float(), self.inputs[1], None))
        with self.assertRaises(ValueError):
            self.Gate(self.config, synthetic_source_sha256=self.source,
                      window_steps=65, current_offset_pA=0., current_gain_pA=1.)

    def test_existing_encoded_sensory_coordinator_calls_real_gate_only(self):
        from perception.contracts import SensorModality
        from perception.sensory_cortex import EncodedSensorySignal, EncoderDescriptor
        from perception.sensory_agent import SensoryAgentCoordinator

        modality = SensorModality.SCREEN
        descriptor = EncoderDescriptor(modality=modality, encoder_id="manufactured-screen",
                                       version="1", output_dim=2)
        cortex = SimpleNamespace(encoder_descriptor=lambda m: descriptor if m == modality else None)
        stream = SimpleNamespace(cortex=cortex, step=lambda: self.fail("unexpected live capture"))
        agent = torch.nn.Module()
        agent.thalamus = self.thalamus
        agent.step = lambda *a, **k: self.fail("unexpected agent/action call")
        coordinator = SensoryAgentCoordinator(agent, stream)
        signal = EncodedSensorySignal(
            modality=modality, source="fixture-display", sequence=0, timestamp_ns=0,
            encoder_id="manufactured-screen", encoder_version="1",
            representation=torch.tensor([1., 2.], dtype=torch.float64))
        result = coordinator.project_signals_through_spiking_gate(
            [signal], circuit_gate=self.adapter, session_id="A")
        self.assertEqual(result.status, "READY")
        self.assertEqual(result.modality_mask.tolist(), [[True, False, False]])
        self.assertEqual(result.final_state.logical_steps, (4, 0, 0))
        self.assertEqual(result.weights.tolist(), [[1., 0., 0.]])
        absent = coordinator.project_signals_through_spiking_gate(
            [], circuit_gate=self.adapter, session_id="A", initial_state=result.final_state)
        self.assertEqual(absent.status, "NO_VALID_MODALITY")
        self.assertEqual(absent.final_state.logical_steps, (4, 0, 0))
        stale = replace(signal, encoder_version="2")
        with self.assertRaises(ValueError):
            coordinator.project_signals_through_spiking_gate(
                [stale], circuit_gate=self.adapter, session_id="A")


if __name__ == "__main__":
    unittest.main()
