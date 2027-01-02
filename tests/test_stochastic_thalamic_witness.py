"""Numerical wiring controls for manufactured stochastic thalamic evidence."""
import hashlib
import json
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from core.dynamics.heterogeneous_adex_circuit import simulate_heterogeneous_circuit
    from evaluation import stochastic_thalamic_witness as witness
    from perception.spiking_thalamic_gate import FixedSpikingThalamicGate


@unittest.skipIf(torch is None, "Torch not installed")
class StochasticThalamicWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = witness.run_stochastic_thalamic_witness()

    def assert_tensor_equal(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def assert_arm_equal(self, gate, actual, expected):
        self.assertEqual(actual.status, expected.status)
        for name in ("fused", "weights", "baseline_weights", "rates_hz", "modality_mask"):
            self.assert_tensor_equal(getattr(actual, name), getattr(expected, name))
        actual_sections = gate.to_sections(actual.final_state)
        expected_sections = gate.to_sections(expected.final_state)
        self.assertEqual(actual_sections["fixed_spiking_thalamic_gate"]["sha256"],
                         expected_sections["fixed_spiking_thalamic_gate"]["sha256"])

    def test_zero_noise_is_direct_fixed_advance_including_native_checkpoint(self):
        config, thalamus, inputs, mask = witness._fixture()
        gate = witness._new_gate(config)
        direct = gate.advance(thalamus, inputs, mask, session_id=witness._SESSION)
        zeros = tuple(torch.zeros_like(tape) for tape in self.report.applied_ou_pA)
        # The exact-zero arm must never decorate the simulator.
        with patch.object(witness, "_CurrentTape", side_effect=AssertionError("unexpected tape shim")):
            zero, spikes = witness._run_gate(config, thalamus, inputs, mask, zeros)
        self.assertEqual(spikes, ())
        self.assert_arm_equal(gate, direct, self.report.fixed)
        self.assert_arm_equal(gate, direct, zero)
        self.assert_arm_equal(gate, direct, self.report.zero_noise)

    def test_ann_only_weights_and_fusion_are_matched_to_snn_inputs(self):
        config, thalamus, inputs, mask = witness._fixture()
        with torch.no_grad():
            # Independent ANN compatibility comparison using a harmless zero
            # placeholder for the legacy method, not the witness's missing lane.
            fused, weights, _ = thalamus(*inputs[:2], torch.zeros_like(inputs[0]), modality_mask=mask)
        self.assert_tensor_equal(self.report.ann_weights, weights)
        self.assert_tensor_equal(self.report.ann_fused, fused)
        for arm in (self.report.fixed, self.report.zero_noise, self.report.ou, self.report.swapped):
            self.assert_tensor_equal(arm.baseline_weights, weights)
        self.assertFalse(torch.equal(self.report.ann_fused, self.report.fixed.fused))

    def test_ou_and_swap_spikes_equal_direct_recurrent_simulation(self):
        config, _, inputs, _ = witness._fixture()
        r = self.report
        for arm, tapes, spikes in (
            (r.ou, r.applied_ou_pA, r.ou_spikes),
            (r.swapped, r.applied_ou_pA[::-1], r.swapped_spikes),
        ):
            self.assertEqual(arm.status, "READY")
            expected_rates = torch.zeros_like(arm.rates_hz)
            for i, channel in enumerate(("screen", "camera")):
                with self.subTest(channel=channel, swapped=arm is r.swapped):
                    # Independently assemble the #638 per-lane provenance and
                    # physical drive. No OU-source spikes/voltages enter here.
                    label = json.dumps(["fixed_spiking_thalamic_gate", witness._SOURCE, channel],
                                       sort_keys=True, separators=(",", ":"), allow_nan=False)
                    native = replace(config, provenance_fingerprint=hashlib.sha256(label.encode()).hexdigest())
                    scalar = witness._OFFSET_PA + witness._GAIN_PA * r.ann_weights[0, i].item()
                    current = torch.full_like(tapes[i], scalar) + tapes[i]
                    ref = simulate_heterogeneous_circuit(native, current)
                    self.assert_tensor_equal(spikes[i], ref.spikes)
                    state = arm.final_state.channels[i]
                    self.assert_tensor_equal(state.neuron.neuron.voltage_mV, ref.final_state.neuron.neuron.voltage_mV)
                    duration = witness._WINDOW_STEPS * config.dt_ms / 1000
                    hz = (ref.spikes.to(torch.float32).sum(dim=0) / duration)[0, :]
                    expected_rates[0, i] = hz.to(dtype=witness._DTYPE).mean()
            self.assert_tensor_equal(arm.rates_hz, expected_rates)
            expected_weights = expected_rates / expected_rates.sum()
            self.assert_tensor_equal(arm.weights, expected_weights)
            self.assert_tensor_equal(arm.fused, inputs[0] * expected_weights[0, 0]
                                     + inputs[1] * expected_weights[0, 1])
        self.assertFalse(torch.equal(r.fixed.fused, r.ou.fused))
        self.assertFalse(torch.equal(r.ou.fused, r.swapped.fused))

    def test_no_absent_projection_or_noise_draw(self):
        config, thalamus, inputs, mask = witness._fixture()
        inputs = (*inputs[:2], object())
        with (patch.object(witness, "_fixture", return_value=(config, thalamus, inputs, mask)),
              patch.object(thalamus.audio_proj, "forward", side_effect=AssertionError("absent projection")),
              patch.object(witness, "initialize_stochastic_ou_adex",
                           wraps=witness.initialize_stochastic_ou_adex) as initialize):
            r = witness.run_stochastic_thalamic_witness()
        self.assertEqual([call.kwargs["seed"] for call in initialize.call_args_list], list(r.seeds))
        self.assertEqual(r.rng_draw_steps, (witness._WINDOW_STEPS, witness._WINDOW_STEPS))
        for arm in (r.fixed, r.zero_noise, r.ou, r.swapped):
            self.assertEqual(arm.final_state.logical_steps, (witness._WINDOW_STEPS, witness._WINDOW_STEPS, 0))
            self.assertIsNone(arm.final_state.channels[2])
            self.assertEqual(arm.rates_hz[0, 2].item(), 0.0)
            self.assertEqual(arm.weights[0, 2].item(), 0.0)

    def test_same_seed_replay_and_global_rng_is_untouched(self):
        before = torch.random.get_rng_state()
        other = witness.run_stochastic_thalamic_witness()
        self.assert_tensor_equal(torch.random.get_rng_state(), before)
        config, _, _, _ = witness._fixture()
        gate = witness._new_gate(config)
        for arm in ("fixed", "zero_noise", "ou", "swapped"):
            self.assert_arm_equal(gate, getattr(self.report, arm), getattr(other, arm))
        for attr in ("applied_ou_pA", "ou_spikes", "swapped_spikes"):
            for a, b in zip(getattr(self.report, attr), getattr(other, attr)):
                self.assert_tensor_equal(a, b)
        first, second = other.applied_ou_pA
        self.assertFalse(torch.equal(first, second))
        for tape in (first, second):
            self.assertEqual(torch.count_nonzero(tape[0]).item(), 0)
            self.assertGreater(torch.count_nonzero(tape[1:]).item(), 0)

    def test_malformed_tape_rejected_before_gate_advance(self):
        config, thalamus, inputs, mask = witness._fixture()
        good = self.report.applied_ou_pA[0]
        with patch.object(FixedSpikingThalamicGate, "advance", side_effect=AssertionError("late validation")):
            for bad in (good[:-1], good.float(), torch.full_like(good, float("nan")), None):
                with self.subTest(bad_type=type(bad)), self.assertRaisesRegex(ValueError, "invalid OU current"):
                    witness._run_gate(config, thalamus, inputs, mask, (good, bad))

    def test_combined_overflow_never_reaches_simulator(self):
        drive = torch.full((2, 1, 2), torch.finfo(witness._DTYPE).max, dtype=witness._DTYPE)
        config, _, _, _ = witness._fixture()
        prepared = witness._new_gate(config)._prepared[0]
        tape = witness._CurrentTape(prepared, drive)
        with patch.object(prepared, "simulate", side_effect=AssertionError("nonfinite drive delivered")):
            with self.assertRaisesRegex(ValueError, "nonfinite combined"):
                tape.simulate(drive, initial_state=None)
        self.assertIsNone(tape.spikes)
        minus_zero = -torch.zeros_like(drive)
        self.assertTrue(bool(torch.signbit(witness._add_current(minus_zero, torch.zeros_like(drive))).all()))


if __name__ == "__main__":
    unittest.main()
