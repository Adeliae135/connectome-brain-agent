"""Public fixed backend dispatch, full native parity and portable checkpoint."""
from dataclasses import replace
import os
import gc

import pytest
import torch

from core.fixed_execution import prepare_fixed_circuit
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit
from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.heterogeneous_circuit_benchmark import _assert_sections
from evaluation.native_metal_tiled_validation import cpu_sections, assert_exact_sections
from evaluation.metal_packed_group_end_flag_sell_circuit import MetalPackedGroupEndFlagSellCircuit
from evaluation.metal_intrinsic_dictionary_sell_circuit import MetalIntrinsicDictionarySellCircuit
from evaluation.metal_block_weight_palette_dictionary_sell_circuit import MetalBlockWeightPaletteDictionarySellCircuit
from evaluation.metal_split_palette_key_sell_circuit import MetalSplitPaletteKeySellCircuit
from evaluation.metal_split_palette_key_sell_benchmark import construction_preflight, group_preflight
from evaluation.metal_byte_sell_benchmark import check_streaming
from evaluation.metal_incoming_benchmark import threshold_check

NATIVE = {
    "metal-packed": MetalPackedGroupEndFlagSellCircuit,
    "metal-intrinsic": MetalIntrinsicDictionarySellCircuit,
    "metal-block-palette": MetalBlockWeightPaletteDictionarySellCircuit,
    "metal-split-palette": MetalSplitPaletteKeySellCircuit,
}


def fixed_workload(n, steps, device):
    cfg, drive, reward, budget = learning_workload(n, steps, device)
    cfg, _ = condition(cfg, reward, budget, "fixed")
    g = cfg.connectivity
    ordinal = torch.arange(g.edge_count)
    weights = ((g.post_indices.cpu().long()//32*64+ordinal%64+1).float()/262144.)
    return replace(cfg, connectivity=replace(g, weights_nS=weights.to(device))), drive


def exact_trace(cfg, a, b):
    for field in ("spikes", "voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"):
        x, y = getattr(a, field), getattr(b, field)
        assert torch.equal(x, y)
        if x.dtype.is_floating_point:
            assert torch.equal(torch.signbit(x), torch.signbit(y))
    assert_exact_sections(cpu_sections(a.final_state.to_sections(cfg)),cpu_sections(b.final_state.to_sections(cfg)))


def test_reference_and_reject_unavailable_explicit_metal():
    cfg, drive = fixed_workload(65, 17, torch.device("cpu"))
    a = prepare_fixed_circuit(cfg)
    assert type(a) is PreparedFixedCircuit
    exact_trace(cfg, a.simulate(drive), PreparedFixedCircuit(cfg).simulate(drive))
    for profile in NATIVE:
        with pytest.raises(RuntimeError, match="actual MPS required"):
            prepare_fixed_circuit(cfg, profile=profile)
    for profile in (None, "auto", "cuda", True):
        with pytest.raises(ValueError, match="unknown prepared fixed profile"):
            prepare_fixed_circuit(cfg, profile=profile)


def test_learning_rejected_for_all_profiles():
    cfg, _, reward, budget = learning_workload(65, 17, torch.device("cpu"))
    cfg, _ = condition(cfg, reward, budget, "competitive")
    for profile in ("reference", *NATIVE):
        with pytest.raises(ValueError, match="fixed weights only"):
            prepare_fixed_circuit(cfg, profile=profile)


@pytest.fixture
def mps():
    if os.environ.get("CONNECTOME_NATIVE_TEST_DEVICE") != "mps":
        pytest.skip("dedicated actual Metal job required")
    assert torch.backends.mps.is_available()
    return torch.device("mps")


@pytest.mark.parametrize("n", [65, 4096, 65536])
def test_actual_public_fixed_profiles(mps, n):
    if n == 65536:
        gc.collect(); torch.mps.empty_cache()
        # Retain the full 512-step experiment admission, even though the
        # API integration test exercises 33 steps only. No silent skip.
        assert construction_preflight(n)["allowed"]
    cfg, drive = fixed_workload(n, 33, mps)
    drive[0,0,::7] = 100000.
    drive[17,0,::3] = 100000.
    ref = prepare_fixed_circuit(cfg)
    assert type(ref) is PreparedFixedCircuit
    base = prepare_fixed_circuit(cfg, profile="metal-packed")
    truth = base.simulate(drive[:9])
    checkpoint = HeterogeneousCircuitState.from_sections(truth.final_state.to_sections(cfg), cfg, expected_logical_step=9)
    before = checkpoint.to_sections(cfg)
    expected = base.simulate(drive[9:], initial_state=checkpoint)
    for profile, cls in NATIVE.items():
        if n == 65536:
            assert group_preflight(n)["allowed"]
        actual = prepare_fixed_circuit(cfg, profile=profile)
        assert type(actual) is cls
        out = actual.simulate(drive[9:], initial_state=checkpoint)
        exact_trace(cfg, expected, out)
        assert actual.last_native_dispatches == 25
        assert actual.last_analog_trace_bytes == 16 * 24 * n
        assert torch.equal(actual.last_activity_flags, out.spikes.reshape(24, -1).any(dim=1).int())
        if profile != "metal-packed":
            assert actual.intrinsic_dictionary_bytes < actual.original_intrinsic_bytes
        restored = HeterogeneousCircuitState.from_sections(out.final_state.to_sections(cfg), cfg, expected_logical_step=33)
        exact_trace(cfg, base.simulate(drive[:3], initial_state=restored),
                          actual.simulate(drive[:3], initial_state=restored))
        dense = check_streaming(cfg, ref, actual, drive, 16, reference_chunk=8)
        assert dense["spike_mismatches"] == 0
        assert dense["full_trace_and_checkpoint"] == dense["restored_continuation"] == "passed"
        threshold = threshold_check(cfg, actual, ref)
        assert threshold["spike_mismatches"] == threshold["outside_voltage_tolerance"] == 0
        _assert_sections(before, checkpoint.to_sections(cfg), rtol=0, atol=0)
        del actual, out, restored
        gc.collect(); torch.mps.empty_cache()
