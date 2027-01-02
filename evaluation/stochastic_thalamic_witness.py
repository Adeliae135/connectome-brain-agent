"""Manufactured CPU witness for OU current entering the fixed AdEx thalamic gate.

One predeclared cold-start window; no live path, fitting, receptor effects,
learning, hardware benchmark or inference about biological noise. The OU
reference's own voltage and spikes are not evidence used by this witness.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch

from core.connectivity.sparse_connectivity import SparseConnectivity
from core.dynamics.adaptive_dynamics import AdExParameters
from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.dynamics.stochastic_ou_adex import (
    StochasticOUAdExConfiguration,
    initialize_stochastic_ou_adex,
    run_stochastic_ou_adex_chunk,
)
from perception.spiking_thalamic_gate import FixedSpikingThalamicGate, SpikingGateResult
from perception.thalamus_gate import ThalamusAttentionGate


_DTYPE = torch.float64
_WINDOW_STEPS = 16
_SOURCE = hashlib.sha256(b"manufactured-stochastic-thalamic-witness-v1").hexdigest()
_SESSION = "manufactured-stochastic-thalamic-witness-v1"
_SEEDS = (17, 29)
_OFFSET_PA = 175.0
_GAIN_PA = 200.0
_TAU_MS = 4.0
_STD_PA = 250.0


@dataclass(frozen=True)
class StochasticThalamicWitness:
    """Fixed/zero/OU/swap results use the same ANN, observability and genesis."""

    ann_weights: torch.Tensor
    ann_fused: torch.Tensor
    fixed: SpikingGateResult
    zero_noise: SpikingGateResult
    ou: SpikingGateResult
    swapped: SpikingGateResult
    applied_ou_pA: tuple[torch.Tensor, torch.Tensor]
    ou_spikes: tuple[torch.Tensor, torch.Tensor]
    swapped_spikes: tuple[torch.Tensor, torch.Tensor]
    seeds: tuple[int, int]
    rng_draw_steps: tuple[int, int]


@torch.no_grad()
def _fixture():
    p = AdExParameters(
        capacitance_pF=20.0, leak_conductance_nS=1.0, spike_cutoff_mV=-40.0,
        adaptation_coupling_nS=0.0, spike_adaptation_pA=0.0,
    )
    neurons = HeterogeneousAdExConfiguration(("fixture-e", "fixture-i"), (p, p))
    graph = SparseConnectivity(
        torch.tensor([0, 1], device="cpu"), torch.tensor([1, 0], device="cpu"),
        torch.tensor([0.2, 0.1], dtype=_DTYPE, device="cpu"),
        torch.tensor([False, True], device="cpu"), 2, 2,
    )
    config = HeterogeneousCircuitConfiguration(
        neurons, graph, (1, 2), 1.0, substeps=1, provenance_fingerprint=_SOURCE,
    )
    # Construct without drawing random initial parameters from the caller's RNG.
    with torch.device("meta"):
        thalamus = ThalamusAttentionGate(2)
    thalamus = thalamus.to(dtype=_DTYPE).to_empty(device="cpu").eval()
    for layer in (thalamus.screen_proj, thalamus.camera_proj, thalamus.audio_proj):
        layer.weight.copy_(torch.eye(2, dtype=_DTYPE, device="cpu"))
        layer.bias.zero_()
    thalamus.spotlight_gate.weight.zero_()
    thalamus.spotlight_gate.bias.zero_()
    thalamus.spotlight_gate.weight[0, 0] = 0.5
    thalamus.spotlight_gate.weight[1, 2] = 0.5
    inputs = (
        torch.tensor([[1.0, -1.0]], dtype=_DTYPE, device="cpu"),
        torch.tensor([[0.5, 2.0]], dtype=_DTYPE, device="cpu"),
        None,
    )
    mask = torch.tensor([[True, True, False]], device="cpu")
    return config, thalamus, inputs, mask


def _new_gate(config):
    return FixedSpikingThalamicGate(
        config, synthetic_source_sha256=_SOURCE, window_steps=_WINDOW_STEPS,
        current_offset_pA=_OFFSET_PA, current_gain_pA=_GAIN_PA,
    )


def _ou_tape(config, seed):
    ou_config = StochasticOUAdExConfiguration(
        config.neurons, config.dt_ms, config.substeps, _TAU_MS, _STD_PA,
    )
    drive = torch.zeros((_WINDOW_STEPS, 1, config.connectivity.n_pre), dtype=_DTYPE, device="cpu")
    state = initialize_stochastic_ou_adex(ou_config, batch_size=1, seed=seed, dtype=_DTYPE)
    trace = run_stochastic_ou_adex_chunk(
        ou_config, drive, initial_runtime_state=state, max_trace_elements=4 * drive.numel(),
    )
    return trace.applied_noise_pA, trace.final_state.rng_draw_steps


def _validate_tape(tape, shape, dtype, device):
    if (not torch.is_tensor(tape) or tape.layout != torch.strided
            or tape.shape != shape or tape.dtype != dtype or tape.device != device
            or not bool(torch.isfinite(tape).all())):
        raise ValueError("invalid OU current tape")


def _add_current(current, noise):
    _validate_tape(noise, current.shape, current.dtype, current.device)
    # Preserve the fixed path's drive at zero-noise ticks (even signed zero).
    combined = torch.where(noise == 0, current, current + noise)
    if not bool(torch.isfinite(combined).all()):
        raise ValueError("nonfinite combined thalamic current")
    return combined


class _CurrentTape:
    """Evaluation-only decorator on a fresh #638 prepared reference lane."""

    def __init__(self, prepared, tape):
        self._prepared = prepared
        self._tape = tape
        self.spikes = None

    @property
    def config_fingerprint(self):
        return self._prepared.config_fingerprint

    def simulate(self, current, *, initial_state):
        result = self._prepared.simulate(_add_current(current, self._tape), initial_state=initial_state)
        self.spikes = result.spikes.detach().clone()
        return result


def _run_gate(config, thalamus, inputs, mask, tapes=None):
    gate = _new_gate(config)
    # Bind only the two observed lanes. Deliberate use of #638's private
    # prepared-lane seam, confined to this fresh gate object: callers enter via
    # real advance(), which retains its masked logits/current/rate/fusion logic.
    # A changed seam fails the witness; there is no fallback implementation.
    decorators = []
    if tapes is not None:
        if type(tapes) is not tuple or len(tapes) != 2 or mask.tolist() != [[True, True, False]]:
            raise ValueError("expected two tapes for observed screen and camera")
        shape = (_WINDOW_STEPS, 1, config.connectivity.n_pre)
        for tape in tapes:
            _validate_tape(tape, shape, _DTYPE, torch.device("cpu"))
        if any(bool(torch.count_nonzero(tape)) for tape in tapes):
            screen, camera, absent = gate._prepared
            decorators = [_CurrentTape(screen, tapes[0]), _CurrentTape(camera, tapes[1])]
            gate._prepared = (*decorators, absent)
    result = gate.advance(thalamus, inputs, mask, session_id=_SESSION)
    return result, tuple(lane.spikes for lane in decorators)


def _ann_only(thalamus, inputs, mask):
    screen = thalamus.screen_proj(inputs[0])
    camera = thalamus.camera_proj(inputs[1])
    projected = torch.stack((screen, camera, torch.zeros_like(screen)), dim=1)
    logits = thalamus.spotlight_gate(projected.flatten(start_dim=1))
    weights = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
    return weights, (weights.unsqueeze(-1) * projected).sum(dim=1)


@torch.no_grad()
def run_stochastic_thalamic_witness() -> StochasticThalamicWitness:
    """Compare ANN, fixed AdEx, exact zero, OU and same-tape channel swap.

    The ANN-only readout uses the observed projections and the same masked
    baseline probabilities as #638. Using legacy ANN forward would project an
    absent placeholder first; this witness deliberately never does so.
    """
    with torch.device("cpu"):
        config, thalamus, inputs, mask = _fixture()
        ann_weights, ann_fused = _ann_only(thalamus, inputs, mask)
        fixed, _ = _run_gate(config, thalamus, inputs, mask)
        tape0, draws0 = _ou_tape(config, _SEEDS[0])
        tape1, draws1 = _ou_tape(config, _SEEDS[1])
        tapes = (tape0, tape1)
        zeros = (torch.zeros_like(tape0), torch.zeros_like(tape1))
        zero, _ = _run_gate(config, thalamus, inputs, mask, zeros)
        ou, ou_spikes = _run_gate(config, thalamus, inputs, mask, tapes)
        swapped, swapped_spikes = _run_gate(config, thalamus, inputs, mask, tapes[::-1])
    return StochasticThalamicWitness(
        ann_weights, ann_fused, fixed, zero, ou, swapped, tapes, ou_spikes,
        swapped_spikes, _SEEDS, (draws0, draws1),
    )
