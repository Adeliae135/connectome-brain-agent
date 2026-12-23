"""Synthetic fixed-weight recurrent AdEx reference with explicit event delays."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.adaptive_dynamics import ConductanceState, ConductanceSynapseParameters, ConductanceSynapses
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron
from core.heterogeneous_adex_runtime_state import HeterogeneousAdExRuntimeState
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector

SECTION = "heterogeneous_adex_circuit"
SCHEMA = 1
# Reference implementation bounds dense delay buffers before allocating them.
MAX_PENDING_ELEMENTS = 10_000_000


@dataclass(frozen=True)
class HeterogeneousCircuitConfiguration:
    neurons: HeterogeneousAdExConfiguration
    connectivity: SparseConnectivity
    delay_steps: tuple[int, ...]
    dt_ms: float
    substeps: int = 4
    conductance: ConductanceSynapseParameters = ConductanceSynapseParameters()
    provenance_fingerprint: str | None = None

    def __post_init__(self):
        self.neurons.fingerprint(dt_ms=self.dt_ms, substeps=self.substeps)
        graph = self.connectivity
        count = len(self.neurons.neuron_ids)
        if graph.n_pre != count or graph.n_post != count:
            raise ValueError("connectivity must match ordered neuron count")
        if graph.dtype not in (torch.float32, torch.float64):
            raise TypeError("reference circuit requires float32 or float64")
        delays = tuple(self.delay_steps)
        if len(delays) != graph.edge_count or any(type(d) is not int or d < 1 for d in delays):
            raise ValueError("each edge requires a positive integer delay in integration steps")
        if not isinstance(self.conductance, ConductanceSynapseParameters):
            raise TypeError("expected ConductanceSynapseParameters")
        if not all(math.isfinite(v) for v in asdict(self.conductance).values()):
            raise ValueError("conductance parameters must be finite")
        if self.provenance_fingerprint is not None and (
            not isinstance(self.provenance_fingerprint, str)
            or len(self.provenance_fingerprint) != 64
            or any(c not in "0123456789abcdef" for c in self.provenance_fingerprint)
        ):
            raise ValueError("provenance_fingerprint must be a SHA-256 hex digest")
        object.__setattr__(self, "delay_steps", delays)

    @property
    def max_delay(self) -> int:
        return max(self.delay_steps, default=1)

    def fingerprint(self) -> str:
        graph = self.connectivity
        # Revalidate tensor-backed configuration before any run or restore.
        graph.__post_init__()
        if len(self.delay_steps) != graph.edge_count:
            raise ValueError("connectivity edge count no longer matches delays")
        payload = {
            "model": "heterogeneous-adex-fixed-delay-v1",
            "neurons": self.neurons.fingerprint(dt_ms=self.dt_ms, substeps=self.substeps),
            "conductance": asdict(self.conductance),
            "dtype": str(graph.dtype),
            "pre": graph.pre_indices.detach().cpu().tolist(),
            "post": graph.post_indices.detach().cpu().tolist(),
            "inhibitory": graph.is_inhibitory.detach().cpu().tolist(),
            "weights_nS": graph.weights_nS.detach().cpu().tolist(),
            "delay_steps": self.delay_steps,
        }
        # Preserve the existing fingerprint contract for unbound engineering circuits.
        if self.provenance_fingerprint is not None:
            payload["provenance_fingerprint"] = self.provenance_fingerprint
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()

    def pending_shape(self, batch: int) -> tuple[int, int, int]:
        count = len(self.neurons.neuron_ids)
        if 2 * self.max_delay * batch * count > MAX_PENDING_ELEMENTS:
            raise ValueError("reference circuit pending event buffer exceeds element limit")
        return self.max_delay, batch, count


def _copy(value: torch.Tensor, device=None) -> torch.Tensor:
    return value.detach().to(device=device).clone().contiguous()


@dataclass(frozen=True)
class HeterogeneousCircuitState:
    neuron: HeterogeneousAdExRuntimeState
    synapse: ConductanceState
    pending_excitatory_nS: torch.Tensor
    pending_inhibitory_nS: torch.Tensor
    config_fingerprint: str

    def validate(self, config: HeterogeneousCircuitConfiguration) -> None:
        self.neuron.validate(configuration=config.neurons, dt_ms=config.dt_ms, substeps=config.substeps)
        if self.config_fingerprint != config.fingerprint():
            raise ValueError("circuit checkpoint configuration does not match")
        v = self.neuron.neuron.voltage_mV
        graph = config.connectivity
        if v.device != graph.device or v.dtype != graph.dtype:
            raise ValueError("checkpoint must match connectivity device and dtype")
        queue_shape = config.pending_shape(v.shape[0])
        for value, shape in (
            (self.synapse.excitatory_nS, v.shape), (self.synapse.inhibitory_nS, v.shape),
            (self.pending_excitatory_nS, queue_shape), (self.pending_inhibitory_nS, queue_shape),
        ):
            if not torch.is_tensor(value) or value.shape != shape or value.dtype != v.dtype or value.device != v.device:
                raise ValueError("conductance and pending event state shape, dtype or device mismatch")
            if not torch.isfinite(value).all() or torch.any(value < 0):
                raise ValueError("conductance and pending events must be finite and non-negative")

    def to_sections(self, config: HeterogeneousCircuitConfiguration) -> dict[str, Any]:
        self.validate(config)
        sections = self.neuron.to_sections()
        sections[SECTION] = {
            "schema_version": SCHEMA,
            "logical_step": self.neuron.logical_step,
            "config_fingerprint": self.config_fingerprint,
            "excitatory_nS": _copy(self.synapse.excitatory_nS),
            "inhibitory_nS": _copy(self.synapse.inhibitory_nS),
            "pending_excitatory_nS": _copy(self.pending_excitatory_nS),
            "pending_inhibitory_nS": _copy(self.pending_inhibitory_nS),
        }
        return sections

    @classmethod
    def from_sections(cls, sections: Mapping[str, Any], config: HeterogeneousCircuitConfiguration,
                      *, expected_logical_step: int | None = None) -> "HeterogeneousCircuitState":
        try:
            values = sections[SECTION]
            schema, step = values["schema_version"], values["logical_step"]
            fingerprint = values["config_fingerprint"]
            if type(schema) is not int or schema != SCHEMA or type(step) is not int or step < 0:
                raise ValueError("invalid circuit checkpoint schema or logical step")
            if expected_logical_step is not None and (
                type(expected_logical_step) is not int or step != expected_logical_step
            ):
                raise ValueError("circuit checkpoint differs from enclosing logical step")

            def tensor(name):
                value = values[name]
                if not torch.is_tensor(value) or value.dtype != config.connectivity.dtype:
                    raise ValueError("circuit checkpoint tensor dtype mismatch")
                return _copy(value, device=config.connectivity.device)

            neuron = HeterogeneousAdExRuntimeState.from_sections(
                sections, configuration=config.neurons, dt_ms=config.dt_ms,
                substeps=config.substeps, device=config.connectivity.device, expected_logical_step=step,
            )
            state = cls(neuron, ConductanceState(tensor("excitatory_nS"), tensor("inhibitory_nS")),
                        tensor("pending_excitatory_nS"), tensor("pending_inhibitory_nS"), fingerprint)
        except (KeyError, TypeError) as exc:
            raise ValueError("missing or malformed circuit checkpoint fields") from exc
        state.validate(config)
        return state


@dataclass
class HeterogeneousCircuitTrace:
    voltage_mV: torch.Tensor
    adaptation_pA: torch.Tensor
    spikes: torch.Tensor
    excitatory_current_pA: torch.Tensor
    inhibitory_current_pA: torch.Tensor
    final_state: HeterogeneousCircuitState


def _projectors(config: HeterogeneousCircuitConfiguration):
    graph = config.connectivity
    groups: dict[int, list[int]] = {}
    for edge, delay in enumerate(config.delay_steps):
        groups.setdefault(delay, []).append(edge)
    for delay, indices in sorted(groups.items()):
        rows = torch.tensor(indices, dtype=torch.int64, device=graph.device)
        subgraph = SparseConnectivity(
            graph.pre_indices[rows], graph.post_indices[rows],
            graph.weights_nS[rows], graph.is_inhibitory[rows], graph.n_pre, graph.n_post,
        )
        yield delay, SparseEventProjector(subgraph)


@torch.no_grad()
def simulate_heterogeneous_circuit(
    config: HeterogeneousCircuitConfiguration, current_pA: torch.Tensor, *,
    initial_state: HeterogeneousCircuitState | None = None,
) -> HeterogeneousCircuitTrace:
    """Integrate fixed weights; a spike at step t arrives at t+delay_steps.

    Conductance current uses the pre-step voltage and is held for the neuron
    substeps. This is an explicit reference approximation, not a fitted
    biological network. No plasticity or empirical parameter promotion.
    """
    graph = config.connectivity
    fingerprint = config.fingerprint()
    if current_pA.ndim != 3 or min(current_pA.shape) < 1 or current_pA.shape[2] != graph.n_pre:
        raise ValueError("current must be [time, batch, ordered neuron]")
    if current_pA.device != graph.device or current_pA.dtype != graph.dtype or not torch.isfinite(current_pA).all():
        raise ValueError("current must be finite and match graph device and dtype")
    steps, batch, count = current_pA.shape
    queue_shape = config.pending_shape(batch)
    max_delay = queue_shape[0]
    neuron = HeterogeneousAdExNeuron(config.neurons)
    synapses = ConductanceSynapses(config.conductance)
    projectors = tuple(_projectors(config))
    if initial_state is None:
        neural = neuron.initial_state(batch, device=graph.device, dtype=graph.dtype)
        zero = current_pA.new_zeros((batch, count))
        syn = ConductanceState(zero, zero.clone())
        pending_exc = current_pA.new_zeros(queue_shape)
        pending_inh = torch.zeros_like(pending_exc)
        start = 0
    else:
        initial_state.validate(config)
        neural = initial_state.neuron.neuron
        if neural.voltage_mV.shape != (batch, count):
            raise ValueError("checkpoint batch does not match request")
        syn = initial_state.synapse
        pending_exc = _copy(initial_state.pending_excitatory_nS)
        pending_inh = _copy(initial_state.pending_inhibitory_nS)
        start = initial_state.neuron.logical_step

    voltages, adaptations, spikes, excitatory, inhibitory = [], [], [], [], []
    for offset, current in enumerate(current_pA.unbind(0)):
        step = start + offset
        slot = step % max_delay
        current_syn = synapses.step(
            neural.voltage_mV.reshape(-1),
            ConductanceState(syn.excitatory_nS.reshape(-1), syn.inhibitory_nS.reshape(-1)),
            dt_ms=config.dt_ms, excitatory_events_nS=pending_exc[slot].reshape(-1),
            inhibitory_events_nS=pending_inh[slot].reshape(-1),
        )
        pending_exc[slot].zero_()
        pending_inh[slot].zero_()
        syn = ConductanceState(current_syn.state.excitatory_nS.reshape(batch, count),
                               current_syn.state.inhibitory_nS.reshape(batch, count))
        neural, emitted = neuron.step(current, neural, dt_ms=config.dt_ms, substeps=config.substeps,
                                       synaptic_current_pA=current_syn.total_pA.reshape(batch, count))
        for delay, projector in projectors:
            events = projector.project(emitted)
            arrival = (step + delay) % max_delay
            pending_exc[arrival].add_(events.excitatory_nS)
            pending_inh[arrival].add_(events.inhibitory_nS)
        voltages.append(neural.voltage_mV)
        adaptations.append(neural.adaptation_pA)
        spikes.append(emitted)
        excitatory.append(current_syn.excitatory_pA.reshape(batch, count))
        inhibitory.append(current_syn.inhibitory_pA.reshape(batch, count))

    state = HeterogeneousCircuitState(
        HeterogeneousAdExRuntimeState.capture(neural, configuration=config.neurons,
                                             logical_step=start + steps, dt_ms=config.dt_ms,
                                             substeps=config.substeps),
        ConductanceState(_copy(syn.excitatory_nS), _copy(syn.inhibitory_nS)),
        pending_exc, pending_inh, fingerprint,
    )
    state.validate(config)
    return HeterogeneousCircuitTrace(torch.stack(voltages), torch.stack(adaptations), torch.stack(spikes),
                                     torch.stack(excitatory), torch.stack(inhibitory), state)
