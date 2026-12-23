"""Synthetic recurrent AdEx reference with explicit delays and optional local STDP."""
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
from core.delayed_pair_stdp import DelayedPairSTDP, DelayedPairSTDPState
from core.synaptic_plasticity import PairSTDPParameters
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP, DelayedThreeFactorSTDPState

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
    plasticity_parameters: PairSTDPParameters | ThreeFactorSTDPParameters | None = None
    excitatory_budget_nS: float | None = None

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
        if self.excitatory_budget_nS is not None and not isinstance(self.plasticity_parameters, ThreeFactorSTDPParameters):
            raise ValueError("excitatory budget requires three-factor plasticity")
        if self.plasticity_parameters is not None:
            self.learner()

    def learner(self):
        p = self.plasticity_parameters
        if p is None:
            return None
        if isinstance(p, ThreeFactorSTDPParameters):
            return DelayedThreeFactorSTDP(self.connectivity, self.delay_steps, p,
                                          excitatory_budget_nS=self.excitatory_budget_nS)
        return DelayedPairSTDP(self.connectivity, self.delay_steps, p)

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
        if self.plasticity_parameters is not None:
            self.learner()
            rule = ("arrival-three-factor-stdp-excitatory-v1"
                    if isinstance(self.plasticity_parameters, ThreeFactorSTDPParameters)
                    else "arrival-pair-stdp-excitatory-v1")
            payload["plasticity"] = {"rule": rule,
                                     "parameters": asdict(self.plasticity_parameters)}
        if self.excitatory_budget_nS is not None:
            payload["excitatory_competition"] = {"rule": "incoming-excitatory-proportional-cap-v1",
                                                "budget_nS": float(self.excitatory_budget_nS)}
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
    plasticity: DelayedPairSTDPState | None = None

    def validate(self, config: HeterogeneousCircuitConfiguration) -> None:
        self.neuron.validate(configuration=config.neurons, dt_ms=config.dt_ms, substeps=config.substeps)
        self._validate_circuit_bound(config, config.fingerprint(), config.learner())

    def _validate_prepared(self, config, fingerprint, neuron_fingerprint, learner):
        # Only an owning prepared runtime may supply its checked static binding.
        self.neuron._validate_bound(config.neurons.neuron_ids, neuron_fingerprint)
        self._validate_circuit_bound(config, fingerprint, learner)

    def _validate_circuit_bound(self, config, fingerprint, learner):
        if self.config_fingerprint != fingerprint:
            raise ValueError("circuit checkpoint configuration does not match")
        v = self.neuron.neuron.voltage_mV
        graph = config.connectivity
        if v.device != graph.device or v.dtype != graph.dtype:
            raise ValueError("checkpoint must match connectivity device and dtype")
        queue_shape = config.pending_shape(v.shape[0])
        states = (
            (self.synapse.excitatory_nS, v.shape), (self.synapse.inhibitory_nS, v.shape),
            (self.pending_excitatory_nS, queue_shape), (self.pending_inhibitory_nS, queue_shape),
        )
        for value, shape in states:
            if not torch.is_tensor(value) or value.shape != shape or value.dtype != v.dtype or value.device != v.device:
                raise ValueError("conductance and pending event state shape, dtype or device mismatch")
        # Keep every numeric predicate; combine scalar device predicates before
        # a single host read. Do not concatenate the large checkpoint tensors.
        valid = torch.stack([torch.isfinite(value).all() & ~(value < 0).any()
                             for value, _ in states]).all()
        if not valid:
            raise ValueError("conductance and pending events must be finite and non-negative")
        if config.plasticity_parameters is None:
            if self.plasticity is not None:
                raise ValueError("fixed circuit cannot restore plasticity state")
        else:
            if self.plasticity is None:
                raise ValueError("plastic circuit checkpoint missing plasticity state")
            if isinstance(self.plasticity, DelayedThreeFactorSTDPState) != isinstance(learner, DelayedThreeFactorSTDP):
                raise ValueError("checkpoint plasticity rule mismatch")
            learner.validate(self.plasticity, v.shape[0], self.neuron.logical_step)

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
        if self.plasticity is not None:
            sections[SECTION]["plasticity"] = {name: _copy(getattr(self.plasticity, name))
                for name in ("arrival_trace", "post_trace", "weights_nS", "spike_history")}
            if isinstance(self.plasticity, DelayedThreeFactorSTDPState):
                sections[SECTION]["plasticity"]["eligibility"] = _copy(self.plasticity.eligibility)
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
            plasticity = None
            if "plasticity" in values:
                raw = values["plasticity"]
                def learning_tensor(name, dtype):
                    value = raw[name]
                    if not torch.is_tensor(value) or value.dtype != dtype:
                        raise ValueError("plasticity checkpoint tensor dtype mismatch")
                    return _copy(value, device=config.connectivity.device)
                fields = (
                    learning_tensor("arrival_trace", config.connectivity.dtype),
                    learning_tensor("post_trace", config.connectivity.dtype),
                    learning_tensor("weights_nS", config.connectivity.dtype),
                    learning_tensor("spike_history", torch.bool),
                )
                if "eligibility" in raw:
                    plasticity = DelayedThreeFactorSTDPState(*fields, learning_tensor("eligibility", config.connectivity.dtype))
                else:
                    plasticity = DelayedPairSTDPState(*fields)
            state = cls(neuron, ConductanceState(tensor("excitatory_nS"), tensor("inhibitory_nS")),
                        tensor("pending_excitatory_nS"), tensor("pending_inhibitory_nS"), fingerprint, plasticity)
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
        yield delay, rows, SparseEventProjector(subgraph)


@torch.no_grad()
def simulate_heterogeneous_circuit(
    config: HeterogeneousCircuitConfiguration, current_pA: torch.Tensor, *,
    initial_state: HeterogeneousCircuitState | None = None,
    modulator: torch.Tensor | None = None,
) -> HeterogeneousCircuitTrace:
    """Integrate fixed or opt-in learned weights; spikes arrive at t+delay_steps.

    Conductance current uses the pre-step voltage and is held for the neuron
    substeps. This is an explicit reference approximation, not a fitted
    biological network. Pair-STDP, if explicitly enabled, uses arrival timing
    and updates only future emissions. Three-factor mode requires explicit
    finite [time, batch] signed modulation; zero freezes weights, not traces.
    No empirical parameter promotion.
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
    learner = config.learner()
    reward_mode = isinstance(learner, DelayedThreeFactorSTDP)
    if reward_mode:
        if (not torch.is_tensor(modulator) or modulator.shape != (steps, batch)
                or modulator.device != graph.device or modulator.dtype != graph.dtype
                or not torch.isfinite(modulator).all()):
            raise ValueError("three-factor circuit requires finite [time, batch] modulator")
    elif modulator is not None:
        raise ValueError("modulator is only valid for three-factor circuit")
    if initial_state is None:
        neural = neuron.initial_state(batch, device=graph.device, dtype=graph.dtype)
        zero = current_pA.new_zeros((batch, count))
        syn = ConductanceState(zero, zero.clone())
        pending_exc = current_pA.new_zeros(queue_shape)
        pending_inh = torch.zeros_like(pending_exc)
        start = 0
        plasticity = learner.initial_state(batch) if learner is not None else None
    else:
        initial_state.validate(config)
        neural = initial_state.neuron.neuron
        if neural.voltage_mV.shape != (batch, count):
            raise ValueError("checkpoint batch does not match request")
        syn = initial_state.synapse
        pending_exc = _copy(initial_state.pending_excitatory_nS)
        pending_inh = _copy(initial_state.pending_inhibitory_nS)
        start = initial_state.neuron.logical_step
        plasticity = initial_state.plasticity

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
        for delay, rows, projector in projectors:
            weights = None if plasticity is None else plasticity.weights_nS[:, rows]
            events = projector.project(emitted, weights_nS=weights)
            arrival = (step + delay) % max_delay
            pending_exc[arrival].add_(events.excitatory_nS)
            pending_inh[arrival].add_(events.inhibitory_nS)
        if reward_mode:
            plasticity = learner.step(emitted, plasticity, logical_step=step, dt_ms=config.dt_ms,
                                      modulator=modulator[offset])
        elif learner is not None:
            plasticity = learner.step(emitted, plasticity, logical_step=step, dt_ms=config.dt_ms)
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
        pending_exc, pending_inh, fingerprint, plasticity,
    )
    state.validate(config)
    return HeterogeneousCircuitTrace(torch.stack(voltages), torch.stack(adaptations), torch.stack(spikes),
                                     torch.stack(excitatory), torch.stack(inhibitory), state)
