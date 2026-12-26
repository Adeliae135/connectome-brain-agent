"""Recurrent predictive conductance circuit with delayed sparse spike feedback.

Sensory prediction/routing remains the afferent path. Output spikes are projected
through a separate recurrent graph and delivered after an explicit integer-step
axonal delay. Recurrent plasticity uses presynaptic spikes at delivery time and
the actual postsynaptic output spikes. This is a fixed-step engineering model,
not a continuous-time axonal solver or a dopamine model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Mapping

import torch

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.event_driven_conductance import ConductanceEventStep
from core.event_driven_conductance_plasticity import (
    EventDrivenConductancePlasticity,
    EventDrivenConductancePlasticityResult,
    EventDrivenConductancePlasticityState,
)
from core.event_driven_runtime import (
    ActiveEventProjector,
    SparseConductanceEvents,
)
from core.predictive_conductance_circuit import (
    PredictiveConductanceCircuit,
    PredictiveConductanceCircuitError,
    PredictiveConductanceCircuitState,
)
from core.predictive_sparse_runtime import PredictiveSparseConfig
from core.online_predictive_model import OnlinePredictiveConfig
from core.adaptive_dynamics import ConductanceSynapseParameters
from core.neuron_dynamics import LIFParameters
from core.sparse_connectivity import SparseConnectivity


@dataclass(frozen=True)
class PendingRecurrentBatch:
    delivery_step: int
    events: SparseConductanceEvents
    presynaptic_spikes: torch.Tensor


@dataclass(frozen=True)
class RecurrentEventQueueState:
    pending: tuple[PendingRecurrentBatch, ...] = ()
    last_popped_step: int = -1

    def to_sections(self) -> dict[str, Any]:
        return {
            "recurrent_event_queue": {
                "last_popped_step": self.last_popped_step,
                "pending": [
                    {
                        "delivery_step": item.delivery_step,
                        "batch_indices": item.events.batch_indices,
                        "post_indices": item.events.post_indices,
                        "weights_nS": item.events.weights_nS,
                        "is_inhibitory": item.events.is_inhibitory,
                        "batch_size": item.events.batch_size,
                        "n_post": item.events.n_post,
                        "presynaptic_spikes": item.presynaptic_spikes,
                    }
                    for item in self.pending
                ],
            }
        }

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        batch_size: int,
        n_post: int,
        device: torch.device,
        dtype: torch.dtype,
        logical_step: int,
    ) -> "RecurrentEventQueueState":
        try:
            values = sections["recurrent_event_queue"]
            last_popped = values["last_popped_step"]
            if isinstance(last_popped, bool) or not isinstance(last_popped, int):
                raise ValueError("queue last_popped_step must be an integer")
            if last_popped != logical_step:
                raise ValueError("queue and circuit logical steps must match")
            pending_items = []
            previous_delivery = last_popped
            for item in values["pending"]:
                delivery = item["delivery_step"]
                if isinstance(delivery, bool) or not isinstance(delivery, int) or delivery <= last_popped:
                    raise ValueError("pending delivery steps must be after the checkpoint step")
                if delivery < previous_delivery:
                    raise ValueError("pending deliveries must be ordered")
                previous_delivery = delivery
                batch_indices = item["batch_indices"].to(device=device, dtype=torch.int64).contiguous().clone()
                post_indices = item["post_indices"].to(device=device, dtype=torch.int64).contiguous().clone()
                weights = item["weights_nS"].to(device=device, dtype=dtype).contiguous().clone()
                inhibitory = item["is_inhibitory"].to(device=device, dtype=torch.bool).contiguous().clone()
                pre_spikes = item["presynaptic_spikes"].to(device=device, dtype=torch.int64).contiguous().clone()
                if item["batch_size"] != batch_size or item["n_post"] != n_post:
                    raise ValueError("pending event dimensions do not match recurrent population")
                events = SparseConductanceEvents(
                    batch_indices, post_indices, weights, inhibitory, batch_size, n_post
                )
                if pre_spikes.ndim != 2 or pre_spikes.shape[1] != 2:
                    raise ValueError("pending presynaptic spikes must have shape [event, 2]")
                if pre_spikes.numel() and (
                    torch.any(pre_spikes[:, 0] < 0) or torch.any(pre_spikes[:, 0] >= batch_size)
                    or torch.any(pre_spikes[:, 1] < 0) or torch.any(pre_spikes[:, 1] >= n_post)
                ):
                    raise ValueError("pending presynaptic spike index is out of range")
                pending_items.append(PendingRecurrentBatch(delivery, events, pre_spikes))
            return cls(tuple(pending_items), last_popped)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid recurrent event queue state") from exc


class RecurrentEventQueue:
    """Immutable-state queue with deterministic integer-step delivery."""

    @staticmethod
    def pop_due(
        state: RecurrentEventQueueState, *, step: int
    ) -> tuple[RecurrentEventQueueState, tuple[PendingRecurrentBatch, ...]]:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if step <= state.last_popped_step:
            raise ValueError("queue steps must be popped in strictly increasing order")
        overdue = [item.delivery_step for item in state.pending if item.delivery_step < step]
        if overdue:
            raise ValueError(f"undelivered recurrent events exist for step {min(overdue)}")
        due = tuple(item for item in state.pending if item.delivery_step == step)
        remaining = tuple(item for item in state.pending if item.delivery_step != step)
        return RecurrentEventQueueState(remaining, step), due

    @staticmethod
    def schedule(
        state: RecurrentEventQueueState,
        events: SparseConductanceEvents,
        presynaptic_spikes: torch.Tensor,
        *,
        current_step: int,
        delay_steps: int,
    ) -> RecurrentEventQueueState:
        if isinstance(current_step, bool) or not isinstance(current_step, int) or current_step < 0:
            raise ValueError("current_step must be a non-negative integer")
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 1:
            raise ValueError("delay_steps must be a positive integer")
        if current_step != state.last_popped_step:
            raise ValueError("events can only be scheduled after popping the current step")
        if presynaptic_spikes.ndim != 2 or presynaptic_spikes.shape[1] != 2:
            raise ValueError("presynaptic_spikes must have shape [event, 2]")
        if presynaptic_spikes.dtype != torch.int64 or presynaptic_spikes.device != events.device:
            raise ValueError("presynaptic spikes must be int64 on the event device")
        if events.event_count == 0:
            return state
        item = PendingRecurrentBatch(
            current_step + delay_steps,
            events,
            presynaptic_spikes.detach().clone().contiguous(),
        )
        pending = tuple(sorted(state.pending + (item,), key=lambda value: value.delivery_step))
        return RecurrentEventQueueState(pending, state.last_popped_step)

    @property
    def pending_event_batches(self) -> int:
        return 0


@dataclass
class RecurrentPredictiveConductanceState:
    sensory: PredictiveConductanceCircuitState
    recurrent_plasticity: EventDrivenConductancePlasticityState
    queue: RecurrentEventQueueState
    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> dict[str, Any]:
        sections = self.sensory.to_sections()
        recurrent_plasticity = self.recurrent_plasticity.to_sections()
        sections["recurrent_event_driven_conductance_plasticity"] = (
            recurrent_plasticity["event_driven_conductance_plasticity"]
        )
        sections.update(self.queue.to_sections())
        sections["recurrent_predictive_conductance_circuit"] = {
            "logical_step": self.logical_step,
            "config_fingerprint": self.config_fingerprint,
        }
        return sections


@dataclass(frozen=True)
class RecurrentPredictiveConductanceResult:
    prediction: Any
    routing: Any
    neural: ConductanceEventStep
    sensory_plasticity: EventDrivenConductancePlasticityResult
    recurrent_plasticity: EventDrivenConductancePlasticityResult
    delivered_recurrent_spikes: torch.Tensor
    scheduled_recurrent_event_count: int


class RecurrentPredictiveConductanceCircuit:
    """Predictive sensory circuit with delayed recurrent spike feedback."""

    def __init__(
        self,
        sensory_connectivity: SparseConnectivity,
        recurrent_connectivity: SparseConnectivity,
        *,
        recurrent_delay_steps: int = 1,
        predictor_config: OnlinePredictiveConfig | None = None,
        routing_config: PredictiveSparseConfig | None = None,
        lif_parameters: LIFParameters | None = None,
        synapse_parameters: ConductanceSynapseParameters | None = None,
        sensory_plasticity_parameters: ThreeFactorSTDPParameters | None = None,
        recurrent_plasticity_parameters: ThreeFactorSTDPParameters | None = None,
        conductance_cutoff_nS: float = 1e-3,
        assumed_max_abs_driving_force_mV: float = 150.0,
    ) -> None:
        if isinstance(recurrent_delay_steps, bool) or not isinstance(recurrent_delay_steps, int) or recurrent_delay_steps < 1:
            raise ValueError("recurrent_delay_steps must be a positive integer")
        if not isinstance(recurrent_connectivity, SparseConnectivity):
            raise TypeError("recurrent_connectivity must be SparseConnectivity")
        population_size = sensory_connectivity.n_post
        if recurrent_connectivity.n_pre != population_size or recurrent_connectivity.n_post != population_size:
            raise ValueError("recurrent connectivity must be square and match sensory output population")
        if recurrent_connectivity.device != sensory_connectivity.device or recurrent_connectivity.dtype != sensory_connectivity.dtype:
            raise ValueError("sensory and recurrent connectivity must share device and dtype")

        self.sensory = PredictiveConductanceCircuit(
            sensory_connectivity,
            predictor_config=predictor_config,
            routing_config=routing_config,
            lif_parameters=lif_parameters,
            synapse_parameters=synapse_parameters,
            plasticity_parameters=sensory_plasticity_parameters,
            conductance_cutoff_nS=conductance_cutoff_nS,
            assumed_max_abs_driving_force_mV=assumed_max_abs_driving_force_mV,
        )
        self.recurrent_connectivity = recurrent_connectivity
        self.recurrent_projector = ActiveEventProjector(recurrent_connectivity)
        self.recurrent_plasticity = EventDrivenConductancePlasticity(
            recurrent_connectivity, recurrent_plasticity_parameters
        )
        self.recurrent_delay_steps = recurrent_delay_steps
        payload = {
            "model": "recurrent-predictive-conductance-circuit-v1",
            "sensory": self.sensory.config_fingerprint,
            "recurrent_plasticity": self.recurrent_plasticity.config_fingerprint,
            "recurrent_delay_steps": recurrent_delay_steps,
        }
        self.config_fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    def initial_state(self, batch_size: int) -> RecurrentPredictiveConductanceState:
        graph = self.recurrent_connectivity
        return RecurrentPredictiveConductanceState(
            sensory=self.sensory.initial_state(batch_size),
            recurrent_plasticity=self.recurrent_plasticity.initial_state(batch_size),
            queue=RecurrentEventQueueState(),
            logical_step=-1,
            config_fingerprint=self.config_fingerprint,
        )

    def restore_state(
        self, sections: Mapping[str, Any]
    ) -> RecurrentPredictiveConductanceState:
        try:
            metadata = sections["recurrent_predictive_conductance_circuit"]
            logical_step = metadata["logical_step"]
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < -1:
                raise ValueError("logical_step must be an integer >= -1")
            if metadata["config_fingerprint"] != self.config_fingerprint:
                raise ValueError("recurrent circuit checkpoint configuration does not match")
            sensory = self.sensory.restore_state(sections)
            recurrent_sections = dict(sections)
            recurrent_sections["event_driven_conductance_plasticity"] = sections[
                "recurrent_event_driven_conductance_plasticity"
            ]
            graph = self.recurrent_connectivity
            recurrent_plasticity = EventDrivenConductancePlasticityState.from_sections(
                recurrent_sections,
                expected_config_fingerprint=self.recurrent_plasticity.config_fingerprint,
                device=graph.device,
                dtype=graph.dtype,
            )
            queue = RecurrentEventQueueState.from_sections(
                sections,
                batch_size=sensory.conductance.voltage_mV.shape[0],
                n_post=graph.n_post,
                device=graph.device,
                dtype=graph.dtype,
                logical_step=logical_step,
            )
            if sensory.logical_step != logical_step or recurrent_plasticity.logical_step != logical_step:
                raise ValueError("component logical steps do not match recurrent circuit checkpoint")
            return RecurrentPredictiveConductanceState(
                sensory, recurrent_plasticity, queue, logical_step, self.config_fingerprint
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("recurrent circuit checkpoint is missing required state") from exc

    def step(
        self,
        actual_features: torch.Tensor,
        state: RecurrentPredictiveConductanceState,
        *,
        step_index: int,
        dt_ms: float,
        salience: torch.Tensor | None = None,
        mandatory_mask: torch.Tensor | None = None,
        sensory_modulator: float | torch.Tensor = 0.0,
        recurrent_modulator: float | torch.Tensor = 0.0,
    ) -> tuple[RecurrentPredictiveConductanceState, RecurrentPredictiveConductanceResult]:
        if not isinstance(state, RecurrentPredictiveConductanceState):
            raise TypeError("state must be RecurrentPredictiveConductanceState")
        if state.config_fingerprint != self.config_fingerprint:
            raise PredictiveConductanceCircuitError("recurrent circuit state configuration does not match")
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index != state.logical_step + 1:
            raise PredictiveConductanceCircuitError("step_index must be the next consecutive logical step")
        base_state = state.sensory
        graph = self.sensory.connectivity
        if actual_features.device != graph.device or actual_features.dtype != graph.dtype:
            raise ValueError("input features must match sensory connectivity device and dtype")
        if actual_features.ndim != 2 or actual_features.shape[1] != graph.n_pre:
            raise ValueError("actual_features must have shape [batch, sensory input feature]")
        if actual_features.shape[0] != base_state.predictor.previous_values.shape[0]:
            raise ValueError("input batch size does not match circuit state")
        if not torch.isfinite(actual_features).all():
            raise ValueError("actual_features must be finite")

        next_predictor, prediction = self.sensory.predictor.step(
            actual_features, base_state.predictor, step_index=step_index
        )
        combined_mandatory = prediction.warmup_mask
        if mandatory_mask is not None:
            if mandatory_mask.shape != actual_features.shape or mandatory_mask.device != graph.device or mandatory_mask.dtype != torch.bool:
                raise ValueError("mandatory_mask must be bool and match input feature shape/device")
            combined_mandatory = combined_mandatory | mandatory_mask
        next_router, routing = self.sensory.router.step(
            actual_features, prediction.predicted, base_state.router,
            step_index=step_index, uncertainty=prediction.uncertainty,
            salience=salience, mandatory_mask=combined_mandatory,
        )
        sensory_events = self.sensory.projector.project(
            routing.active_indices,
            batch_size=actual_features.shape[0],
            weights_nS=base_state.plasticity.weights_nS,
        )

        next_queue, due_batches = RecurrentEventQueue.pop_due(state.queue, step=step_index)
        due_events = tuple(item.events for item in due_batches)
        conductance_events = (sensory_events,) + due_events
        next_conductance, neural = self.sensory.conductance.step(
            conductance_events, base_state.conductance,
            step_index=step_index, dt_ms=float(dt_ms),
        )
        post_spikes = neural.event_indices[neural.spikes]
        sensory_plasticity = self.sensory.plasticity.step(
            routing.active_indices, post_spikes, base_state.plasticity,
            step_index=step_index, dt_ms=float(dt_ms),
            modulator=sensory_modulator,
        )

        delivered_pre = (
            torch.cat([item.presynaptic_spikes for item in due_batches], dim=0)
            if due_batches else torch.empty((0, 2), device=graph.device, dtype=torch.int64)
        )
        recurrent_plasticity = self.recurrent_plasticity.step(
            delivered_pre, post_spikes, state.recurrent_plasticity,
            step_index=step_index, dt_ms=float(dt_ms),
            modulator=recurrent_modulator,
        )

        recurrent_events = self.recurrent_projector.project(
            post_spikes,
            batch_size=actual_features.shape[0],
            weights_nS=recurrent_plasticity.state.weights_nS,
        )
        next_queue = RecurrentEventQueue.schedule(
            next_queue, recurrent_events, post_spikes,
            current_step=step_index, delay_steps=self.recurrent_delay_steps,
        )
        next_sensory = PredictiveConductanceCircuitState(
            next_predictor, next_router, next_conductance,
            sensory_plasticity.state, step_index, base_state.config_fingerprint,
        )
        next_state = RecurrentPredictiveConductanceState(
            next_sensory, recurrent_plasticity.state, next_queue,
            step_index, self.config_fingerprint,
        )
        return next_state, RecurrentPredictiveConductanceResult(
            prediction, routing, neural, sensory_plasticity,
            recurrent_plasticity, delivered_pre, recurrent_events.event_count,
        )
