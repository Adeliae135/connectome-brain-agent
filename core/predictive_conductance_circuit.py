"""Prediction-error-gated sensory projection into a conductance LIF circuit.

The predictor and routing controller operate on input features. Selected
features are projected through an explicit sparse anatomical graph into a
conductance-based LIF population. Event-local three-factor STDP updates the
input-to-population synapses. This is a sensory-driven circuit adapter; it does
not yet implement recurrent spike re-projection or a learned world model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.adaptive_dynamics import ConductanceSynapseParameters
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.event_driven_conductance import (
    ConductanceEventState,
    ConductanceEventStep,
    EventDrivenConductanceLIF,
)
from core.event_driven_conductance_plasticity import (
    EventDrivenConductancePlasticity,
    EventDrivenConductancePlasticityResult,
    EventDrivenConductancePlasticityState,
)
from core.event_driven_runtime import ActiveEventProjector
from core.neuron_dynamics import LIFParameters
from core.predictive_sparse_runtime import (
    PredictiveSparseConfig,
    PredictiveSparseResult,
    PredictiveSparseRuntime,
    PredictiveSparseState,
)
from core.online_predictive_model import (
    OnlinePrediction,
    OnlinePredictiveConfig,
    OnlinePredictiveModel,
    OnlinePredictiveState,
)
from core.sparse_connectivity import SparseConnectivity


class PredictiveConductanceCircuitError(RuntimeError):
    """Raised when integrated predictive neural execution is inconsistent."""


@dataclass
class PredictiveConductanceCircuitState:
    predictor: OnlinePredictiveState
    router: PredictiveSparseState
    conductance: ConductanceEventState
    plasticity: EventDrivenConductancePlasticityState
    logical_step: int
    config_fingerprint: str

    def to_sections(self) -> dict[str, Any]:
        conductance = self.conductance
        sections: dict[str, Any] = {
            "predictive_conductance_circuit": {
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
            },
            "conductance_event_state": {
                "voltage_mV": conductance.voltage_mV,
                "refractory_remaining_ms": conductance.refractory_remaining_ms,
                "excitatory_nS": conductance.excitatory_nS,
                "inhibitory_nS": conductance.inhibitory_nS,
                "last_updated_step": conductance.last_updated_step,
                "active_indices": conductance.active_indices,
                "passive_voltage_error_bound_mV": conductance.passive_voltage_error_bound_mV,
                "current_step": conductance.current_step,
                "dt_ms": conductance.dt_ms,
            },
        }
        sections.update(self.predictor.to_sections())
        sections.update(self.router.to_sections())
        sections.update(self.plasticity.to_sections())
        return sections


@dataclass(frozen=True)
class PredictiveConductanceCircuitResult:
    prediction: OnlinePrediction
    routing: PredictiveSparseResult
    neural: ConductanceEventStep
    plasticity: EventDrivenConductancePlasticityResult


class PredictiveConductanceCircuit:
    """Run online prediction, sparse feature routing, LIF integration, and STDP."""

    def __init__(
        self,
        connectivity: SparseConnectivity,
        *,
        predictor_config: OnlinePredictiveConfig | None = None,
        routing_config: PredictiveSparseConfig | None = None,
        lif_parameters: LIFParameters | None = None,
        synapse_parameters: ConductanceSynapseParameters | None = None,
        plasticity_parameters: ThreeFactorSTDPParameters | None = None,
        conductance_cutoff_nS: float = 1e-3,
        assumed_max_abs_driving_force_mV: float = 150.0,
    ) -> None:
        if not isinstance(connectivity, SparseConnectivity):
            raise TypeError("connectivity must be SparseConnectivity")
        self.connectivity = connectivity
        self.predictor = OnlinePredictiveModel(predictor_config)
        self.router = PredictiveSparseRuntime(routing_config)
        self.projector = ActiveEventProjector(connectivity)
        self.conductance = EventDrivenConductanceLIF(
            lif_parameters,
            synapse_parameters,
            conductance_cutoff_nS=conductance_cutoff_nS,
            assumed_max_abs_driving_force_mV=assumed_max_abs_driving_force_mV,
        )
        self.plasticity = EventDrivenConductancePlasticity(
            connectivity, plasticity_parameters
        )
        config = {
            "model": "predictive-conductance-circuit-v1",
            "predictor": self.predictor.config_fingerprint,
            "router": self.router.config_fingerprint,
            "plasticity": self.plasticity.config_fingerprint,
            "lif": asdict(self.conductance.lif_parameters),
            "synapse": asdict(self.conductance.synapse_parameters),
            "conductance_cutoff_nS": self.conductance.conductance_cutoff_nS,
            "assumed_max_abs_driving_force_mV": self.conductance.assumed_max_abs_driving_force_mV,
        }
        digest = hashlib.sha256(
            json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        )
        for tensor in (
            connectivity.pre_indices, connectivity.post_indices,
            connectivity.is_inhibitory,
        ):
            canonical = tensor.detach().to("cpu").contiguous()
            digest.update(str(canonical.dtype).encode("ascii"))
            digest.update(canonical.numpy().tobytes())
        self.config_fingerprint = digest.hexdigest()

    def initial_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> PredictiveConductanceCircuitState:
        graph = self.connectivity
        dtype = graph.dtype if dtype is None else dtype
        if dtype != graph.dtype:
            raise ValueError("circuit state dtype must match connectivity dtype")
        return PredictiveConductanceCircuitState(
            predictor=self.predictor.initial_state(
                batch_size, graph.n_pre, device=graph.device, dtype=dtype
            ),
            router=self.router.initial_state(
                batch_size, graph.n_pre, device=graph.device, dtype=dtype
            ),
            conductance=self.conductance.initial_state(
                batch_size, graph.n_post, device=graph.device, dtype=dtype
            ),
            plasticity=self.plasticity.initial_state(batch_size, dtype=dtype),
            logical_step=-1,
            config_fingerprint=self.config_fingerprint,
        )

    def restore_state(
        self,
        sections: Mapping[str, Any],
        *,
        dtype: torch.dtype | None = None,
    ) -> PredictiveConductanceCircuitState:
        graph = self.connectivity
        dtype = graph.dtype if dtype is None else dtype
        if dtype != graph.dtype:
            raise ValueError("restored circuit dtype must match connectivity dtype")
        try:
            metadata = sections["predictive_conductance_circuit"]
            logical_step = metadata["logical_step"]
            fingerprint = metadata["config_fingerprint"]
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < -1:
                raise ValueError("circuit logical_step must be an integer >= -1")
            if fingerprint != self.config_fingerprint:
                raise ValueError("circuit checkpoint configuration does not match")
            predictor = OnlinePredictiveState.from_sections(
                sections,
                expected_config_fingerprint=self.predictor.config_fingerprint,
                device=graph.device,
                dtype=dtype,
            )
            router = PredictiveSparseState.from_sections(
                sections,
                expected_config_fingerprint=self.router.config_fingerprint,
                device=graph.device,
                dtype=dtype,
            )
            plasticity = EventDrivenConductancePlasticityState.from_sections(
                sections,
                expected_config_fingerprint=self.plasticity.config_fingerprint,
                device=graph.device,
                dtype=dtype,
            )
            values = sections["conductance_event_state"]
            conductance = ConductanceEventState(
                voltage_mV=values["voltage_mV"].to(device=graph.device, dtype=dtype).contiguous(),
                refractory_remaining_ms=values["refractory_remaining_ms"].to(device=graph.device, dtype=dtype).contiguous(),
                excitatory_nS=values["excitatory_nS"].to(device=graph.device, dtype=dtype).contiguous(),
                inhibitory_nS=values["inhibitory_nS"].to(device=graph.device, dtype=dtype).contiguous(),
                last_updated_step=values["last_updated_step"].to(device=graph.device, dtype=torch.int64).contiguous(),
                active_indices=values["active_indices"].to(device=graph.device, dtype=torch.int64).contiguous(),
                passive_voltage_error_bound_mV=values["passive_voltage_error_bound_mV"].to(device=graph.device, dtype=dtype).contiguous(),
                current_step=values["current_step"],
                dt_ms=values["dt_ms"],
            )
            if any(
                component_step != logical_step
                for component_step in (
                    predictor.logical_step, router.logical_step,
                    conductance.current_step, plasticity.logical_step,
                )
            ):
                raise ValueError("component logical steps do not match circuit checkpoint")
            self.conductance._validate_state(conductance)
            return PredictiveConductanceCircuitState(
                predictor, router, conductance, plasticity,
                logical_step, fingerprint,
            )
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("circuit checkpoint is missing required state") from exc

    def step(
        self,
        actual_features: torch.Tensor,
        state: PredictiveConductanceCircuitState,
        *,
        step_index: int,
        dt_ms: float,
        salience: torch.Tensor | None = None,
        mandatory_mask: torch.Tensor | None = None,
        modulator: float | torch.Tensor = 0.0,
    ) -> tuple[PredictiveConductanceCircuitState, PredictiveConductanceCircuitResult]:
        graph = self.connectivity
        if not isinstance(actual_features, torch.Tensor) or actual_features.ndim != 2:
            raise ValueError("actual_features must have shape [batch, input_feature]")
        if actual_features.shape[1] != graph.n_pre:
            raise ValueError("input feature count must match connectivity.n_pre")
        if actual_features.device != graph.device or actual_features.dtype != graph.dtype:
            raise ValueError("input features must match connectivity device and dtype")
        if not torch.isfinite(actual_features).all():
            raise ValueError("input features must be finite")
        if isinstance(state, not_type := type(None)):
            raise TypeError("state must be PredictiveConductanceCircuitState")
        if not isinstance(state, PredictiveConductanceCircuitState):
            raise TypeError("state must be PredictiveConductanceCircuitState")
        if state.config_fingerprint != self.config_fingerprint:
            raise PredictiveConductanceCircuitError("circuit state configuration does not match")
        if step_index != state.logical_step + 1:
            raise PredictiveConductanceCircuitError("step_index must be the next consecutive circuit step")
        if actual_features.shape[0] != state.predictor.previous_values.shape[0]:
            raise PredictiveConductanceCircuitError("input batch size does not match circuit state")
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)) or not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")

        next_predictor, prediction = self.predictor.step(
            actual_features, state.predictor, step_index=step_index
        )
        combined_mandatory = prediction.warmup_mask
        if mandatory_mask is not None:
            if mandatory_mask.shape != actual_features.shape or mandatory_mask.device != graph.device:
                raise ValueError("mandatory_mask must match input feature shape and device")
            if mandatory_mask.dtype != torch.bool:
                raise TypeError("mandatory_mask must use torch.bool")
            combined_mandatory = combined_mandatory | mandatory_mask

        next_router, routing = self.router.step(
            actual_features,
            prediction.predicted,
            state.router,
            step_index=step_index,
            uncertainty=prediction.uncertainty,
            salience=salience,
            mandatory_mask=combined_mandatory,
        )
        events = self.projector.project(
            routing.active_indices,
            batch_size=actual_features.shape[0],
            weights_nS=state.plasticity.weights_nS,
        )
        next_conductance, neural = self.conductance.step(
            events, state.conductance, step_index=step_index, dt_ms=float(dt_ms)
        )
        post_spikes = neural.event_indices[neural.spikes]
        plasticity = self.plasticity.step(
            routing.active_indices,
            post_spikes,
            state.plasticity,
            step_index=step_index,
            dt_ms=float(dt_ms),
            modulator=modulator,
        )
        next_state = PredictiveConductanceCircuitState(
            predictor=next_predictor,
            router=next_router,
            conductance=next_conductance,
            plasticity=plasticity.state,
            logical_step=step_index,
            config_fingerprint=self.config_fingerprint,
        )
        return next_state, PredictiveConductanceCircuitResult(
            prediction, routing, neural, plasticity
        )
