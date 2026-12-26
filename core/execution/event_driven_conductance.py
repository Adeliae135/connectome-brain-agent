"""Sparse active-set LIF integration with decaying excitatory/inhibitory conductances.

Units: voltage=mV, conductance=nS, current=pA, capacitance=pF, time=ms.
This is a correctness-first point-neuron runtime. It is not a complete
continuous-time event simulator or a biologically calibrated cell model.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from core.adaptive_dynamics import ConductanceSynapseParameters
from core.event_driven_runtime import SparseConductanceEvents
from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState


@dataclass
class ConductanceEventState:
    """Dense backing state with a compact sorted list of currently active neurons.

    Inactive neurons have zero stored conductance. Their passive membrane and
    refractory state is advanced lazily when a later event reactivates them.
    Event steps mutate this state in place; do not share it concurrently.
    """

    voltage_mV: torch.Tensor
    refractory_remaining_ms: torch.Tensor
    excitatory_nS: torch.Tensor
    inhibitory_nS: torch.Tensor
    last_updated_step: torch.Tensor
    active_indices: torch.Tensor
    passive_voltage_error_bound_mV: torch.Tensor
    current_step: int = -1
    dt_ms: float | None = None


@dataclass(frozen=True)
class ConductanceEventStep:
    """Sparse outputs for all neurons integrated during one logical step."""

    event_indices: torch.Tensor
    spikes: torch.Tensor
    synaptic_current_pA: torch.Tensor
    excitatory_current_pA: torch.Tensor
    inhibitory_current_pA: torch.Tensor
    active_indices: torch.Tensor


class EventDrivenConductanceLIF:
    """LIF population runtime that integrates only active conductance targets.

    A neuron remains active while either conductance exceeds its cutoff or its
    refractory timer is non-zero. Conductance below the cutoff is truncated;
    the state records a conservative passive-membrane error budget conditional
    on the configured maximum driving-force assumption.

    This first implementation uses fixed discrete time steps for active
    neurons. Inactive neurons are advanced analytically under zero conductance.
    """

    def __init__(
        self,
        lif_parameters: LIFParameters | None = None,
        synapse_parameters: ConductanceSynapseParameters | None = None,
        *,
        conductance_cutoff_nS: float = 1e-3,
        assumed_max_abs_driving_force_mV: float = 150.0,
    ) -> None:
        if not math.isfinite(conductance_cutoff_nS) or conductance_cutoff_nS < 0:
            raise ValueError("conductance_cutoff_nS must be finite and non-negative")
        if (
            not math.isfinite(assumed_max_abs_driving_force_mV)
            or assumed_max_abs_driving_force_mV <= 0
        ):
            raise ValueError("assumed_max_abs_driving_force_mV must be finite and positive")
        self.lif_parameters = lif_parameters or LIFParameters()
        self.synapse_parameters = synapse_parameters or ConductanceSynapseParameters()
        self.conductance_cutoff_nS = float(conductance_cutoff_nS)
        self.assumed_max_abs_driving_force_mV = float(
            assumed_max_abs_driving_force_mV
        )
        self.neuron = LIFNeuron(self.lif_parameters)

    def initial_state(
        self,
        batch_size: int,
        neuron_count: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_voltage_mV: float | None = None,
    ) -> ConductanceEventState:
        if batch_size < 1 or neuron_count < 1:
            raise ValueError("batch_size and neuron_count must be positive")
        if not dtype.is_floating_point:
            raise TypeError("state dtype must be floating point")
        voltage = (
            self.lif_parameters.resting_potential_mV
            if initial_voltage_mV is None
            else float(initial_voltage_mV)
        )
        if (
            not math.isfinite(voltage)
            or voltage >= self.lif_parameters.threshold_potential_mV
        ):
            raise ValueError("initial voltage must be finite and below threshold")
        shape = (batch_size, neuron_count)
        zeros = torch.zeros(shape, device=device, dtype=dtype)
        return ConductanceEventState(
            voltage_mV=torch.full(shape, voltage, device=device, dtype=dtype),
            refractory_remaining_ms=zeros.clone(),
            excitatory_nS=zeros.clone(),
            inhibitory_nS=zeros.clone(),
            last_updated_step=torch.full(
                shape, -1, device=device, dtype=torch.int64
            ),
            active_indices=torch.empty(0, device=device, dtype=torch.int64),
            passive_voltage_error_bound_mV=zeros.clone(),
        )

    def _validate_state(self, state: ConductanceEventState) -> None:
        if not isinstance(state, ConductanceEventState):
            raise TypeError("state must be a ConductanceEventState")
        if state.voltage_mV.ndim != 2 or min(state.voltage_mV.shape) < 1:
            raise ValueError("state tensors must have shape [batch, neuron]")
        shape = state.voltage_mV.shape
        float_tensors = (
            state.voltage_mV,
            state.refractory_remaining_ms,
            state.excitatory_nS,
            state.inhibitory_nS,
            state.passive_voltage_error_bound_mV,
        )
        if any(t.shape != shape for t in float_tensors):
            raise ValueError("all floating state tensors must share [batch, neuron] shape")
        if any(t.device != state.voltage_mV.device for t in float_tensors):
            raise ValueError("all state tensors must share a device")
        if any(t.dtype != state.voltage_mV.dtype for t in float_tensors):
            raise TypeError("all floating state tensors must share a dtype")
        if any(not t.is_floating_point() or not t.is_contiguous() for t in float_tensors):
            raise TypeError("floating state tensors must be contiguous floating tensors")
        if (
            state.last_updated_step.shape != shape
            or state.last_updated_step.dtype != torch.int64
            or state.last_updated_step.device != state.voltage_mV.device
            or not state.last_updated_step.is_contiguous()
        ):
            raise ValueError("last_updated_step must be contiguous int64 state storage")
        if (
            state.active_indices.ndim != 1
            or state.active_indices.dtype != torch.int64
            or state.active_indices.device != state.voltage_mV.device
        ):
            raise ValueError("active_indices must be an int64 vector on the state device")
        if isinstance(state.current_step, bool) or not isinstance(state.current_step, int):
            raise TypeError("current_step must be an integer")
        if state.current_step < -1:
            raise ValueError("current_step cannot be less than -1")
        if state.dt_ms is not None and (
            not math.isfinite(state.dt_ms) or state.dt_ms <= 0
        ):
            raise ValueError("state dt_ms must be finite and positive")

    @staticmethod
    def _advance_zero_conductance(
        voltage_mV: torch.Tensor,
        refractory_remaining_ms: torch.Tensor,
        steps: torch.Tensor,
        *,
        dt_ms: float,
        parameters: LIFParameters,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match repeated LIFNeuron.step calls with zero synaptic current."""
        if steps.dtype not in (torch.int32, torch.int64):
            raise TypeError("steps must be an integer tensor")
        if torch.any(steps < 0):
            raise ValueError("cannot advance a neuron by a negative number of steps")
        elapsed_ms = steps.to(dtype=voltage_mV.dtype) * dt_ms
        forced_reset = (steps > 0) & (refractory_remaining_ms > dt_ms)
        base_voltage = torch.where(
            forced_reset,
            voltage_mV.new_full((), parameters.reset_potential_mV),
            voltage_mV,
        )
        active_ms = torch.clamp(elapsed_ms - refractory_remaining_ms, min=0.0)
        tau_ms = parameters.capacitance_pF / parameters.leak_conductance_nS
        decay = torch.exp(-active_ms / tau_ms)
        advanced_voltage = parameters.resting_potential_mV + (
            base_voltage - parameters.resting_potential_mV
        ) * decay
        advanced_refractory = torch.clamp(
            refractory_remaining_ms - elapsed_ms, min=0.0
        )
        return advanced_voltage, advanced_refractory

    @staticmethod
    def _normalize_events(
        events: SparseConductanceEvents | Sequence[SparseConductanceEvents] | None,
        *,
        batch_size: int,
        neuron_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if events is None:
            return (
                torch.empty(0, device=device, dtype=torch.int64),
                torch.empty(0, device=device, dtype=torch.int64),
                torch.empty(0, device=device, dtype=dtype),
                torch.empty(0, device=device, dtype=torch.bool),
            )
        batches = (events,) if isinstance(events, SparseConductanceEvents) else tuple(events)
        if not batches:
            return EventDrivenConductanceLIF._normalize_events(
                None, batch_size=batch_size, neuron_count=neuron_count,
                device=device, dtype=dtype
            )
        for item in batches:
            if not isinstance(item, SparseConductanceEvents):
                raise TypeError("events must contain SparseConductanceEvents")
            if item.batch_size != batch_size or item.n_post != neuron_count:
                raise ValueError("event dimensions must match the runtime population")
            if item.device != device or item.dtype != dtype:
                raise ValueError("event tensors must match state device and dtype")
        return (
            torch.cat([item.batch_indices for item in batches]),
            torch.cat([item.post_indices for item in batches]),
            torch.cat([item.weights_nS for item in batches]),
            torch.cat([item.is_inhibitory for item in batches]),
        )

    def step(
        self,
        events: SparseConductanceEvents | Sequence[SparseConductanceEvents] | None,
        state: ConductanceEventState,
        *,
        step_index: int,
        dt_ms: float,
    ) -> tuple[ConductanceEventState, ConductanceEventStep]:
        """Integrate one step, updating only prior-active and newly targeted neurons.

        Steps must be consecutive because residual conductances require an
        update at every intervening logical step. Delayed event delivery is
        handled by SparseEventQueue before calling this method.
        """
        self._validate_state(state)
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise TypeError("step_index must be an integer")
        if step_index != state.current_step + 1:
            raise ValueError("step_index must be exactly current_step + 1")
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)):
            raise TypeError("dt_ms must be a real number")
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if state.dt_ms is not None and float(dt_ms) != state.dt_ms:
            raise ValueError("dt_ms cannot change during a conductance event state")

        batch_size, neuron_count = state.voltage_mV.shape
        batch_ids, post_ids, event_weights, inhibitory = self._normalize_events(
            events,
            batch_size=batch_size,
            neuron_count=neuron_count,
            device=state.voltage_mV.device,
            dtype=state.voltage_mV.dtype,
        )
        if event_weights.numel() and (
            not torch.isfinite(event_weights).all() or torch.any(event_weights < 0)
        ):
            raise ValueError("event conductances must be finite and non-negative")

        if state.active_indices.numel() > 1 and torch.any(
            state.active_indices[1:] <= state.active_indices[:-1]
        ):
            raise ValueError("active_indices must be sorted and unique")
        population_size = batch_size * neuron_count
        if state.active_indices.numel() and (
            torch.any(state.active_indices < 0)
            or torch.any(state.active_indices >= population_size)
        ):
            raise ValueError("active index is outside the population")

        if batch_ids.numel():
            event_ids = batch_ids * neuron_count + post_ids
            unique_event_ids, inverse = torch.unique(
                event_ids, sorted=True, return_inverse=True
            )
            exc_increment = event_weights.new_zeros((unique_event_ids.numel(),))
            inh_increment = event_weights.new_zeros((unique_event_ids.numel(),))
            exc_increment.index_add_(
                0, inverse, torch.where(inhibitory, torch.zeros_like(event_weights), event_weights)
            )
            inh_increment.index_add_(
                0, inverse, torch.where(inhibitory, event_weights, torch.zeros_like(event_weights))
            )
            selected_ids = torch.unique(
                torch.cat((state.active_indices, unique_event_ids)), sorted=True
            )
        else:
            unique_event_ids = torch.empty(0, device=state.voltage_mV.device, dtype=torch.int64)
            exc_increment = state.voltage_mV.new_empty((0,))
            inh_increment = state.voltage_mV.new_empty((0,))
            selected_ids = state.active_indices

        if selected_ids.numel() == 0:
            state.current_step = step_index
            state.dt_ms = float(dt_ms)
            empty_ids = torch.empty((0, 2), device=state.voltage_mV.device, dtype=torch.int64)
            empty_bool = torch.empty((0,), device=state.voltage_mV.device, dtype=torch.bool)
            empty_float = state.voltage_mV.new_empty((0,))
            return state, ConductanceEventStep(
                empty_ids, empty_bool, empty_float, empty_float, empty_float,
                state.active_indices,
            )

        flat_voltage = state.voltage_mV.view(-1)
        flat_refractory = state.refractory_remaining_ms.view(-1)
        flat_exc = state.excitatory_nS.view(-1)
        flat_inh = state.inhibitory_nS.view(-1)
        flat_last = state.last_updated_step.view(-1)
        flat_error = state.passive_voltage_error_bound_mV.view(-1)

        voltage = flat_voltage.index_select(0, selected_ids)
        refractory = flat_refractory.index_select(0, selected_ids)
        g_exc_old = flat_exc.index_select(0, selected_ids)
        g_inh_old = flat_inh.index_select(0, selected_ids)
        last_step = flat_last.index_select(0, selected_ids)
        error_bound = flat_error.index_select(0, selected_ids)
        if not torch.isfinite(voltage).all() or torch.any(
            voltage >= self.lif_parameters.threshold_potential_mV
        ):
            raise ValueError("selected voltage state must be finite and subthreshold")
        if (
            not torch.isfinite(refractory).all()
            or torch.any(refractory < 0)
            or not torch.isfinite(g_exc_old).all()
            or torch.any(g_exc_old < 0)
            or not torch.isfinite(g_inh_old).all()
            or torch.any(g_inh_old < 0)
            or not torch.isfinite(error_bound).all()
            or torch.any(error_bound < 0)
        ):
            raise ValueError("selected conductance, refractory, and error states must be finite and non-negative")
        if torch.any(last_step > state.current_step) or torch.any(last_step < -1):
            raise ValueError("selected last_updated_step is inconsistent with current_step")

        skipped_steps = step_index - last_step - 1
        voltage, refractory = self._advance_zero_conductance(
            voltage, refractory, skipped_steps, dt_ms=float(dt_ms),
            parameters=self.lif_parameters,
        )

        if unique_event_ids.numel():
            event_positions = torch.searchsorted(selected_ids, unique_event_ids)
            exc_events = voltage.new_zeros((selected_ids.numel(),))
            inh_events = voltage.new_zeros((selected_ids.numel(),))
            exc_events.index_add_(0, event_positions, exc_increment)
            inh_events.index_add_(0, event_positions, inh_increment)
        else:
            exc_events = torch.zeros_like(voltage)
            inh_events = torch.zeros_like(voltage)

        synapse = self.synapse_parameters
        decay_exc = math.exp(-float(dt_ms) / synapse.excitatory_decay_ms)
        decay_inh = math.exp(-float(dt_ms) / synapse.inhibitory_decay_ms)
        g_exc = g_exc_old * decay_exc + exc_events
        g_inh = g_inh_old * decay_inh + inh_events
        exc_current = g_exc * (synapse.excitatory_reversal_mV - voltage)
        inh_current = g_inh * (synapse.inhibitory_reversal_mV - voltage)
        synaptic_current = exc_current + inh_current
        next_neuron, spikes = self.neuron.step(
            synaptic_current,
            LIFState(voltage, refractory),
            dt_ms=float(dt_ms),
        )

        cutoff = self.conductance_cutoff_nS
        drop_exc = g_exc <= cutoff
        drop_inh = g_inh <= cutoff
        max_drive = self.assumed_max_abs_driving_force_mV
        added_error = (
            torch.where(
                drop_exc,
                g_exc * synapse.excitatory_decay_ms * max_drive
                / self.lif_parameters.capacitance_pF,
                torch.zeros_like(g_exc),
            )
            + torch.where(
                drop_inh,
                g_inh * synapse.inhibitory_decay_ms * max_drive
                / self.lif_parameters.capacitance_pF,
                torch.zeros_like(g_inh),
            )
        )
        next_exc = torch.where(drop_exc, torch.zeros_like(g_exc), g_exc)
        next_inh = torch.where(drop_inh, torch.zeros_like(g_inh), g_inh)
        keep_active = (
            (next_exc > 0)
            | (next_inh > 0)
            | (next_neuron.refractory_remaining_ms > 0)
        )

        flat_voltage.index_copy_(0, selected_ids, next_neuron.voltage_mV)
        flat_refractory.index_copy_(
            0, selected_ids, next_neuron.refractory_remaining_ms
        )
        flat_exc.index_copy_(0, selected_ids, next_exc)
        flat_inh.index_copy_(0, selected_ids, next_inh)
        flat_last.index_fill_(0, selected_ids, step_index)
        flat_error.index_copy_(0, selected_ids, error_bound + added_error)

        state.active_indices = selected_ids[keep_active]
        state.current_step = step_index
        state.dt_ms = float(dt_ms)
        emitted_indices = torch.stack(
            (
                torch.div(selected_ids, neuron_count, rounding_mode="floor"),
                selected_ids.remainder(neuron_count),
            ),
            dim=1,
        )
        return state, ConductanceEventStep(
            emitted_indices,
            spikes,
            synaptic_current,
            exc_current,
            inh_current,
            state.active_indices,
        )

    def materialize(self, state: ConductanceEventState) -> ConductanceEventState:
        """Return a dense snapshot at current_step without mutating the input.

        This intentionally performs O(batch × neuron) work. It is for reference
        comparisons/checkpoints, not part of the sparse event-step path.
        """
        self._validate_state(state)
        if state.current_step < 0:
            return ConductanceEventState(
                state.voltage_mV.clone(),
                state.refractory_remaining_ms.clone(),
                state.excitatory_nS.clone(),
                state.inhibitory_nS.clone(),
                state.last_updated_step.clone(),
                state.active_indices.clone(),
                state.passive_voltage_error_bound_mV.clone(),
                state.current_step,
                state.dt_ms,
            )
        steps = state.current_step - state.last_updated_step
        voltage, refractory = self._advance_zero_conductance(
            state.voltage_mV,
            state.refractory_remaining_ms,
            steps,
            dt_ms=float(state.dt_ms),
            parameters=self.lif_parameters,
        )
        return ConductanceEventState(
            voltage_mV=voltage,
            refractory_remaining_ms=refractory,
            excitatory_nS=state.excitatory_nS.clone(),
            inhibitory_nS=state.inhibitory_nS.clone(),
            last_updated_step=torch.full_like(
                state.last_updated_step, state.current_step
            ),
            active_indices=state.active_indices.clone(),
            passive_voltage_error_bound_mV=state.passive_voltage_error_bound_mV.clone(),
            current_step=state.current_step,
            dt_ms=state.dt_ms,
        )
