"""Lazy active-event execution for current-based single-compartment LIF neurons.

Only neurons receiving explicit current events are advanced during step_events().
Inactive neurons are advanced analytically when next touched or when the caller
explicitly materializes the whole population. Skipped steps are defined to have
zero external current and no conductance-based synaptic input.

step_events() mutates its EventDrivenLIFState in place. This avoids hidden
population-wide tensor copies; callers needing a snapshot must clone explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState


@dataclass
class EventDrivenLIFState:
    """Population state with per-neuron lazy-update timestamps.

    The tensors are contiguous dense backing storage, but event steps update
    selected entries in place. The state is mutable and must not be shared by
    concurrent simulation workers without external synchronization.
    """

    voltage_mV: torch.Tensor
    refractory_remaining_ms: torch.Tensor
    last_updated_step: torch.Tensor
    current_step: int = -1
    dt_ms: float | None = None


@dataclass(frozen=True)
class EventDrivenLIFStep:
    """Spikes emitted by the explicitly updated neurons in one logical step."""

    event_indices: torch.Tensor
    spikes: torch.Tensor
    current_pA: torch.Tensor


class ActiveEventLIF:
    """Event-driven current-based LIF updater with dense-reference semantics.

    The model matches LIFNeuron.step for neurons that receive events. Between
    events, the external current is assumed to be exactly zero. The zero-input
    membrane evolution is advanced analytically, including discrete refractory
    handling. The model requires resting potential below threshold and
    subthreshold initial voltages so that an inactive neuron cannot emit a
    spontaneous spike during a skipped zero-input interval.

    The simulation time step is fixed for the lifetime of a state. This is
    necessary because lazy advancement collapses a known number of equal-sized
    discrete steps.

    This first implementation intentionally excludes conductance synapses,
    AdEx adaptation, dendrites, and population-wide plasticity. It is an
    inference/runtime primitive, not an autograd-compatible training layer.
    """

    def __init__(self, parameters: LIFParameters | None = None) -> None:
        self.parameters = parameters or LIFParameters()
        if self.parameters.resting_potential_mV >= self.parameters.threshold_potential_mV:
            raise ValueError("resting potential must be below spike threshold")
        self.neuron = LIFNeuron(self.parameters)

    def initial_state(
        self,
        batch_size: int,
        n_neurons: int,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        initial_voltage_mV: float | None = None,
    ) -> EventDrivenLIFState:
        if batch_size < 1 or n_neurons < 1:
            raise ValueError("batch_size and n_neurons must be positive")
        if not dtype.is_floating_point:
            raise TypeError("state dtype must be floating point")
        voltage = (
            self.parameters.resting_potential_mV
            if initial_voltage_mV is None
            else float(initial_voltage_mV)
        )
        if not math.isfinite(voltage) or voltage >= self.parameters.threshold_potential_mV:
            raise ValueError("initial voltage must be finite and below spike threshold")
        shape = (batch_size, n_neurons)
        return EventDrivenLIFState(
            voltage_mV=torch.full(shape, voltage, device=device, dtype=dtype),
            refractory_remaining_ms=torch.zeros(shape, device=device, dtype=dtype),
            last_updated_step=torch.full(shape, -1, device=device, dtype=torch.int64),
            current_step=-1,
            dt_ms=None,
        )

    def _validate_state(self, state: EventDrivenLIFState) -> None:
        """Validate metadata only; never scan the inactive population here."""
        if not isinstance(state, EventDrivenLIFState):
            raise TypeError("state must be an EventDrivenLIFState")
        if state.voltage_mV.ndim != 2 or min(state.voltage_mV.shape) < 1:
            raise ValueError("state tensors must have shape [batch, neurons]")
        shape = state.voltage_mV.shape
        if state.refractory_remaining_ms.shape != shape:
            raise ValueError("refractory state must match voltage shape")
        if state.last_updated_step.shape != shape:
            raise ValueError("last_updated_step must match voltage shape")
        if state.last_updated_step.dtype != torch.int64:
            raise TypeError("last_updated_step must use torch.int64")
        if (
            state.refractory_remaining_ms.device != state.voltage_mV.device
            or state.last_updated_step.device != state.voltage_mV.device
        ):
            raise ValueError("all state tensors must share a device")
        if (
            state.refractory_remaining_ms.dtype != state.voltage_mV.dtype
            or not state.voltage_mV.is_floating_point()
        ):
            raise TypeError("voltage and refractory state must share floating dtype")
        if not (
            state.voltage_mV.is_contiguous()
            and state.refractory_remaining_ms.is_contiguous()
            and state.last_updated_step.is_contiguous()
        ):
            raise ValueError("event-driven state tensors must be contiguous")
        if isinstance(state.current_step, bool) or not isinstance(state.current_step, int):
            raise TypeError("state current_step must be an integer")
        if state.current_step < -1:
            raise ValueError("state current_step cannot be less than -1")
        if state.dt_ms is not None and (
            not math.isfinite(state.dt_ms) or state.dt_ms <= 0
        ):
            raise ValueError("state dt_ms must be finite and positive")

    def _validate_selected_state(
        self,
        voltage: torch.Tensor,
        refractory: torch.Tensor,
        last_step: torch.Tensor,
        *,
        current_step: int,
    ) -> None:
        """Validate only event-addressed neurons, keeping cost O(event count)."""
        if not torch.isfinite(voltage).all():
            raise ValueError("selected voltage state must be finite")
        if torch.any(voltage >= self.parameters.threshold_potential_mV):
            raise ValueError("selected voltage state must be below spike threshold")
        if not torch.isfinite(refractory).all() or torch.any(refractory < 0):
            raise ValueError("selected refractory state must be finite and non-negative")
        if torch.any(last_step < -1):
            raise ValueError("selected neuron last_updated_step cannot be less than -1")
        if torch.any(last_step > current_step):
            raise ValueError("selected neuron was updated beyond the population step")

    @staticmethod
    def _validate_dt(dt_ms: float, state: EventDrivenLIFState) -> None:
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)):
            raise TypeError("dt_ms must be a real number")
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if state.dt_ms is not None and float(dt_ms) != state.dt_ms:
            raise ValueError("dt_ms cannot change during an event-driven state")

    def _advance_zero_current(
        self,
        voltage_mV: torch.Tensor,
        refractory_remaining_ms: torch.Tensor,
        steps: torch.Tensor,
        *,
        dt_ms: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exactly collapse repeated zero-current discrete LIF steps."""
        if steps.dtype not in (torch.int32, torch.int64):
            raise TypeError("steps must be an integer tensor")
        if torch.any(steps < 0):
            raise ValueError("cannot advance a neuron by a negative number of steps")
        p = self.parameters
        elapsed_ms = steps.to(dtype=voltage_mV.dtype) * dt_ms
        # LIFNeuron.step forces reset voltage whenever remaining > dt_ms.
        # If at least one skipped step starts in that condition, the original
        # voltage is discarded before the remaining active membrane interval.
        forced_reset = (steps > 0) & (refractory_remaining_ms > dt_ms)
        base_voltage = torch.where(
            forced_reset,
            voltage_mV.new_full((), p.reset_potential_mV),
            voltage_mV,
        )
        active_ms = torch.clamp(elapsed_ms - refractory_remaining_ms, min=0.0)
        tau_ms = p.capacitance_pF / p.leak_conductance_nS
        decay = torch.exp(-active_ms / tau_ms)
        advanced_voltage = p.resting_potential_mV + (
            base_voltage - p.resting_potential_mV
        ) * decay
        advanced_refractory = torch.clamp(
            refractory_remaining_ms - elapsed_ms, min=0.0
        )
        return advanced_voltage, advanced_refractory

    def step_events(
        self,
        event_indices: torch.Tensor,
        current_pA: torch.Tensor,
        state: EventDrivenLIFState,
        *,
        step_index: int,
        dt_ms: float,
    ) -> tuple[EventDrivenLIFState, EventDrivenLIFStep]:
        """Advance only event-addressed neurons and mutate state in place.

        Duplicate event indices are summed before the LIF update. Omitted
        neurons receive zero external current for this logical step. No full
        population clone or tensor-wide value validation is performed.
        """
        self._validate_state(state)
        self._validate_dt(dt_ms, state)
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise TypeError("step_index must be an integer")
        if step_index < 0 or step_index <= state.current_step:
            raise ValueError("step_index must increase monotonically from zero")
        if event_indices.ndim != 2 or event_indices.shape[1] != 2:
            raise ValueError("event_indices must have shape [event, 2]")
        if event_indices.dtype != torch.int64:
            raise TypeError("event_indices must use torch.int64")
        if event_indices.device != state.voltage_mV.device:
            raise ValueError("event indices and state must share a device")
        if current_pA.ndim != 1 or current_pA.shape[0] != event_indices.shape[0]:
            raise ValueError("current_pA must have shape [event]")
        if (
            current_pA.device != state.voltage_mV.device
            or current_pA.dtype != state.voltage_mV.dtype
        ):
            raise ValueError("event currents must match state device and dtype")
        if not current_pA.is_floating_point():
            raise TypeError("event currents must use a floating-point dtype")
        if not torch.isfinite(current_pA).all():
            raise ValueError("event currents must be finite")

        batch_size, n_neurons = state.voltage_mV.shape
        if event_indices.numel():
            batch_ids = event_indices[:, 0]
            neuron_ids = event_indices[:, 1]
            if (
                torch.any(batch_ids < 0)
                or torch.any(batch_ids >= batch_size)
                or torch.any(neuron_ids < 0)
                or torch.any(neuron_ids >= n_neurons)
            ):
                raise ValueError("event index is outside the population")
            flat_ids = batch_ids * n_neurons + neuron_ids
            unique_ids, inverse = torch.unique(
                flat_ids, sorted=True, return_inverse=True
            )
            aggregated_current = current_pA.new_zeros((unique_ids.numel(),))
            aggregated_current.index_add_(0, inverse, current_pA)

            # view() guarantees that sparse writes target the original
            # contiguous state buffers rather than allocating a reshape copy.
            flat_voltage = state.voltage_mV.view(-1)
            flat_refractory = state.refractory_remaining_ms.view(-1)
            flat_last = state.last_updated_step.view(-1)
            selected_voltage = flat_voltage.index_select(0, unique_ids)
            selected_refractory = flat_refractory.index_select(0, unique_ids)
            selected_last = flat_last.index_select(0, unique_ids)
            self._validate_selected_state(
                selected_voltage,
                selected_refractory,
                selected_last,
                current_step=state.current_step,
            )
            skipped_steps = step_index - selected_last - 1
            if torch.any(skipped_steps < 0):
                raise ValueError("an event neuron was already updated at this step")

            event_voltage, event_refractory = self._advance_zero_current(
                selected_voltage,
                selected_refractory,
                skipped_steps,
                dt_ms=dt_ms,
            )
            event_state = LIFState(event_voltage, event_refractory)
            next_event_state, spikes = self.neuron.step(
                aggregated_current, event_state, dt_ms=dt_ms
            )

            # In-place indexed writes touch only event-addressed state entries.
            flat_voltage.index_copy_(0, unique_ids, next_event_state.voltage_mV)
            flat_refractory.index_copy_(
                0, unique_ids, next_event_state.refractory_remaining_ms
            )
            flat_last.index_fill_(0, unique_ids, step_index)
            emitted_indices = torch.stack(
                (
                    torch.div(unique_ids, n_neurons, rounding_mode="floor"),
                    unique_ids.remainder(n_neurons),
                ),
                dim=1,
            )
            result = EventDrivenLIFStep(
                emitted_indices, spikes, aggregated_current
            )
        else:
            result = EventDrivenLIFStep(
                event_indices,
                torch.empty((0,), device=event_indices.device, dtype=torch.bool),
                current_pA,
            )

        state.current_step = step_index
        state.dt_ms = float(dt_ms)
        return state, result

    def materialize(
        self,
        state: EventDrivenLIFState,
        *,
        through_step: int,
        dt_ms: float,
    ) -> EventDrivenLIFState:
        """Advance every neuron through_step using zero current where inactive.

        This operation intentionally scans the full population and should be
        used only when a dense state snapshot or dense-reference comparison is
        required. It returns a new state and leaves the input state unchanged.
        """
        self._validate_state(state)
        self._validate_dt(dt_ms, state)
        if isinstance(through_step, bool) or not isinstance(through_step, int):
            raise TypeError("through_step must be an integer")
        if through_step < state.current_step:
            raise ValueError("through_step cannot precede current_step")
        steps = through_step - state.last_updated_step
        voltage, refractory = self._advance_zero_current(
            state.voltage_mV,
            state.refractory_remaining_ms,
            steps,
            dt_ms=dt_ms,
        )
        return EventDrivenLIFState(
            voltage,
            refractory,
            torch.full_like(state.last_updated_step, through_step),
            current_step=through_step,
            dt_ms=float(dt_ms),
        )
