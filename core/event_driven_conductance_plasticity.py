"""Sparse event-local three-factor STDP for conductance-driven recurrent networks.

The implementation stores dense backing tensors for portable state/checkpoints,
but each learning step gathers and updates only neurons/edges touched by spikes
plus previously eligible edges when a non-zero modulator is delivered.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.eligibility_traces import ThreeFactorSTDPParameters
from core.sparse_connectivity import SparseConnectivity


@dataclass
class EventDrivenConductancePlasticityState:
    pre_trace: torch.Tensor
    post_trace: torch.Tensor
    pre_trace_last_step: torch.Tensor
    post_trace_last_step: torch.Tensor
    eligibility: torch.Tensor
    eligibility_last_step: torch.Tensor
    weights_nS: torch.Tensor
    active_edge_indices: torch.Tensor
    logical_step: int = -1
    config_fingerprint: str = ""
    dt_ms: float | None = None

    def to_sections(self) -> dict[str, Any]:
        return {
            "event_driven_conductance_plasticity": {
                "pre_trace": self.pre_trace,
                "post_trace": self.post_trace,
                "pre_trace_last_step": self.pre_trace_last_step,
                "post_trace_last_step": self.post_trace_last_step,
                "eligibility": self.eligibility,
                "eligibility_last_step": self.eligibility_last_step,
                "weights_nS": self.weights_nS,
                "active_edge_indices": self.active_edge_indices,
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
                "dt_ms": self.dt_ms,
            }
        }

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        expected_config_fingerprint: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "EventDrivenConductancePlasticityState":
        try:
            values = sections["event_driven_conductance_plasticity"]
            logical_step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            dt_ms = values.get("dt_ms")
            if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < -1:
                raise ValueError("logical_step must be an integer >= -1")
            if fingerprint != expected_config_fingerprint:
                raise ValueError("conductance plasticity checkpoint configuration does not match")
            float_names = ("pre_trace", "post_trace", "eligibility", "weights_nS")
            int_names = (
                "pre_trace_last_step", "post_trace_last_step",
                "eligibility_last_step", "active_edge_indices",
            )
            restored = {
                name: values[name].to(device=device, dtype=dtype).contiguous().clone()
                for name in float_names
            }
            restored.update({
                name: values[name].to(device=device, dtype=torch.int64).contiguous().clone()
                for name in int_names
            })
            if any(not torch.isfinite(t).all() for t in restored.values() if t.is_floating_point()):
                raise ValueError("checkpoint plasticity tensors must be finite")
            if dt_ms is not None and (not math.isfinite(dt_ms) or dt_ms <= 0):
                raise ValueError("checkpoint dt_ms must be finite and positive")
            state = cls(**restored, logical_step=logical_step, config_fingerprint=fingerprint, dt_ms=dt_ms)
            return state
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("checkpoint is missing valid event-driven conductance plasticity state") from exc


@dataclass(frozen=True)
class EventDrivenConductancePlasticityResult:
    state: EventDrivenConductancePlasticityState
    delta_weights_nS: torch.Tensor
    touched_edge_indices: torch.Tensor
    active_edge_indices: torch.Tensor


class EventDrivenConductancePlasticity:
    """Event-local pair-STDP eligibility with an explicit third-factor signal.

    Edge weights are absolute conductance magnitudes in nS. Excitatory/inhibitory
    polarity remains anatomical metadata on SparseConnectivity and is not learned
    by this rule. The supplied modulator is not inferred to be dopamine or reward.
    """

    def __init__(
        self,
        connectivity: SparseConnectivity,
        parameters: ThreeFactorSTDPParameters | None = None,
    ) -> None:
        self.connectivity = connectivity
        self.config = parameters or ThreeFactorSTDPParameters()
        graph = connectivity
        self._out_order = torch.argsort(graph.pre_indices, stable=True)
        self._in_order = torch.argsort(graph.post_indices, stable=True)
        out_counts = torch.bincount(graph.pre_indices, minlength=graph.n_pre)
        in_counts = torch.bincount(graph.post_indices, minlength=graph.n_post)
        self._out_ptr = torch.cat((
            torch.zeros(1, device=graph.device, dtype=torch.int64),
            out_counts.cumsum(0),
        ))
        self._in_ptr = torch.cat((
            torch.zeros(1, device=graph.device, dtype=torch.int64),
            in_counts.cumsum(0),
        ))
        payload = {
            "model": "event-driven-conductance-three-factor-stdp-v1",
            "parameters": asdict(self.config),
            "n_pre": graph.n_pre,
            "n_post": graph.n_post,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        )
        for tensor in (graph.pre_indices, graph.post_indices, graph.is_inhibitory):
            canonical = tensor.detach().to("cpu").contiguous()
            digest.update(str(canonical.dtype).encode("ascii"))
            digest.update(canonical.numpy().tobytes())
        self.config_fingerprint = digest.hexdigest()

    def initial_state(
        self,
        batch_size: int,
        *,
        dtype: torch.dtype | None = None,
        initial_weights_nS: torch.Tensor | None = None,
    ) -> EventDrivenConductancePlasticityState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        graph = self.connectivity
        dtype = graph.dtype if dtype is None else dtype
        if not dtype.is_floating_point:
            raise TypeError("plasticity dtype must be floating point")
        if initial_weights_nS is None:
            base = graph.weights_nS.to(dtype=dtype)
            weights = base.unsqueeze(0).expand(batch_size, -1).clone()
            weights.clamp_(self.config.weight_min, self.config.weight_max)
        else:
            if initial_weights_nS.ndim == 1:
                initial_weights_nS = initial_weights_nS.unsqueeze(0).expand(batch_size, -1)
            if initial_weights_nS.shape != (batch_size, graph.edge_count):
                raise ValueError("initial_weights_nS must have shape [edge] or [batch, edge]")
            if initial_weights_nS.device != graph.device or initial_weights_nS.dtype != dtype:
                raise ValueError("initial weights must match graph device and plasticity dtype")
            if not torch.isfinite(initial_weights_nS).all():
                raise ValueError("initial weights must be finite")
            weights = initial_weights_nS.clamp(
                self.config.weight_min, self.config.weight_max
            ).clone()
        return EventDrivenConductancePlasticityState(
            pre_trace=torch.zeros((batch_size, graph.n_pre), device=graph.device, dtype=dtype),
            post_trace=torch.zeros((batch_size, graph.n_post), device=graph.device, dtype=dtype),
            pre_trace_last_step=torch.full((batch_size, graph.n_pre), -1, device=graph.device, dtype=torch.int64),
            post_trace_last_step=torch.full((batch_size, graph.n_post), -1, device=graph.device, dtype=torch.int64),
            eligibility=torch.zeros((batch_size, graph.edge_count), device=graph.device, dtype=dtype),
            eligibility_last_step=torch.full((batch_size, graph.edge_count), -1, device=graph.device, dtype=torch.int64),
            weights_nS=weights,
            active_edge_indices=torch.empty(0, device=graph.device, dtype=torch.int64),
            config_fingerprint=self.config_fingerprint,
            dt_ms=None,
        )

    def _gather_edge_ids(
        self,
        event_indices: torch.Tensor,
        *,
        row_ptr: torch.Tensor,
        edge_order: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if event_indices.numel() == 0:
            return torch.empty(0, device=self.connectivity.device, dtype=torch.int64)
        batch_ids, neuron_ids = event_indices[:, 0], event_indices[:, 1]
        if event_indices.dtype != torch.int64 or event_indices.ndim != 2 or event_indices.shape[1] != 2:
            raise ValueError("spike event indices must have shape [event, 2] and int64 dtype")
        if event_indices.device != self.connectivity.device:
            raise ValueError("spike events and connectivity must share a device")
        neuron_count = self.connectivity.n_pre if row_ptr is self._out_ptr else self.connectivity.n_post
        if torch.any(batch_ids < 0) or torch.any(batch_ids >= batch_size):
            raise ValueError("spike event batch index is outside batch")
        if torch.any(neuron_ids < 0) or torch.any(neuron_ids >= neuron_count):
            raise ValueError("spike event neuron index is outside population")
        counts = row_ptr[neuron_ids + 1] - row_ptr[neuron_ids]
        edge_count = int(counts.sum().item())
        if edge_count == 0:
            return torch.empty(0, device=self.connectivity.device, dtype=torch.int64)
        owners = torch.repeat_interleave(
            torch.arange(neuron_ids.numel(), device=self.connectivity.device, dtype=torch.int64),
            counts,
        )
        starts = counts.cumsum(0) - counts
        offsets = torch.arange(edge_count, device=self.connectivity.device, dtype=torch.int64) - torch.repeat_interleave(starts, counts)
        edge_ids = edge_order[row_ptr[neuron_ids[owners]] + offsets]
        return batch_ids[owners] * self.connectivity.edge_count + edge_ids

    def step(
        self,
        pre_spike_indices: torch.Tensor,
        post_spike_indices: torch.Tensor,
        state: EventDrivenConductancePlasticityState,
        *,
        step_index: int,
        dt_ms: float,
        modulator: float | torch.Tensor = 0.0,
    ) -> EventDrivenConductancePlasticityResult:
        graph = self.connectivity
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index != state.logical_step + 1:
            raise ValueError("step_index must be the next consecutive logical step")
        if isinstance(dt_ms, bool) or not isinstance(dt_ms, (int, float)) or not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt_ms must be finite and positive")
        if state.dt_ms is not None and float(dt_ms) != state.dt_ms:
            raise ValueError("dt_ms cannot change during a plasticity state")
        for name, events, limit in (
            ("pre", pre_spike_indices, graph.n_pre),
            ("post", post_spike_indices, graph.n_post),
        ):
            if events.ndim != 2 or events.shape[1] != 2 or events.dtype != torch.int64:
                raise ValueError(f"{name}_spike_indices must have shape [event, 2] and int64 dtype")
            if events.device != graph.device:
                raise ValueError("spike events and connectivity must share a device")
            if events.numel() and (
                torch.any(events[:, 0] < 0) or torch.any(events[:, 0] >= state.weights_nS.shape[0])
                or torch.any(events[:, 1] < 0) or torch.any(events[:, 1] >= limit)
            ):
                raise ValueError(f"{name} spike index is outside population")
        batch_size = state.weights_nS.shape[0]
        expected = (
            (state.pre_trace, (batch_size, graph.n_pre)),
            (state.post_trace, (batch_size, graph.n_post)),
            (state.pre_trace_last_step, (batch_size, graph.n_pre)),
            (state.post_trace_last_step, (batch_size, graph.n_post)),
            (state.eligibility, (batch_size, graph.edge_count)),
            (state.eligibility_last_step, (batch_size, graph.edge_count)),
            (state.weights_nS, (batch_size, graph.edge_count)),
        )
        if any(t.shape != shape for t, shape in expected):
            raise ValueError("plasticity state shape does not match topology")
        if state.config_fingerprint != self.config_fingerprint:
            raise ValueError("plasticity state configuration does not match")
        floats = (state.pre_trace, state.post_trace, state.eligibility, state.weights_nS)
        ints = (state.pre_trace_last_step, state.post_trace_last_step, state.eligibility_last_step)
        if any(t.device != graph.device or not t.is_floating_point() for t in floats):
            raise ValueError("plasticity floating state must use graph device and floating dtype")
        if len({t.dtype for t in floats}) != 1:
            raise ValueError("plasticity floating state tensors must share dtype")
        if any(t.device != graph.device or t.dtype != torch.int64 for t in ints):
            raise ValueError("plasticity timestamps must be int64 on graph device")
        if state.active_edge_indices.device != graph.device or state.active_edge_indices.dtype != torch.int64 or state.active_edge_indices.ndim != 1:
            raise ValueError("active_edge_indices must be an int64 vector on graph device")
        if state.active_edge_indices.numel() and (
            torch.any(state.active_edge_indices < 0)
            or torch.any(state.active_edge_indices >= batch_size * graph.edge_count)
        ):
            raise ValueError("active_edge_indices contains an out-of-range edge")
        if state.active_edge_indices.numel() > 1 and torch.any(
            state.active_edge_indices[1:] <= state.active_edge_indices[:-1]
        ):
            raise ValueError("active_edge_indices must be sorted and unique")

        if torch.is_tensor(modulator):
            if modulator.device != graph.device or modulator.dtype != state.weights_nS.dtype or not modulator.is_floating_point():
                raise ValueError("modulator tensor must match state device and dtype")
            if modulator.ndim == 0:
                signal = modulator.expand(batch_size)
            elif modulator.shape == (batch_size,):
                signal = modulator
            else:
                raise ValueError("modulator must be scalar or have shape [batch]")
        else:
            if isinstance(modulator, bool) or not isinstance(modulator, (int, float)) or not math.isfinite(modulator):
                raise ValueError("modulator must be a finite scalar or [batch] tensor")
            signal = state.weights_nS.new_full((batch_size,), float(modulator))
        if not torch.isfinite(signal).all():
            raise ValueError("modulator must be finite")

        pre_unique = torch.unique(pre_spike_indices, dim=0, sorted=True) if pre_spike_indices.numel() else pre_spike_indices
        post_unique = torch.unique(post_spike_indices, dim=0, sorted=True) if post_spike_indices.numel() else post_spike_indices
        pre_global = torch.unique(pre_unique[:, 0] * graph.n_pre + pre_unique[:, 1], sorted=True) if pre_unique.numel() else torch.empty(0, device=graph.device, dtype=torch.int64)
        post_global = torch.unique(post_unique[:, 0] * graph.n_post + post_unique[:, 1], sorted=True) if post_unique.numel() else torch.empty(0, device=graph.device, dtype=torch.int64)

        out_edges = self._gather_edge_ids(pre_unique, row_ptr=self._out_ptr, edge_order=self._out_order, batch_size=batch_size)
        in_edges = self._gather_edge_ids(post_unique, row_ptr=self._in_ptr, edge_order=self._in_order, batch_size=batch_size)
        local_touched = torch.unique(torch.cat((out_edges, in_edges)), sorted=True) if (out_edges.numel() or in_edges.numel()) else torch.empty(0, device=graph.device, dtype=torch.int64)
        modulated = bool(torch.any(signal != 0).item())
        if modulated and state.active_edge_indices.numel():
            touched = torch.unique(torch.cat((local_touched, state.active_edge_indices)), sorted=True)
        else:
            touched = local_touched

        delta_weights = state.weights_nS.new_zeros((touched.numel(),))
        if touched.numel():
            batch_ids = torch.div(touched, graph.edge_count, rounding_mode="floor")
            edge_ids = touched.remainder(graph.edge_count)
            old_eligibility = state.eligibility[batch_ids, edge_ids]
            last = state.eligibility_last_step[batch_ids, edge_ids]
            if torch.any(last > state.logical_step) or torch.any(last < -1):
                raise ValueError("eligibility timestamps are inconsistent with logical_step")
            elapsed = (step_index - last).to(dtype=state.weights_nS.dtype) * float(dt_ms)
            decayed_eligibility = old_eligibility * torch.exp(-elapsed / self.config.tau_eligibility_ms)
            local_delta = torch.zeros_like(decayed_eligibility)

            if out_edges.numel():
                out_batch = torch.div(out_edges, graph.edge_count, rounding_mode="floor")
                out_edge = out_edges.remainder(graph.edge_count)
                target = graph.post_indices.index_select(0, out_edge)
                trace = state.post_trace[out_batch, target]
                trace_last = state.post_trace_last_step[out_batch, target]
                trace_elapsed = (step_index - trace_last).to(dtype=trace.dtype) * float(dt_ms)
                decayed_post = trace * torch.exp(-trace_elapsed / self.config.tau_minus_ms)
                positions = torch.searchsorted(touched, out_edges)
                local_delta.index_add_(0, positions, -self.config.a_minus * decayed_post)

            if in_edges.numel():
                in_batch = torch.div(in_edges, graph.edge_count, rounding_mode="floor")
                in_edge = in_edges.remainder(graph.edge_count)
                source = graph.pre_indices.index_select(0, in_edge)
                trace = state.pre_trace[in_batch, source]
                trace_last = state.pre_trace_last_step[in_batch, source]
                trace_elapsed = (step_index - trace_last).to(dtype=trace.dtype) * float(dt_ms)
                decayed_pre = trace * torch.exp(-trace_elapsed / self.config.tau_plus_ms)
                positions = torch.searchsorted(touched, in_edges)
                local_delta.index_add_(0, positions, self.config.a_plus * decayed_pre)

            next_eligibility = decayed_eligibility + local_delta
            if modulated:
                edge_signal = signal.index_select(0, batch_ids)
                proposed = self.config.learning_rate * edge_signal * next_eligibility
                old_weights = state.weights_nS[batch_ids, edge_ids]
                new_weights = (old_weights + proposed).clamp(
                    self.config.weight_min, self.config.weight_max
                )
                delta_weights = new_weights - old_weights
                state.weights_nS[batch_ids, edge_ids] = new_weights
            state.eligibility[batch_ids, edge_ids] = next_eligibility
            state.eligibility_last_step[batch_ids, edge_ids] = step_index

            if modulated:
                state.active_edge_indices = touched[next_eligibility != 0]
            else:
                new_active = touched[next_eligibility != 0]
                state.active_edge_indices = torch.unique(
                    torch.cat((state.active_edge_indices, new_active)), sorted=True
                )
        elif modulated:
            state.active_edge_indices = state.active_edge_indices

        if pre_global.numel():
            batch_ids = torch.div(pre_global, graph.n_pre, rounding_mode="floor")
            neuron_ids = pre_global.remainder(graph.n_pre)
            old = state.pre_trace[batch_ids, neuron_ids]
            last = state.pre_trace_last_step[batch_ids, neuron_ids]
            elapsed = (step_index - last).to(dtype=old.dtype) * float(dt_ms)
            state.pre_trace[batch_ids, neuron_ids] = old * torch.exp(-elapsed / self.config.tau_plus_ms) + 1.0
            state.pre_trace_last_step[batch_ids, neuron_ids] = step_index

        if post_global.numel():
            batch_ids = torch.div(post_global, graph.n_post, rounding_mode="floor")
            neuron_ids = post_global.remainder(graph.n_post)
            old = state.post_trace[batch_ids, neuron_ids]
            last = state.post_trace_last_step[batch_ids, neuron_ids]
            elapsed = (step_index - last).to(dtype=old.dtype) * float(dt_ms)
            state.post_trace[batch_ids, neuron_ids] = old * torch.exp(-elapsed / self.config.tau_minus_ms) + 1.0
            state.post_trace_last_step[batch_ids, neuron_ids] = step_index

        state.logical_step = step_index
        state.dt_ms = float(dt_ms)
        return EventDrivenConductancePlasticityResult(
            state=state,
            delta_weights_nS=delta_weights,
            touched_edge_indices=touched,
            active_edge_indices=state.active_edge_indices,
        )

    def materialize(self, state: EventDrivenConductancePlasticityState) -> EventDrivenConductancePlasticityState:
        """Return a dense time-aligned snapshot; O(batch×neurons + batch×edges)."""
        if state.config_fingerprint != self.config_fingerprint:
            raise ValueError("plasticity state configuration does not match")
        if state.logical_step < 0:
            return EventDrivenConductancePlasticityState(
                state.pre_trace.clone(), state.post_trace.clone(),
                state.pre_trace_last_step.clone(), state.post_trace_last_step.clone(),
                state.eligibility.clone(), state.eligibility_last_step.clone(),
                state.weights_nS.clone(), state.active_edge_indices.clone(),
                state.logical_step, state.config_fingerprint, state.dt_ms,
            )
        dt_ms = float(state.dt_ms) if state.dt_ms is not None else 1.0
        pre_elapsed = (state.logical_step - state.pre_trace_last_step).clamp_min(0).to(state.pre_trace.dtype) * dt_ms
        post_elapsed = (state.logical_step - state.post_trace_last_step).clamp_min(0).to(state.post_trace.dtype) * dt_ms
        eligibility_elapsed = (state.logical_step - state.eligibility_last_step).clamp_min(0).to(state.eligibility.dtype) * dt_ms
        pre = state.pre_trace * torch.exp(-pre_elapsed / self.config.tau_plus_ms)
        post = state.post_trace * torch.exp(-post_elapsed / self.config.tau_minus_ms)
        eligibility = state.eligibility * torch.exp(-eligibility_elapsed / self.config.tau_eligibility_ms)
        return EventDrivenConductancePlasticityState(
            pre, post,
            torch.full_like(state.pre_trace_last_step, state.logical_step),
            torch.full_like(state.post_trace_last_step, state.logical_step),
            eligibility,
            torch.full_like(state.eligibility_last_step, state.logical_step),
            state.weights_nS.clone(), state.active_edge_indices.clone(),
            state.logical_step, state.config_fingerprint, state.dt_ms,
        )
