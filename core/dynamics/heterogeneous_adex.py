"""Explicit per-neuron AdEx parameter vectors; no empirical auto-promotion."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from types import SimpleNamespace

import torch

from core.adaptive_dynamics import (
    AdExParameters, AdExState, AdExTrace, _integrate_adex_step,
)


def _check_time(dt_ms: float, substeps: int) -> None:
    if not math.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("dt_ms must be finite and positive")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")


@dataclass(frozen=True)
class HeterogeneousAdExConfiguration:
    """Ordered identities and immutable engineering model parameters."""
    neuron_ids: tuple[str, ...]
    parameters: tuple[AdExParameters, ...]

    def __post_init__(self) -> None:
        if isinstance(self.neuron_ids, str):
            raise ValueError("neuron_ids must be a sequence of distinct identities")
        ids, configs = tuple(self.neuron_ids), tuple(self.parameters)
        if not ids or len(ids) != len(configs):
            raise ValueError("each neuron must have exactly one parameter record")
        if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("neuron identities must be nonempty and unique")
        for p in configs:
            if not isinstance(p, AdExParameters):
                raise TypeError("expected AdExParameters per neuron")
            if not all(not isinstance(v, bool) and math.isfinite(v) for v in asdict(p).values()):
                raise ValueError("all neuron parameters must be finite real numbers")
        object.__setattr__(self, "neuron_ids", ids)
        object.__setattr__(self, "parameters", configs)

    def fingerprint(self, *, dt_ms: float, substeps: int = 4) -> str:
        _check_time(dt_ms, substeps)
        payload = {
            "model": "heterogeneous-adex-explicit-euler-v1",
            "dt_ms": float(dt_ms), "substeps": substeps,
            "neurons": [
                {"id": i, "parameters": asdict(p)}
                for i, p in zip(self.neuron_ids, self.parameters)
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class HeterogeneousAdExNeuron:
    """Vectorized explicit per-neuron model over [batch, neuron] tensors.

    Parameter vectors materialize once per active device/dtype pair. Numerical
    integration uses the same kernel as AdExNeuron; no optimizer or live model
    parameter insertion is performed. Portable checkpoint integration is a
    separate step; the ordered configuration fingerprint identifies its static
    compatibility contract.
    """

    def __init__(self, configuration: HeterogeneousAdExConfiguration) -> None:
        if not isinstance(configuration, HeterogeneousAdExConfiguration):
            raise TypeError("expected HeterogeneousAdExConfiguration")
        self._configuration = configuration
        self._cache_key = None
        self._parameter_vectors = None

    @property
    def configuration(self) -> HeterogeneousAdExConfiguration:
        return self._configuration

    def _vectors(self, device, dtype):
        key = (torch.device(device), dtype)
        if key != self._cache_key:
            vectors = {}
            for field in fields(AdExParameters):
                values = [getattr(p, field.name) for p in self.configuration.parameters]
                v = torch.tensor(values, device=device, dtype=dtype)
                if not torch.isfinite(v).all():
                    raise ValueError(f"parameter {field.name} not representable in requested dtype")
                vectors[field.name] = v
            # Detect underflow/collapse of positive or ordered parameters in low precision.
            for name in ("capacitance_pF", "leak_conductance_nS", "slope_factor_mV", "adaptation_time_constant_ms"):
                if torch.any(vectors[name] <= 0):
                    raise ValueError(f"parameter {name} not positive in requested dtype")
            if torch.any(vectors["spike_cutoff_mV"] <= vectors["reset_potential_mV"]):
                raise ValueError("spike cutoff/reset order collapsed in requested dtype")
            self._parameter_vectors = SimpleNamespace(**vectors)
            self._cache_key = key
        return self._parameter_vectors

    def initial_state(self, batch_size: int, *, device="cpu", dtype=torch.float32) -> AdExState:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not dtype.is_floating_point:
            raise TypeError("state dtype must be floating point")
        p = self._vectors(device, dtype)
        v = p.resting_potential_mV.expand(batch_size, -1).clone()
        return AdExState(v, torch.zeros_like(v))

    def _check_inputs(self, current: torch.Tensor, state: AdExState, synaptic: torch.Tensor) -> None:
        if current.ndim != 2 or current.shape[0] < 1 or current.shape[1] != len(self.configuration.neuron_ids):
            raise ValueError("current must have shape [batch, neuron] for this ordered configuration")
        if not current.is_floating_point():
            raise TypeError("current must be floating point")
        for tensor in (state.voltage_mV, state.adaptation_pA, synaptic):
            if tensor.shape != current.shape or tensor.device != current.device or tensor.dtype != current.dtype:
                raise ValueError("state and synaptic current must match input shape, device and dtype")
        if not all(torch.isfinite(t).all() for t in (current, state.voltage_mV, state.adaptation_pA, synaptic)):
            raise ValueError("inputs and state must be finite")

    def step(self, current_pA: torch.Tensor, state: AdExState, *, dt_ms: float,
             synaptic_current_pA: torch.Tensor | None = None, substeps: int = 4):
        _check_time(dt_ms, substeps)
        synaptic = torch.zeros_like(current_pA) if synaptic_current_pA is None else synaptic_current_pA
        self._check_inputs(current_pA, state, synaptic)
        return _integrate_adex_step(current_pA, state, self._vectors(current_pA.device, current_pA.dtype),
                                    dt_ms=dt_ms, synaptic_current_pA=synaptic, substeps=substeps)

    def simulate(self, current_pA: torch.Tensor, *, dt_ms: float,
                 initial_state: AdExState | None = None,
                 synaptic_current_pA: torch.Tensor | None = None,
                 substeps: int = 4) -> AdExTrace:
        _check_time(dt_ms, substeps)
        if current_pA.ndim != 3 or min(current_pA.shape) < 1 or current_pA.shape[2] != len(self.configuration.neuron_ids):
            raise ValueError("current must have shape [time, batch, neuron] for this configuration")
        if not current_pA.is_floating_point():
            raise TypeError("current must be floating point")
        synaptic = torch.zeros_like(current_pA) if synaptic_current_pA is None else synaptic_current_pA
        if synaptic.shape != current_pA.shape or synaptic.dtype != current_pA.dtype or synaptic.device != current_pA.device:
            raise ValueError("synaptic trace must match current shape, device and dtype")
        if not torch.isfinite(current_pA).all() or not torch.isfinite(synaptic).all():
            raise ValueError("current traces must be finite")
        state = initial_state if initial_state is not None else self.initial_state(
            current_pA.shape[1], device=current_pA.device, dtype=current_pA.dtype
        )
        self._check_inputs(current_pA[0], state, synaptic[0])
        p = self._vectors(current_pA.device, current_pA.dtype)
        voltages, spikes, adaptations = [], [], []
        # All input validation is done once outside the numerical time loop.
        for current, syn in zip(current_pA.unbind(0), synaptic.unbind(0)):
            state, emitted = _integrate_adex_step(current, state, p, dt_ms=dt_ms,
                                                  synaptic_current_pA=syn, substeps=substeps)
            voltages.append(state.voltage_mV)
            spikes.append(emitted)
            adaptations.append(state.adaptation_pA)
        return AdExTrace(torch.stack(voltages), torch.stack(spikes), torch.stack(adaptations), state)
