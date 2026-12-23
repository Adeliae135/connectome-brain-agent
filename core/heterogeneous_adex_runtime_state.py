"""Portable ordered heterogeneous AdEx state; separate from legacy checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from core.adaptive_dynamics import AdExState, AdExTrace
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron

HETEROGENEOUS_ADEX_STATE_SCHEMA_VERSION = 1
SECTION = "heterogeneous_adex_runtime"


def _validate_step(logical_step: int) -> None:
    if type(logical_step) is not int or logical_step < 0:
        raise ValueError("logical_step must be a non-negative integer")


def _validate_state(neuron: AdExState, neuron_count: int) -> None:
    v, w = neuron.voltage_mV, neuron.adaptation_pA
    if not torch.is_tensor(v) or not torch.is_tensor(w):
        raise TypeError("heterogeneous AdEx state must contain tensors")
    if v.ndim != 2 or v.shape[0] < 1 or v.shape[1] != neuron_count or w.shape != v.shape:
        raise ValueError("heterogeneous AdEx state must have matching [batch, neuron] shapes")
    if not v.is_floating_point() or not w.is_floating_point():
        raise TypeError("heterogeneous AdEx state must be floating point")
    if v.device != w.device or v.dtype != w.dtype:
        raise ValueError("voltage and adaptation state must share device and dtype")
    if not torch.isfinite(v).all() or not torch.isfinite(w).all():
        raise ValueError("heterogeneous AdEx state must be finite")


def _copy_state(neuron: AdExState, *, device=None, dtype=None) -> AdExState:
    return AdExState(
        neuron.voltage_mV.detach().to(device=device, dtype=dtype).clone().contiguous(),
        neuron.adaptation_pA.detach().to(device=device, dtype=dtype).clone().contiguous(),
    )


@dataclass(frozen=True)
class HeterogeneousAdExRuntimeState:
    """Checkpoints bind both logical time and state columns to ordered IDs."""
    neuron: AdExState
    logical_step: int
    config_fingerprint: str
    neuron_ids: tuple[str, ...]

    @classmethod
    def capture(cls, neuron: AdExState, *, configuration: HeterogeneousAdExConfiguration,
                logical_step: int, dt_ms: float, substeps: int = 4) -> "HeterogeneousAdExRuntimeState":
        return cls._capture_bound(
            neuron, logical_step=logical_step, neuron_ids=configuration.neuron_ids,
            fingerprint=configuration.fingerprint(dt_ms=dt_ms, substeps=substeps),
        )

    @classmethod
    def _capture_bound(cls, neuron, *, logical_step, neuron_ids, fingerprint):
        # Internal prepared configuration binding; not a public restore API.
        _validate_step(logical_step)
        _validate_state(neuron, len(neuron_ids))
        return cls(_copy_state(neuron), logical_step, fingerprint, neuron_ids)

    def validate(self, *, configuration: HeterogeneousAdExConfiguration,
                 dt_ms: float, substeps: int = 4) -> None:
        self._validate_bound(configuration.neuron_ids,
                             configuration.fingerprint(dt_ms=dt_ms, substeps=substeps))

    def _validate_bound(self, neuron_ids, fingerprint):
        _validate_step(self.logical_step)
        if self.neuron_ids != neuron_ids or self.config_fingerprint != fingerprint:
            raise ValueError("heterogeneous AdEx checkpoint configuration does not match requested model")
        _validate_state(self.neuron, len(neuron_ids))

    def to_sections(self) -> dict[str, Any]:
        _validate_step(self.logical_step)
        _validate_state(self.neuron, len(self.neuron_ids))
        copy = _copy_state(self.neuron)
        return {SECTION: {
            "schema_version": HETEROGENEOUS_ADEX_STATE_SCHEMA_VERSION,
            "logical_step": self.logical_step,
            "config_fingerprint": self.config_fingerprint,
            "neuron_ids": list(self.neuron_ids),
            "voltage_mV": copy.voltage_mV,
            "adaptation_pA": copy.adaptation_pA,
        }}

    @classmethod
    def from_sections(cls, sections: Mapping[str, Any], *,
                      configuration: HeterogeneousAdExConfiguration,
                      dt_ms: float, substeps: int = 4,
                      device: str | torch.device = "cpu",
                      dtype: torch.dtype | None = None,
                      expected_logical_step: int | None = None) -> "HeterogeneousAdExRuntimeState":
        try:
            values = sections[SECTION]
            schema = values["schema_version"]
            step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            ids = values["neuron_ids"]
            neuron = AdExState(values["voltage_mV"], values["adaptation_pA"])
        except (KeyError, TypeError) as exc:
            raise ValueError("checkpoint is missing required heterogeneous AdEx fields") from exc
        if type(schema) is not int or schema != HETEROGENEOUS_ADEX_STATE_SCHEMA_VERSION:
            raise ValueError("unsupported heterogeneous AdEx checkpoint schema")
        if not isinstance(ids, (tuple, list)) or any(not isinstance(i, str) for i in ids):
            raise ValueError("invalid ordered neuron identities")
        saved = cls(neuron, step, fingerprint, tuple(ids))
        saved.validate(configuration=configuration, dt_ms=dt_ms, substeps=substeps)
        if expected_logical_step is not None:
            _validate_step(expected_logical_step)
            if step != expected_logical_step:
                raise ValueError("checkpoint logical_step differs from enclosing snapshot")
        if dtype is not None and not dtype.is_floating_point:
            raise TypeError("restored dtype must be floating point")
        restored = _copy_state(neuron, device=device, dtype=dtype)
        _validate_state(restored, len(configuration.neuron_ids))
        return cls(restored, step, fingerprint, tuple(ids))


def run_heterogeneous_adex_chunk(
    model: HeterogeneousAdExNeuron,
    current_pA: torch.Tensor,
    *,
    dt_ms: float,
    substeps: int = 4,
    synaptic_current_pA: torch.Tensor | None = None,
    initial_runtime_state: HeterogeneousAdExRuntimeState | None = None,
) -> tuple[AdExTrace, HeterogeneousAdExRuntimeState]:
    """Run one request and emit a validated boundary checkpoint."""
    if initial_runtime_state is not None:
        initial_runtime_state.validate(configuration=model.configuration, dt_ms=dt_ms, substeps=substeps)
        logical_step = initial_runtime_state.logical_step
        initial = initial_runtime_state.neuron
    else:
        logical_step = 0
        initial = None
    trace = model.simulate(current_pA, dt_ms=dt_ms, substeps=substeps,
                           initial_state=initial, synaptic_current_pA=synaptic_current_pA)
    checkpoint = HeterogeneousAdExRuntimeState.capture(
        trace.final_state, configuration=model.configuration,
        logical_step=logical_step + current_pA.shape[0], dt_ms=dt_ms, substeps=substeps,
    )
    return trace, checkpoint
