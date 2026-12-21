"""Portable checkpoint state for resumable AdEx neuron simulations.

The payload contains only logical neuron tensors and a configuration fingerprint;
device/backend objects are intentionally excluded.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Mapping

import torch

from core.adaptive_dynamics import AdExParameters, AdExState

ADEX_RUNTIME_STATE_SCHEMA_VERSION = 1


def adex_configuration_fingerprint(
    *,
    dt_ms: float,
    substeps: int = 4,
    parameters: AdExParameters | None = None,
) -> str:
    """Return a stable identity for the numerical AdEx integration contract."""
    if not math.isfinite(dt_ms) or dt_ms <= 0:
        raise ValueError("dt_ms must be finite and positive")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    payload = {
        "schema_version": ADEX_RUNTIME_STATE_SCHEMA_VERSION,
        "model": "adex-explicit-euler-v1",
        "dt_ms": float(dt_ms),
        "substeps": substeps,
        "parameters": asdict(parameters or AdExParameters()),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class AdExRuntimeState:
    """Complete dynamic state needed to resume a chunked AdEx simulation."""

    neuron: AdExState
    logical_step: int
    config_fingerprint: str

    @classmethod
    def capture(
        cls,
        neuron: AdExState,
        *,
        logical_step: int,
        dt_ms: float,
        substeps: int = 4,
        parameters: AdExParameters | None = None,
    ) -> "AdExRuntimeState":
        if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
            raise ValueError("logical_step must be a non-negative integer")
        cls._validate_neuron_state(neuron)
        return cls(
            neuron=neuron,
            logical_step=logical_step,
            config_fingerprint=adex_configuration_fingerprint(
                dt_ms=dt_ms, substeps=substeps, parameters=parameters
            ),
        )

    def to_sections(self) -> dict[str, Any]:
        """Export a BrainStateSnapshot-compatible section mapping."""
        return {
            "adex_runtime": {
                "schema_version": ADEX_RUNTIME_STATE_SCHEMA_VERSION,
                "logical_step": self.logical_step,
                "config_fingerprint": self.config_fingerprint,
                "voltage_mV": self.neuron.voltage_mV,
                "adaptation_pA": self.neuron.adaptation_pA,
            }
        }

    @classmethod
    def from_sections(
        cls,
        sections: Mapping[str, Any],
        *,
        dt_ms: float,
        substeps: int = 4,
        parameters: AdExParameters | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "AdExRuntimeState":
        """Restore tensors on a selected device after checking model compatibility."""
        try:
            values = sections["adex_runtime"]
            schema_version = values["schema_version"]
            logical_step = values["logical_step"]
            fingerprint = values["config_fingerprint"]
            voltage = values["voltage_mV"]
            adaptation = values["adaptation_pA"]
        except (KeyError, TypeError) as exc:
            raise ValueError("checkpoint is missing required AdEx runtime fields") from exc

        if schema_version != ADEX_RUNTIME_STATE_SCHEMA_VERSION:
            raise ValueError("unsupported AdEx runtime state schema version")
        if isinstance(logical_step, bool) or not isinstance(logical_step, int) or logical_step < 0:
            raise ValueError("logical_step must be a non-negative integer")
        expected_fingerprint = adex_configuration_fingerprint(
            dt_ms=dt_ms, substeps=substeps, parameters=parameters
        )
        if not isinstance(fingerprint, str) or fingerprint != expected_fingerprint:
            raise ValueError("AdEx checkpoint configuration does not match requested model")

        if not torch.is_tensor(voltage) or not torch.is_tensor(adaptation):
            raise TypeError("AdEx checkpoint neuron fields must be tensors")
        voltage = voltage.to(device=device, dtype=dtype).contiguous()
        adaptation = adaptation.to(device=device, dtype=dtype).contiguous()
        state = AdExState(voltage_mV=voltage, adaptation_pA=adaptation)
        cls._validate_neuron_state(state)
        return cls(state, logical_step, fingerprint)

    @staticmethod
    def _validate_neuron_state(state: AdExState) -> None:
        voltage = state.voltage_mV
        adaptation = state.adaptation_pA
        if voltage.ndim != 1 or adaptation.ndim != 1:
            raise ValueError("AdEx voltage and adaptation state must have shape [batch]")
        if voltage.shape != adaptation.shape:
            raise ValueError("AdEx voltage and adaptation state shapes must match")
        if not voltage.is_floating_point() or not adaptation.is_floating_point():
            raise TypeError("AdEx state tensors must use floating-point dtypes")
        if voltage.device != adaptation.device or voltage.dtype != adaptation.dtype:
            raise ValueError("AdEx voltage and adaptation tensors must share device and dtype")
        if not torch.isfinite(voltage).all() or not torch.isfinite(adaptation).all():
            raise ValueError("AdEx state tensors must contain only finite values")
