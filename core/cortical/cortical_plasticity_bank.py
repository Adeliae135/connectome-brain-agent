"""Per-stream eligibility state over shared cortical expert synapses.

The expert parameter tensor is authoritative and shared. Each stream owns only
its temporal learning traces; its cached weight vector is refreshed from the
live expert parameter immediately before every update.
"""
from __future__ import annotations

from dataclasses import replace
import threading
from typing import Any, Mapping

import torch

from core.cortical_local_plasticity import (
    CorticalExpertLocalPlasticity,
    CorticalLocalPlasticityResult,
)
from core.plasticity_engine import LocalPlasticityState


class CorticalExpertPlasticityBank:
    """Serialize per-stream local traces while applying updates to shared weights.

    Calls are serialized within this bank. This is a sequential update contract,
    not a lock across multiple bank instances or external optimizers.
    """

    FORMAT_VERSION = 1

    def __init__(self, adapter: CorticalExpertLocalPlasticity) -> None:
        if not isinstance(adapter, CorticalExpertLocalPlasticity):
            raise TypeError("adapter must be a CorticalExpertLocalPlasticity")
        self.adapter = adapter
        self._states: dict[str, LocalPlasticityState] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_stream_id(stream_id: str) -> str:
        if not isinstance(stream_id, str) or not stream_id.strip():
            raise ValueError("stream_id must be a non-empty string")
        return stream_id

    @property
    def stream_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._states)

    def initial_state(self, stream_id: str) -> LocalPlasticityState:
        """Create and register a new stream's independent temporal traces."""
        key = self._validate_stream_id(stream_id)
        with self._lock:
            if key in self._states:
                raise ValueError(f"stream {key!r} already has a plasticity state")
            state = self.adapter.initial_state()
            # The model parameter is authoritative; state weights are a working
            # snapshot refreshed before every step, never an independent copy.
            self._states[key] = state
            return state

    def get_state(self, stream_id: str) -> LocalPlasticityState:
        key = self._validate_stream_id(stream_id)
        with self._lock:
            try:
                return self._states[key]
            except KeyError as exc:
                raise KeyError(f"unknown plasticity stream: {key!r}") from exc

    def step(
        self,
        stream_id: str,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor = 0.0,
    ) -> CorticalLocalPlasticityResult:
        """Advance one stream and apply its update to the latest shared weights."""
        key = self._validate_stream_id(stream_id)
        with self._lock:
            try:
                state = self._states[key]
            except KeyError as exc:
                raise KeyError(f"unknown plasticity stream: {key!r}") from exc

            expert = self.adapter.expert
            with torch.no_grad():
                live_weights = expert.w_in.detach().abs()[
                    self.adapter.post_indices, self.adapter.pre_indices
                ].unsqueeze(0).clone()

            # Preserve stream-local pre/post traces, eligibility and Hebbian
            # history, but discard its stale cached copy of shared weights.
            synchronized_base = replace(state.three_factor, weights=live_weights)
            synchronized_state = replace(state, three_factor=synchronized_base)

            result = self.adapter.step(
                pre_spikes,
                post_spikes,
                synchronized_state,
                dt_ms=dt_ms,
                modulator=modulator,
            )
            self._states[key] = result.state
            return result

    def to_sections(self) -> dict[str, Any]:
        """Serialize only stream traces; expert synapses belong to model state."""
        with self._lock:
            return {
                "cortical_expert_plasticity_bank": {
                    "format_version": self.FORMAT_VERSION,
                    "engine_fingerprint": self.adapter.engine.config_fingerprint,
                    "streams": {
                        stream_id: state.to_sections()
                        for stream_id, state in self._states.items()
                    },
                }
            }

    def load_sections(
        self,
        sections: Mapping[str, Any],
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Restore stream traces against the current expert topology/config."""
        try:
            payload = sections["cortical_expert_plasticity_bank"]
            version = payload["format_version"]
            fingerprint = payload["engine_fingerprint"]
            streams = payload["streams"]
        except (KeyError, TypeError) as exc:
            raise ValueError("checkpoint is missing a valid cortical plasticity bank") from exc
        if version != self.FORMAT_VERSION:
            raise ValueError("unsupported cortical plasticity bank format version")
        if fingerprint != self.adapter.engine.config_fingerprint:
            raise ValueError("cortical plasticity bank configuration does not match")
        if not isinstance(streams, Mapping):
            raise ValueError("checkpoint streams must be a mapping")

        target_device = self.adapter.expert.w_in.device if device is None else device
        target_dtype = self.adapter.expert.w_in.dtype if dtype is None else dtype
        restored: dict[str, LocalPlasticityState] = {}
        for stream_id, stream_sections in streams.items():
            key = self._validate_stream_id(stream_id)
            if key in restored:
                raise ValueError(f"duplicate plasticity stream id: {key!r}")
            restored[key] = LocalPlasticityState.from_sections(
                stream_sections,
                expected_config_fingerprint=self.adapter.rule.config_fingerprint,
                expected_engine_fingerprint=self.adapter.engine.config_fingerprint,
                device=target_device,
                dtype=target_dtype,
            )
            state = restored[key]
            expected_shape = (1, self.adapter.pre_indices.numel())
            if state.three_factor.weights.shape != expected_shape:
                raise ValueError("stream state does not match the expert synapse topology")
            if state.three_factor.pre_trace.shape != (1, self.adapter.expert.w_in.shape[1]):
                raise ValueError("stream pre-trace does not match expert input width")
            if state.three_factor.post_trace.shape != (1, self.adapter.expert.w_in.shape[0]):
                raise ValueError("stream post-trace does not match expert output width")

        with self._lock:
            self._states = restored


__all__ = ["CorticalExpertPlasticityBank"]
