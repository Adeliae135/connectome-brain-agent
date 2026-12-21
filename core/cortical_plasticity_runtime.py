"""Opt-in local synaptic plasticity on the live hemispheric cortical path.

The runtime owns per-expert, per-stream eligibility traces. The cortical module
continues to own the shared expert parameters. A caller must explicitly supply
stable stream identifiers, a signed third-factor signal, and the simulation
time step. The runtime never infers reward, dopamine, or prediction error.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from core.cortical_activity_events import ThresholdActivitySpikeEncoder
from core.cortical_local_plasticity import CorticalExpertLocalPlasticity
from core.cortical_plasticity_bank import CorticalExpertPlasticityBank
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters


class CorticalPlasticityRuntime:
    """Connect explicit cortical activity events to local expert synapses.

    One bank is created for each named expert. Each bank maintains independent
    temporal traces per caller-provided stream while applying updates to that
    expert's shared w_in parameter.

    Structural replacement/reordering of experts invalidates this binding.
    Recreate the runtime against the new cortex and explicitly migrate or
    restore compatible stream state rather than silently attaching traces to a
    different anatomical expert.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        cortex,
        *,
        encoder: ThresholdActivitySpikeEncoder | None = None,
        stdp_parameters: ThreeFactorSTDPParameters | None = None,
        local_parameters: LocalPlasticityParameters | None = None,
    ) -> None:
        if not hasattr(cortex, "left_experts") or not hasattr(cortex, "right_experts"):
            raise TypeError("cortex must expose left_experts and right_experts")
        self.cortex = cortex
        self.encoder = encoder or ThresholdActivitySpikeEncoder()
        if not isinstance(self.encoder, ThresholdActivitySpikeEncoder):
            raise TypeError("encoder must be a ThresholdActivitySpikeEncoder")
        self._expert_refs: dict[str, Any] = {}
        self._banks: dict[str, CorticalExpertPlasticityBank] = {}
        self._stdp_parameters = stdp_parameters
        self._local_parameters = local_parameters
        self._bind_experts()

    @staticmethod
    def _expert_items(cortex):
        for side in ("left", "right"):
            experts = getattr(cortex, f"{side}_experts")
            for index, expert in enumerate(experts):
                yield f"{side}:{index}", expert

    def _bind_experts(self) -> None:
        for key, expert in self._expert_items(self.cortex):
            self._expert_refs[key] = expert
            adapter = CorticalExpertLocalPlasticity(
                expert,
                stdp_parameters=self._stdp_parameters,
                local_parameters=self._local_parameters,
            )
            self._banks[key] = CorticalExpertPlasticityBank(adapter)

    def validate_cortex(self, cortex) -> None:
        if cortex is not self.cortex:
            raise ValueError("plasticity runtime is bound to a different cortex instance")

    def _validate_topology(self) -> None:
        current = dict(self._expert_items(self.cortex))
        if current.keys() != self._expert_refs.keys() or any(
            current[key] is not self._expert_refs[key] for key in self._expert_refs
        ):
            raise RuntimeError(
                "cortical expert topology changed; rebuild the plasticity runtime "
                "and explicitly migrate compatible stream state"
            )

    def validate_execution(self) -> None:
        """Reject autograd/optimizer overlap before any local update is applied."""
        if torch.is_grad_enabled():
            raise RuntimeError(
                "cortical local plasticity requires torch.no_grad(); "
                "do not run it concurrently with gradient-based updates"
            )
        self._validate_topology()
        for key, expert in self._expert_refs.items():
            if expert.w_in.grad is not None:
                raise RuntimeError(
                    f"expert {key} has a pending gradient; clear/step the gradient "
                    "optimizer before local plasticity"
                )

    @staticmethod
    def _validate_stream_ids(stream_ids: Sequence[str], batch_size: int) -> tuple[str, ...]:
        if isinstance(stream_ids, (str, bytes)):
            raise TypeError("stream_ids must be a sequence of stable per-example identifiers")
        values = tuple(stream_ids)
        if len(values) != batch_size:
            raise ValueError("stream_ids length must match the cortical activity batch")
        if any(not isinstance(item, str) or not item.strip() for item in values):
            raise ValueError("every stream_id must be a non-empty string")
        if len(set(values)) != len(values):
            raise ValueError("stream_ids must be unique within one cortical batch")
        return values

    def observe(
        self,
        expert_key: str,
        stream_ids: Sequence[str],
        pre_activity: torch.Tensor,
        post_activity: torch.Tensor,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor,
    ) -> tuple:
        """Encode one expert's analog activities and apply per-stream updates.

        modulator is a signed caller-owned third factor. It may be a scalar
        shared by the selected rows or a vector with one value per selected row.
        """
        self.validate_execution()
        if expert_key not in self._banks:
            raise KeyError(f"unknown cortical expert key: {expert_key!r}")
        if pre_activity.ndim != 2 or post_activity.ndim != 2:
            raise ValueError("expert activities must have [batch, hidden] shape")
        if pre_activity.shape[0] != post_activity.shape[0]:
            raise ValueError("pre and post activity batches must match")
        ids = self._validate_stream_ids(stream_ids, pre_activity.shape[0])
        events = self.encoder.encode(pre_activity, post_activity)
        bank = self._banks[expert_key]
        reports = []
        for row, stream_id in enumerate(ids):
            if stream_id not in bank.stream_ids:
                bank.initial_state(stream_id)
            if torch.is_tensor(modulator):
                if not modulator.is_floating_point():
                    raise TypeError("modulator tensor must use a floating-point dtype")
                if modulator.ndim == 0:
                    row_modulator = modulator
                elif modulator.shape == (len(ids),):
                    row_modulator = modulator[row]
                else:
                    raise ValueError("modulator tensor must be scalar or shape [selected_batch]")
            else:
                row_modulator = modulator
            reports.append(
                bank.step(
                    stream_id,
                    events.pre_spikes[row : row + 1],
                    events.post_spikes[row : row + 1],
                    dt_ms=dt_ms,
                    modulator=row_modulator,
                )
            )
        return tuple(reports)

    @property
    def expert_keys(self) -> tuple[str, ...]:
        return tuple(self._banks)

    def to_sections(self) -> dict[str, Any]:
        """Return checkpoint-ready stream traces; expert weights remain model state."""
        self._validate_topology()
        return {
            "cortical_plasticity_runtime": {
                "format_version": self.FORMAT_VERSION,
                "encoder_threshold": float(self.encoder.threshold),
                "experts": {
                    key: bank.to_sections()
                    for key, bank in self._banks.items()
                },
            }
        }

    def load_sections(self, sections: Mapping[str, Any]) -> None:
        """Restore stream traces after the matching model weights are restored."""
        self._validate_topology()
        try:
            payload = sections["cortical_plasticity_runtime"]
            version = payload["format_version"]
            encoder_threshold = payload["encoder_threshold"]
            experts = payload["experts"]
        except (KeyError, TypeError) as exc:
            raise ValueError("checkpoint is missing cortical plasticity runtime state") from exc
        if version != self.FORMAT_VERSION:
            raise ValueError("unsupported cortical plasticity runtime format version")
        if float(encoder_threshold) != float(self.encoder.threshold):
            raise ValueError("checkpoint activity encoder configuration does not match")
        if not isinstance(experts, Mapping):
            raise ValueError("checkpoint expert states must be a mapping")
        if set(experts) != set(self._banks):
            raise ValueError("checkpoint expert keys do not match the current cortical topology")
        for key, bank in self._banks.items():
            bank.load_sections(experts[key])


__all__ = ["CorticalPlasticityRuntime"]
