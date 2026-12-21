"""Explicit local plasticity adapter for a cortical micro-expert.

Updates the expert's effective input synapses from pre/post spike events and a
caller-provided third factor. No autograd graph or global optimizer is used.
The first version supports one independent stream per expert instance because
the underlying module weights are shared parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch

from core.connectome_moe import H01MicroExpert
from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityEngine, LocalPlasticityParameters, LocalPlasticityState


@dataclass(frozen=True)
class CorticalLocalPlasticityResult:
    state: LocalPlasticityState
    delta_weights: torch.Tensor
    updated_synapses: int


class CorticalExpertLocalPlasticity:
    """Apply local STDP/Hebbian updates directly to one expert's input weights."""

    def __init__(
        self,
        expert: H01MicroExpert,
        *,
        stdp_parameters: ThreeFactorSTDPParameters | None = None,
        local_parameters: LocalPlasticityParameters | None = None,
    ) -> None:
        if not isinstance(expert, H01MicroExpert):
            raise TypeError("expert must be an H01MicroExpert")
        self.expert = expert
        mask = expert.h01_mask.detach().to(dtype=torch.bool)
        post_indices, pre_indices = torch.nonzero(mask, as_tuple=True)
        self.pre_indices = pre_indices.to(dtype=torch.int64)
        self.post_indices = post_indices.to(dtype=torch.int64)
        self.rule = ThreeFactorSTDP(
            self.pre_indices,
            self.post_indices,
            stdp_parameters or ThreeFactorSTDPParameters(weight_min=0.0, weight_max=2.0),
        )
        self.engine = LocalPlasticityEngine(self.rule, local_parameters)

    def initial_state(self) -> LocalPlasticityState:
        with torch.no_grad():
            edge_weights = self.expert.w_in.detach().abs()[self.post_indices, self.pre_indices]
        return self.engine.initial_state(
            1,
            self.expert.w_in.shape[1],
            self.expert.w_in.shape[0],
            device=self.expert.w_in.device,
            dtype=self.expert.w_in.dtype,
            initial_weights=edge_weights,
        )

    def step(
        self,
        pre_spikes: torch.Tensor,
        post_spikes: torch.Tensor,
        state: LocalPlasticityState,
        *,
        dt_ms: float,
        modulator: float | torch.Tensor = 0.0,
    ) -> CorticalLocalPlasticityResult:
        if pre_spikes.ndim != 2 or pre_spikes.shape != (1, self.expert.w_in.shape[1]):
            raise ValueError("pre_spikes must have shape [1, hidden_dim]")
        if post_spikes.ndim != 2 or post_spikes.shape != (1, self.expert.w_in.shape[0]):
            raise ValueError("post_spikes must have shape [1, hidden_dim]")
        if pre_spikes.device != self.expert.w_in.device or post_spikes.device != self.expert.w_in.device:
            raise ValueError("spikes and expert parameters must share a device")
        if pre_spikes.dtype != torch.bool or post_spikes.dtype != torch.bool:
            raise TypeError("pre_spikes and post_spikes must be boolean spike events")

        result = self.engine.step(pre_spikes, post_spikes, state, dt_ms=dt_ms, modulator=modulator)
        with torch.no_grad():
            raw = self.expert.w_in
            signs = torch.where(raw >= 0, torch.ones_like(raw), -torch.ones_like(raw))
            raw[self.post_indices, self.pre_indices] = (
                signs[self.post_indices, self.pre_indices] * result.state.three_factor.weights[0]
            )
        return CorticalLocalPlasticityResult(
            state=result.state,
            delta_weights=result.delta_weights,
            updated_synapses=int(torch.count_nonzero(result.delta_weights).item()),
        )


__all__ = ["CorticalExpertLocalPlasticity", "CorticalLocalPlasticityResult"]
