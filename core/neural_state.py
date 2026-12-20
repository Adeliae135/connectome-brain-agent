"""Explicit per-stream neural state containers.

These tensors are runtime state, not model parameters or persistent module buffers.
The leading dimension is always the independent stream/batch dimension.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class HippocampalMemoryState:
    fast_weights: torch.Tensor

    def detach(self) -> "HippocampalMemoryState":
        return HippocampalMemoryState(self.fast_weights.detach())

    def clone(self) -> "HippocampalMemoryState":
        return HippocampalMemoryState(self.fast_weights.clone())


@dataclass
class AstrocyteState:
    context: torch.Tensor

    def detach(self) -> "AstrocyteState":
        return AstrocyteState(self.context.detach())

    def clone(self) -> "AstrocyteState":
        return AstrocyteState(self.context.clone())


@dataclass
class RouterState:
    fatigue: torch.Tensor

    def detach(self) -> "RouterState":
        return RouterState(self.fatigue.detach())

    def clone(self) -> "RouterState":
        return RouterState(self.fatigue.clone())


@dataclass
class CortexState:
    left_router: RouterState
    right_router: RouterState
    astrocyte: AstrocyteState
    hippocampus: HippocampalMemoryState
    # Slow associative synapses transferred from hippocampal replay.
    # Optional for backwards compatibility with older runtime states.
    cortical_weights: torch.Tensor | None = None

    def detach(self) -> "CortexState":
        return CortexState(
            self.left_router.detach(), self.right_router.detach(),
            self.astrocyte.detach(), self.hippocampus.detach(),
            None if self.cortical_weights is None else self.cortical_weights.detach(),
        )

    def clone(self) -> "CortexState":
        return CortexState(
            self.left_router.clone(), self.right_router.clone(),
            self.astrocyte.clone(), self.hippocampus.clone(),
            None if self.cortical_weights is None else self.cortical_weights.clone(),
        )
