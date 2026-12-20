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
    # Sparse long-term cortical key/value associations. Slot identity is
    # shared across the batch; key/value payloads remain stream-specific.
    cortical_memory_keys: torch.Tensor | None = None
    cortical_memory_values: torch.Tensor | None = None
    cortical_memory_ids: tuple[str, ...] = ()

    def detach(self) -> "CortexState":
        return CortexState(
            self.left_router.detach(), self.right_router.detach(),
            self.astrocyte.detach(), self.hippocampus.detach(),
            None if self.cortical_memory_keys is None else self.cortical_memory_keys.detach(),
            None if self.cortical_memory_values is None else self.cortical_memory_values.detach(),
            self.cortical_memory_ids,
        )

    def clone(self) -> "CortexState":
        return CortexState(
            self.left_router.clone(), self.right_router.clone(),
            self.astrocyte.clone(), self.hippocampus.clone(),
            None if self.cortical_memory_keys is None else self.cortical_memory_keys.clone(),
            None if self.cortical_memory_values is None else self.cortical_memory_values.clone(),
            self.cortical_memory_ids,
        )
