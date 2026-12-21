"""Structural evolution controller for the two cortical hemispheres.

This adapter applies the repository's existing neurogenesis/pruning operations
to a cortical module and returns a matching candidate CortexState. It preserves
fatigue for surviving experts and initializes newly created experts as rested.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Optional

import torch

from core.neural_state import CortexState, RouterState


@dataclass(frozen=True)
class StructuralEvolutionReport:
    grown_hemispheres: tuple[str, ...]
    pruned_hemispheres: tuple[str, ...]
    pruned_expert_indices: tuple[tuple[str, int], ...]
    candidate_state: CortexState
    left_expert_count: int
    right_expert_count: int


class CortexStructuralEvolutionController:
    """Apply one structural event and keep caller-owned stream state aligned.

    High surprise requests neurogenesis in both hemispheres. Otherwise pruning
    is considered only when the caller explicitly selects one stream from the
    runtime batch. No quality score or generation limit gates topology changes.
    """

    def __init__(self, manager):
        if not callable(getattr(manager, "maybe_grow_expert", None)):
            raise TypeError("manager must provide maybe_grow_expert")
        if not callable(getattr(manager, "maybe_prune_expert", None)):
            raise TypeError("manager must provide maybe_prune_expert")
        self.manager = manager

    @staticmethod
    def _validate_router_state(state: RouterState, batch_size: int, count: int, name: str):
        if state.fatigue.ndim != 2 or tuple(state.fatigue.shape) != (batch_size, count):
            raise ValueError(f"{name} fatigue state must have shape {(batch_size, count)}")

    def step(
        self,
        cortex,
        cortex_state: CortexState,
        recent_surprise: float,
        optimizer: Optional[torch.optim.Optimizer] = None,
        *,
        pruning_stream_index: Optional[int] = None,
    ) -> StructuralEvolutionReport:
        if not isinstance(cortex_state, CortexState):
            raise TypeError("cortex_state must be a CortexState")
        if not math_is_finite_scalar(recent_surprise):
            raise ValueError("recent_surprise must be finite")

        hemispheres = (
            ("left", cortex.left_experts, cortex.left_router, cortex_state.left_router),
            ("right", cortex.right_experts, cortex.right_router, cortex_state.right_router),
        )
        batch_size = cortex_state.left_router.fatigue.shape[0]
        if batch_size < 1 or cortex_state.right_router.fatigue.shape[0] != batch_size:
            raise ValueError("left and right router states must share a positive batch size")
        for name, experts, router, router_state in hemispheres:
            self._validate_router_state(router_state, batch_size, len(experts), name)
            if router.num_experts != len(experts):
                raise ValueError(f"{name} router topology does not match its expert collection")

        if pruning_stream_index is not None:
            if (
                isinstance(pruning_stream_index, bool)
                or not isinstance(pruning_stream_index, int)
                or not 0 <= pruning_stream_index < batch_size
            ):
                raise ValueError("pruning_stream_index must select an existing batch stream")

        grown = []
        pruned = []
        removed_indices = []
        next_router_states = {
            "left": cortex_state.left_router,
            "right": cortex_state.right_router,
        }

        if recent_surprise >= self.manager.error_threshold:
            for name, experts, router, router_state in hemispheres:
                wrapper = SimpleNamespace(experts=experts, router=router)
                if self.manager.maybe_grow_expert(
                    wrapper, recent_surprise, optimizer=optimizer
                ):
                    rested = router_state.fatigue.new_ones((batch_size, 1))
                    next_router_states[name] = RouterState(
                        torch.cat((router_state.fatigue, rested), dim=1)
                    )
                    grown.append(name)
        elif pruning_stream_index is not None:
            for name, experts, router, router_state in hemispheres:
                selected_fatigue = router_state.fatigue[pruning_stream_index]
                removed_index = int(torch.argmax(selected_fatigue).item())
                wrapper = SimpleNamespace(experts=experts, router=router)
                if self.manager.maybe_prune_expert(
                    wrapper,
                    optimizer=optimizer,
                    fatigue_state=selected_fatigue,
                ):
                    keep = [
                        index for index in range(router_state.fatigue.shape[1])
                        if index != removed_index
                    ]
                    keep_index = torch.tensor(
                        keep, device=router_state.fatigue.device, dtype=torch.long
                    )
                    next_router_states[name] = RouterState(
                        router_state.fatigue.index_select(1, keep_index).clone()
                    )
                    pruned.append(name)
                    removed_indices.append((name, removed_index))

        candidate_state = replace(
            cortex_state,
            left_router=next_router_states["left"],
            right_router=next_router_states["right"],
        )
        return StructuralEvolutionReport(
            grown_hemispheres=tuple(grown),
            pruned_hemispheres=tuple(pruned),
            pruned_expert_indices=tuple(removed_indices),
            candidate_state=candidate_state,
            left_expert_count=len(cortex.left_experts),
            right_expert_count=len(cortex.right_experts),
        )


def math_is_finite_scalar(value) -> bool:
    try:
        return bool(torch.isfinite(torch.tensor(float(value), dtype=torch.float64)).item())
    except (TypeError, ValueError, OverflowError):
        return False


__all__ = ["StructuralEvolutionReport", "CortexStructuralEvolutionController"]
