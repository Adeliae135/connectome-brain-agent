"""Replay-based transfer from hippocampal targets into cortical parameters.

This is an engineering distillation path: callers provide paired sensory/
episodic embeddings and hippocampal target representations. The runner trains
an encoder (including a cortical module adapter) to reproduce those targets.
It does not claim to reproduce biological systems consolidation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class CorticalTransferExample:
    embedding: torch.Tensor
    target_representation: torch.Tensor
    provenance: str

    def __post_init__(self) -> None:
        for name, value in (
            ("embedding", self.embedding),
            ("target_representation", self.target_representation),
        ):
            if not torch.is_tensor(value) or value.ndim != 2:
                raise ValueError(f"{name} must be a rank-2 tensor [batch, features]")
            if not value.is_floating_point():
                raise TypeError(f"{name} must have a floating-point dtype")
            if not torch.isfinite(value).all().item():
                raise ValueError(f"{name} must contain only finite values")
        if self.embedding.shape != self.target_representation.shape:
            raise ValueError("embedding and target_representation shapes must match")
        if self.embedding.device != self.target_representation.device:
            raise ValueError("embedding and target must be on the same device")
        if self.embedding.dtype != self.target_representation.dtype:
            raise ValueError("embedding and target must have the same dtype")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("provenance must be a non-empty string")

    @classmethod
    def from_hippocampus(
        cls, hippocampus: nn.Module, memory_state, embedding: torch.Tensor,
        *, provenance: str,
    ) -> "CorticalTransferExample":
        """Freeze the current hippocampal retrieval as a teacher target."""
        with torch.no_grad():
            target = hippocampus.read(embedding, memory_state).detach().clone()
        return cls(embedding.detach().clone(), target, provenance)


@dataclass(frozen=True)
class CorticalTransferReport:
    example_count: int
    optimizer_steps: int
    initial_loss: float
    final_loss: float
    provenance: tuple[str, ...]


class CorticalRepresentationEncoder(nn.Module):
    """Adapt HemisphericDualCortex to a stateless representation-encoder API.

    A fresh zeroed runtime state is used for each batch so the training target
    is stored in parameters rather than leaking across calls through fast state.
    """

    def __init__(self, cortex: nn.Module):
        super().__init__()
        if not callable(getattr(cortex, "initial_state", None)):
            raise TypeError("cortex must expose initial_state")
        self.cortex = cortex

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.ndim != 2:
            raise ValueError("embedding must have shape [batch, hidden]")
        state = self.cortex.initial_state(
            embedding.shape[0], device=embedding.device, dtype=embedding.dtype
        )
        focus = embedding.new_ones((embedding.shape[0], 1))
        explore = embedding.new_zeros((embedding.shape[0], 1))
        return self.cortex(
            embedding, 0.0, focus, explore, state=state,
            update_state=False, return_state=False,
        )


class HippocampalCorticalTransferRunner:
    """Train cortical parameters to retain replayed hippocampal representations.

    No quality floor or regression gate is applied. The returned report records
    measured loss; callers decide how to schedule, compare, and checkpoint it.
    """

    def __init__(self, *, loss: str = "smooth_l1"):
        if loss not in {"mse", "smooth_l1"}:
            raise ValueError("loss must be 'mse' or 'smooth_l1'")
        self.loss_name = loss

    def consolidate(
        self,
        encoder: nn.Module,
        optimizer: torch.optim.Optimizer,
        examples: Sequence[CorticalTransferExample] | Iterable[CorticalTransferExample],
        *, epochs: int = 1,
    ) -> CorticalTransferReport:
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch optimizer")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        items = tuple(examples)
        if not items:
            raise ValueError("at least one transfer example is required")
        if any(not isinstance(item, CorticalTransferExample) for item in items):
            raise TypeError("examples must contain CorticalTransferExample values")

        device = next(encoder.parameters(), torch.empty(0)).device
        dtype = next(encoder.parameters(), torch.empty(0)).dtype
        embeddings = torch.cat([item.embedding for item in items], dim=0)
        targets = torch.cat([item.target_representation for item in items], dim=0)
        if embeddings.device != device or targets.device != device:
            raise ValueError("examples and encoder parameters must be on the same device")
        if embeddings.dtype != dtype or targets.dtype != dtype:
            raise ValueError("examples and encoder parameters must have the same dtype")

        loss_fn = nn.MSELoss() if self.loss_name == "mse" else nn.SmoothL1Loss()
        training_states = tuple(
            (module, module.training) for module in encoder.modules()
        )
        encoder.train()
        try:
            with torch.no_grad():
                initial_prediction = encoder(embeddings)
                if initial_prediction.shape != targets.shape:
                    raise ValueError("encoder output shape must match target representations")
                initial_loss = float(loss_fn(initial_prediction, targets).item())

            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                prediction = encoder(embeddings)
                if prediction.shape != targets.shape:
                    raise ValueError("encoder output shape must match target representations")
                loss = loss_fn(prediction, targets)
                if not torch.isfinite(loss).item():
                    raise ValueError("transfer loss became non-finite")
                loss.backward()
                parameters = tuple(encoder.parameters())
                parameter_snapshot = tuple(
                    parameter.detach().clone() for parameter in parameters
                )
                optimizer.step()
                if any(
                    not torch.isfinite(parameter).all().item()
                    for parameter in parameters
                ):
                    # Roll back only numerical corruption; ordinary loss
                    # regressions remain valid evolutionary outcomes.
                    with torch.no_grad():
                        for parameter, previous in zip(parameters, parameter_snapshot):
                            parameter.copy_(previous)
                    raise FloatingPointError(
                        "cortical transfer produced non-finite model parameters; "
                        "the previous finite parameters were restored"
                    )

            with torch.no_grad():
                final_prediction = encoder(embeddings)
                final_loss = float(loss_fn(final_prediction, targets).item())
        finally:
            # Preserve mixed train/eval modes across wrapped cortical modules.
            for module, was_training in training_states:
                module.training = was_training

        return CorticalTransferReport(
            example_count=len(items),
            optimizer_steps=epochs,
            initial_loss=initial_loss,
            final_loss=final_loss,
            provenance=tuple(item.provenance for item in items),
        )


__all__ = [
    "CorticalTransferExample",
    "CorticalTransferReport",
    "CorticalRepresentationEncoder",
    "HippocampalCorticalTransferRunner",
]
