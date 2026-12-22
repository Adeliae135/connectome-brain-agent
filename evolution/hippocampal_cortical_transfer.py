"""Replay-based transfer from hippocampal targets into isolated cortical candidates.

This is an engineering distillation path: callers provide paired sensory/
episodic embeddings and hippocampal target representations. The runner trains
an isolated encoder candidate and never mutates the live serving model.
"""
from __future__ import annotations

import copy
from itertools import islice
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from torch import nn

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy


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
    """Adapt HemisphericDualCortex to a stateless representation-encoder API."""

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
    """Train only an isolated, bounded, recoverable cortical candidate."""

    def __init__(
        self,
        *,
        loss: str = "smooth_l1",
        max_examples: int = 4096,
        max_epochs: int = 128,
        max_parameter_elements: int = 16_777_216,
        max_replay_elements: int = 16_777_216,
    ):
        if loss not in {"mse", "smooth_l1"}:
            raise ValueError("loss must be 'mse' or 'smooth_l1'")
        for name, value in (
            ("max_examples", max_examples),
            ("max_epochs", max_epochs),
            ("max_parameter_elements", max_parameter_elements),
            ("max_replay_elements", max_replay_elements),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.loss_name = loss
        self.max_examples = max_examples
        self.max_epochs = max_epochs
        self.max_parameter_elements = max_parameter_elements
        self.max_replay_elements = max_replay_elements
        self.safety_policy = SafetyPolicy()

    @staticmethod
    def _module_ids(model: nn.Module) -> set[int]:
        return {id(module) for module in model.modules()}

    @staticmethod
    def _storage_ids(model: nn.Module) -> set[tuple[str, int]]:
        result: set[tuple[str, int]] = set()
        for tensor in (*tuple(model.parameters()), *tuple(model.buffers())):
            if tensor.numel() == 0:
                continue
            result.add((str(tensor.device), tensor.untyped_storage().data_ptr()))
        return result

    @staticmethod
    def _optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
        return {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

    @classmethod
    def _state_is_finite(cls, value) -> bool:
        if torch.is_tensor(value):
            return not value.is_floating_point() or bool(torch.isfinite(value).all().item())
        if isinstance(value, dict):
            return all(cls._state_is_finite(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return all(cls._state_is_finite(item) for item in value)
        if isinstance(value, float):
            return torch.isfinite(torch.tensor(value)).item()
        return True

    @staticmethod
    def _snapshot_tensors(model: nn.Module):
        return [
            (tensor, tensor.detach().clone())
            for tensor in (*tuple(model.parameters()), *tuple(model.buffers()))
        ]

    @staticmethod
    def _restore_tensors(snapshots) -> None:
        with torch.no_grad():
            for tensor, previous in snapshots:
                tensor.copy_(previous)

    def consolidate(
        self,
        encoder: nn.Module,
        optimizer: torch.optim.Optimizer,
        examples: Sequence[CorticalTransferExample] | Iterable[CorticalTransferExample],
        *,
        live_model: nn.Module,
        provenance: str,
        epochs: int = 1,
    ) -> CorticalTransferReport:
        if not isinstance(encoder, nn.Module):
            raise TypeError("encoder must be a torch.nn.Module")
        if not isinstance(live_model, nn.Module):
            raise TypeError("live_model must be a torch.nn.Module")
        if encoder is live_model:
            raise PermissionError("cortical candidate must not be the live model")
        if self._module_ids(encoder).intersection(self._module_ids(live_model)):
            raise PermissionError("candidate and live model share module instances")
        if self._storage_ids(encoder).intersection(self._storage_ids(live_model)):
            raise PermissionError("candidate and live model share parameter or buffer storage")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch optimizer")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("provenance must be a non-empty string")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= self.max_epochs:
            raise ValueError(f"epochs must be between 1 and {self.max_epochs}")

        try:
            items = tuple(islice(iter(examples), self.max_examples + 1))
        except TypeError as exc:
            raise TypeError("examples must be an iterable of CorticalTransferExample values") from exc
        if not items:
            raise ValueError("at least one transfer example is required")
        if len(items) > self.max_examples:
            raise ValueError(f"example count exceeds max_examples={self.max_examples}")
        if any(not isinstance(item, CorticalTransferExample) for item in items):
            raise TypeError("examples must contain CorticalTransferExample values")
        replay_elements = sum(
            item.embedding.numel() + item.target_representation.numel()
            for item in items
        )
        if replay_elements > self.max_replay_elements:
            raise ValueError(
                f"replay payload exceeds max_replay_elements={self.max_replay_elements}"
            )

        parameters = tuple(encoder.parameters())
        if not parameters:
            raise ValueError("candidate encoder must contain trainable parameters")
        parameter_elements = sum(parameter.numel() for parameter in parameters)
        if parameter_elements > self.max_parameter_elements:
            raise ValueError(
                "candidate parameter count exceeds "
                f"max_parameter_elements={self.max_parameter_elements}"
            )
        candidate_ids = {id(parameter) for parameter in parameters}
        optimizer_ids = self._optimizer_parameter_ids(optimizer)
        if not optimizer_ids or not optimizer_ids.issubset(candidate_ids):
            raise PermissionError("optimizer may update candidate parameters only")

        device, dtype = parameters[0].device, parameters[0].dtype
        if any(p.device != device or p.dtype != dtype for p in parameters):
            raise ValueError("candidate parameters must share device and dtype")
        embeddings = torch.cat([item.embedding for item in items], dim=0)
        targets = torch.cat([item.target_representation for item in items], dim=0)
        if embeddings.device != device or targets.device != device:
            raise ValueError("examples and encoder parameters must be on the same device")
        if embeddings.dtype != dtype or targets.dtype != dtype:
            raise ValueError("examples and encoder parameters must have the same dtype")

        self.safety_policy.enforce(
            SafetyAction.UPDATE_CANDIDATE,
            SafetyContext(
                provenance_present=True,
                candidate_isolated=True,
                rollback_available=True,
                resource_budgeted=True,
                target_is_live=False,
            ),
        )

        loss_fn = nn.MSELoss() if self.loss_name == "mse" else nn.SmoothL1Loss()
        module_training_states = tuple(
            (module, module.training) for module in encoder.modules()
        )
        tensor_snapshot = self._snapshot_tensors(encoder)
        optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
        gradient_snapshot = tuple(
            None if parameter.grad is None else parameter.grad.detach().clone()
            for parameter in parameters
        )
        initial_loss = float("nan")
        final_loss = float("nan")

        try:
            encoder.train()
            with torch.no_grad():
                initial_prediction = encoder(embeddings)
                if initial_prediction.shape != targets.shape:
                    raise ValueError("encoder output shape must match target representations")
                if not torch.isfinite(initial_prediction).all().item():
                    raise FloatingPointError("initial cortical prediction is non-finite")
                initial_loss = float(loss_fn(initial_prediction, targets).item())
                if not torch.isfinite(torch.tensor(initial_loss)).item():
                    raise FloatingPointError("initial cortical loss is non-finite")

            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                prediction = encoder(embeddings)
                if prediction.shape != targets.shape:
                    raise ValueError("encoder output shape must match target representations")
                if not torch.isfinite(prediction).all().item():
                    raise FloatingPointError("cortical prediction became non-finite")
                loss = loss_fn(prediction, targets)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("transfer loss became non-finite")
                loss.backward()
                for parameter in parameters:
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                        raise FloatingPointError("cortical transfer gradient became non-finite")
                optimizer.step()
                if not all(torch.isfinite(p).all().item() for p in parameters):
                    raise FloatingPointError("cortical transfer produced non-finite parameters")
                if not self._state_is_finite(optimizer.state):
                    raise FloatingPointError("cortical transfer produced non-finite optimizer state")
                if not all(torch.isfinite(b).all().item() for b in encoder.buffers()):
                    raise FloatingPointError("cortical transfer produced non-finite buffers")

            with torch.no_grad():
                final_prediction = encoder(embeddings)
                if final_prediction.shape != targets.shape or not torch.isfinite(final_prediction).all().item():
                    raise FloatingPointError("final cortical prediction is invalid")
                final_loss = float(loss_fn(final_prediction, targets).item())
                if not torch.isfinite(torch.tensor(final_loss)).item():
                    raise FloatingPointError("final cortical loss is non-finite")
        except Exception:
            self._restore_tensors(tensor_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
            for parameter, previous in zip(parameters, gradient_snapshot):
                parameter.grad = None if previous is None else previous.clone()
            raise
        finally:
            for module, was_training in module_training_states:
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
