import copy
import math


import torch
import torch.nn as nn
import torch.nn.functional as F

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy


class SleepConsolidator:
    """Apply episodic supervised updates only when genuine feedback is supplied."""

    def __init__(
        self,
        brain_model: nn.Module,
        rigidity: float = 0.92,
        max_weight_norm: float = 2.5,
        max_replay_items: int = 4096,
        max_parameter_elements: int = 50_000_000,
    ):
        self.model = brain_model
        self.rigidity = float(rigidity)
        self.max_weight_norm = float(max_weight_norm)
        if not 0.0 <= self.rigidity <= 1.0:
            raise ValueError("rigidity must be between 0 and 1")
        if self.max_weight_norm <= 0:
            raise ValueError("max_weight_norm must be positive")
        if isinstance(max_replay_items, bool) or not isinstance(max_replay_items, int) or max_replay_items < 1:
            raise ValueError("max_replay_items must be a positive integer")
        if isinstance(max_parameter_elements, bool) or not isinstance(max_parameter_elements, int) or max_parameter_elements < 1:
            raise ValueError("max_parameter_elements must be a positive integer")
        self.max_replay_items = max_replay_items
        self.max_parameter_elements = max_parameter_elements
        self.safety_policy = SafetyPolicy()
        self.importance_mask = {}

    @staticmethod
    def _module_state_storage_ids(model: nn.Module) -> set[tuple[str, int]]:
        tensors = tuple(model.parameters()) + tuple(model.buffers())
        return {
            (str(tensor.device), tensor.untyped_storage().data_ptr())
            for tensor in tensors
            if tensor.numel() > 0
        }

    @staticmethod
    def _module_ids(model: nn.Module) -> set[int]:
        return {id(module) for module in model.modules()}

    @staticmethod
    def _optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
        return {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

    @staticmethod
    def _state_is_finite(value) -> bool:
        if torch.is_tensor(value):
            return not (value.is_floating_point() or value.is_complex()) or bool(
                torch.isfinite(value).all().item()
            )
        if isinstance(value, dict):
            return all(SleepConsolidator._state_is_finite(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return all(SleepConsolidator._state_is_finite(item) for item in value)
        return True

    def consolidate(
        self,
        episodic_buffer: list,
        optimizer: torch.optim.Optimizer,
        *,
        live_model: nn.Module,
        provenance: str,
    ):
        if not isinstance(self.model, nn.Module) or not isinstance(live_model, nn.Module):
            raise TypeError("candidate and live models must be torch modules")
        if self.model is live_model:
            raise PermissionError("sleep consolidation cannot update the live model")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch optimizer")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("sleep consolidation requires source provenance")
        if not isinstance(episodic_buffer, list):
            raise TypeError("episodic_buffer must be a list")
        if len(episodic_buffer) > self.max_replay_items:
            raise PermissionError("sleep replay exceeds configured item budget")

        candidate_parameters = tuple(self.model.parameters())
        live_storage = self._module_state_storage_ids(live_model)
        candidate_storage = self._module_state_storage_ids(self.model)
        if not candidate_parameters or not candidate_storage:
            raise PermissionError("candidate model has no parameterized state")
        if self._module_ids(live_model).intersection(self._module_ids(self.model)):
            raise PermissionError("candidate and live model share module instances")
        if live_storage.intersection(candidate_storage):
            raise PermissionError("candidate and live model share parameter storage or buffer storage (parameter or buffer storage alias)")
        optimizer_ids = self._optimizer_parameter_ids(optimizer)
        candidate_ids = {id(parameter) for parameter in candidate_parameters}
        if not optimizer_ids or not optimizer_ids.issubset(candidate_ids):
            raise PermissionError("optimizer may only reference isolated candidate parameters")
        parameter_elements = sum(parameter.numel() for parameter in candidate_parameters)
        if parameter_elements > self.max_parameter_elements:
            raise PermissionError("candidate model exceeds configured parameter budget")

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
        if not episodic_buffer:
            return 0

        # Snapshot every mutable participant before the first optimizer step.
        # A failed update restores model, optimizer, importance estimates, and mode.
        model_snapshot = copy.deepcopy(self.model.state_dict())
        optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
        importance_snapshot = copy.deepcopy(self.importance_mask)
        gradient_snapshot = {
            parameter: (
                None if parameter.grad is None else parameter.grad.detach().clone()
            )
            for parameter in candidate_parameters
        }
        module_training_states = {
            module: module.training for module in self.model.modules()
        }
        updates = 0
        try:
            self.model.train()
            for state_x, target_action, reward in episodic_buffer:
                reward = float(reward)
                if not math.isfinite(reward) or reward <= 0.45:
                    continue
                if not torch.is_tensor(state_x) or not torch.is_tensor(target_action):
                    raise TypeError("sleep replay inputs and targets must be tensors")
                if not self._state_is_finite(state_x) or not self._state_is_finite(target_action):
                    raise ValueError("sleep replay tensors must be finite")

                optimizer.zero_grad(set_to_none=True)
                prediction, _ = self.model.cerebellum(state_x)
                loss = F.mse_loss(prediction, target_action.detach())
                if not torch.isfinite(loss):
                    raise FloatingPointError("sleep consolidation produced a non-finite loss")
                loss.backward()

                for name, parameter in self.model.named_parameters():
                    if parameter.grad is None:
                        continue
                    if not torch.isfinite(parameter.grad).all().item():
                        raise FloatingPointError("sleep consolidation produced non-finite gradients")
                    grad_sq = parameter.grad.detach().pow(2)
                    previous = self.importance_mask.get(name)
                    if previous is None or previous.shape != parameter.shape:
                        self.importance_mask[name] = grad_sq.clamp(0.0, 1.0)
                    else:
                        self.importance_mask[name] = (
                            0.9 * previous.to(grad_sq.device)
                            + 0.1 * grad_sq
                        ).clamp(0.0, 1.0)
                    parameter.grad.mul_(
                        1.0 - self.rigidity * self.importance_mask[name]
                    )

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                if any(
                    parameter.grad is not None
                    and not torch.isfinite(parameter.grad).all().item()
                    for parameter in self.model.parameters()
                ):
                    raise FloatingPointError("gradient clipping produced non-finite gradients")
                optimizer.step()
                if any(
                    not torch.isfinite(parameter).all().item()
                    for parameter in self.model.parameters()
                ):
                    raise FloatingPointError("sleep consolidation produced non-finite candidate weights")
                if not self._state_is_finite(optimizer.state):
                    raise FloatingPointError("sleep consolidation produced non-finite optimizer state")
                updates += 1

            if updates:
                with torch.no_grad():
                    for parameter in self.model.parameters():
                        if parameter.dim() >= 2:
                            norm = parameter.norm()
                            if norm > self.max_weight_norm:
                                parameter.mul_(self.max_weight_norm / (norm + 1e-8))
            return updates
        except Exception:
            self.model.load_state_dict(model_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
            self.importance_mask = importance_snapshot
            for parameter, previous_grad in gradient_snapshot.items():
                parameter.grad = (
                    None if previous_grad is None else previous_grad.clone()
                )
            raise
        finally:
            for module, was_training in module_training_states.items():
                module.training = was_training
