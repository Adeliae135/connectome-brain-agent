import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SleepConsolidator:
    """Apply episodic supervised updates only when genuine feedback is supplied."""

    def __init__(
        self,
        brain_model: nn.Module,
        rigidity: float = 0.92,
        max_weight_norm: float = 2.5,
    ):
        self.model = brain_model
        self.rigidity = float(rigidity)
        self.max_weight_norm = float(max_weight_norm)
        if not 0.0 <= self.rigidity <= 1.0:
            raise ValueError("rigidity must be between 0 and 1")
        if self.max_weight_norm <= 0:
            raise ValueError("max_weight_norm must be positive")
        self.importance_mask = {}

    def consolidate(self, episodic_buffer: list, optimizer: torch.optim.Optimizer):
        if not episodic_buffer:
            return 0

        was_training = self.model.training
        updates = 0
        try:
            self.model.train()
            for state_x, target_action, reward in episodic_buffer:
                reward = float(reward)
                if not math.isfinite(reward) or reward <= 0.45:
                    continue

                optimizer.zero_grad(set_to_none=True)
                prediction, _ = self.model.cerebellum(state_x)
                loss = F.mse_loss(prediction, target_action.detach())
                if not torch.isfinite(loss):
                    continue
                loss.backward()

                # Gradient-square importance is an online approximation, not
                # a full Fisher-information estimate.
                for name, parameter in self.model.named_parameters():
                    if parameter.grad is None:
                        continue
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
                optimizer.step()
                updates += 1

            if updates:
                with torch.no_grad():
                    for parameter in self.model.parameters():
                        if parameter.dim() >= 2:
                            norm = parameter.norm()
                            if norm > self.max_weight_norm:
                                parameter.mul_(self.max_weight_norm / (norm + 1e-8))
            return updates
        finally:
            self.model.train(was_training)
