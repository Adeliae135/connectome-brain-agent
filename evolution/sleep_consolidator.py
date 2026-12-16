import torch
import torch.nn as nn
import torch.nn.functional as F

class SleepConsolidator:
    def __init__(self, brain_model: nn.Module, rigidity: float = 0.92):
        self.model = brain_model
        self.rigidity = rigidity
        self.importance_mask = {}

    def consolidate(self, episodic_buffer: list, optimizer: torch.optim.Optimizer):
        if not episodic_buffer:
            return
        self.model.train()
        for state_x, target_action, reward in episodic_buffer:
            if reward <= 0.5:
                continue
            optimizer.zero_grad()
            cereb_pred, _ = self.model.cerebellum(state_x)
            loss = F.mse_loss(cereb_pred, target_action.detach())
            loss.backward()
            for name, param in self.model.named_parameters():
                if param.grad is not None and name in self.importance_mask:
                    param.grad *= (1.0 - self.rigidity * self.importance_mask[name])
            optimizer.step()
        self.model.eval()
