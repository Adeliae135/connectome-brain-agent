import torch
import torch.nn as nn
import torch.nn.functional as F

class SleepConsolidator:
    """수면 기억 공고화 + 소뇌 지식 증류 + 메타가소성 보호 + 시냅스 항상성 재조정(Homeostasis)"""
    def __init__(self, brain_model: nn.Module, rigidity: float = 0.92, max_weight_norm: float = 2.5):
        self.model = brain_model
        self.rigidity = rigidity
        self.max_weight_norm = max_weight_norm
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

            # 1. 메타가소성(Metaplasticity): 중요 파라미터 경화 보호
            for name, param in self.model.named_parameters():
                if param.grad is not None and name in self.importance_mask:
                    param.grad *= (1.0 - self.rigidity * self.importance_mask[name])
            optimizer.step()

        # 2. 시냅스 항상성 재조정(Synaptic Homeostasis): 장기 진화 시 가중치 폭발/붕괴 방지
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.dim() >= 2:
                    norm = param.norm()
                    if norm > self.max_weight_norm:
                        param.mul_(self.max_weight_norm / (norm + 1e-8))
        self.model.eval()
