import torch
import torch.nn as nn
import torch.nn.functional as F

class SleepConsolidator:
    def __init__(self, brain_model: nn.Module, rigidity: float = 0.92, max_weight_norm: float = 2.5):
        self.model = brain_model
        self.rigidity = rigidity
        self.max_weight_norm = max_weight_norm
        self.importance_mask = {}

    def consolidate(self, episodic_buffer: list, optimizer: torch.optim.Optimizer):
        if not episodic_buffer:
            return
        was_training = self.model.training
        self.model.train()
        # [LOCAL-GPU TODO]: 로컬 GPU에서는 수면 시 로컬 LLM(Qwen/Llama 3B~7B) Teacher 모델을 함께 띄워
        # 낮 동안 실패했던 추론 로그에 대해 지식 증류(KL-Divergence Distillation)를 수행하도록 확장하세요.
        for state_x, target_action, reward in episodic_buffer:
            if reward <= 0.45:
                continue
            optimizer.zero_grad()
            cereb_pred, _ = self.model.cerebellum(state_x)
            loss = F.mse_loss(cereb_pred, target_action.detach())
            loss.backward()

            # 메타가소성(Metaplasticity): Fisher Information(기울기 제곱 누적) 기반 중요 시냅스 자동 경화 보호
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    grad_sq = param.grad.detach().pow(2)
                    if name not in self.importance_mask or self.importance_mask[name].shape != param.shape:
                        self.importance_mask[name] = torch.clamp(grad_sq, 0.0, 1.0)
                    else:
                        self.importance_mask[name] = torch.clamp(0.9 * self.importance_mask[name] + 0.1 * grad_sq, 0.0, 1.0)
                    param.grad *= (1.0 - self.rigidity * self.importance_mask[name])
            optimizer.step()

        # 시냅스 항상성 재조정(Synaptic Homeostasis)
        with torch.no_grad():
            for _, param in self.model.named_parameters():
                if param.dim() >= 2:
                    norm = param.norm()
                    if norm > self.max_weight_norm:
                        param.mul_(self.max_weight_norm / (norm + 1e-8))
        self.model.train(was_training)
