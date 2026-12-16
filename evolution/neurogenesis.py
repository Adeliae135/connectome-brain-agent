import copy
import torch
import torch.nn as nn

class StructuralPlasticityManager:
    """예측 오차가 지속될 때 새로운 전문가를 복제·증설(Neurogenesis)하고 비활성 모듈을 가지치기"""
    def __init__(self, error_threshold: float = 0.65, max_experts: int = 64):
        self.error_threshold = error_threshold
        self.max_experts = max_experts

    def maybe_grow_expert(self, agent: nn.Module, recent_surprise: float) -> bool:
        current_count = len(agent.experts)
        if recent_surprise < self.error_threshold or current_count >= self.max_experts:
            return False

        # 가장 활성도가 높은 기존 허브 전문가를 복제하고 미세 노이즈를 더해 기능 분화
        new_expert = copy.deepcopy(agent.experts[0])
        with torch.no_grad():
            for p in new_expert.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        agent.experts.append(new_expert)

        # 라우터 출력 차원 및 HCP 인접 행렬 확장
        old_proj = agent.router.router_proj
        new_proj = nn.Linear(old_proj.in_features, current_count + 1).to(old_proj.weight.device)
        with torch.no_grad():
            new_proj.weight[:current_count] = old_proj.weight
            new_proj.bias[:current_count] = old_proj.bias
        agent.router.router_proj = new_proj

        old_adj = agent.router.hcp_adj
        new_adj = torch.eye(current_count + 1, device=old_adj.device) * 0.5
        new_adj[:current_count, :current_count] = old_adj
        agent.router.hcp_adj = new_adj
        agent.router.synaptic_fatigue = torch.ones(current_count + 1, device=old_adj.device)
        return True
