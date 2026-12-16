import copy, torch
import torch.nn as nn

class StructuralPlasticityManager:
    def __init__(self, error_threshold: float = 0.65, max_experts: int = 64, min_experts: int = 4):
        self.error_threshold = error_threshold
        self.max_experts = max_experts
        self.min_experts = min_experts

    def maybe_grow_expert(self, wrapper, recent_surprise: float) -> bool:
        cnt = len(wrapper.experts)
        if recent_surprise < self.error_threshold or cnt >= self.max_experts:
            return False
        new_exp = copy.deepcopy(wrapper.experts[0])
        with torch.no_grad():
            for p in new_exp.parameters():
                p.add_(torch.randn_like(p) * 0.01)
        wrapper.experts.append(new_exp)

        old_p = wrapper.router.router_proj
        new_p = nn.Linear(old_p.in_features, cnt + 1).to(old_p.weight.device)
        with torch.no_grad():
            new_p.weight[:cnt], new_p.bias[:cnt] = old_p.weight, old_p.bias
        wrapper.router.router_proj = new_p

        old_a = wrapper.router.hcp_adj
        new_a = torch.eye(cnt + 1, device=old_a.device) * 0.5
        new_a[:cnt, :cnt] = old_a
        wrapper.router.hcp_adj = new_a
        wrapper.router.synaptic_fatigue = torch.ones(cnt + 1, device=old_a.device)
        return True

    def maybe_prune_expert(self, wrapper) -> bool:
        """시냅스 가지치기(Pruning): 피로도가 전혀 쌓이지 않은(호출 빈도가 가장 낮은) 잉여 전문가 제거"""
        cnt = len(wrapper.experts)
        if cnt <= self.min_experts:
            return False
        fatigue = wrapper.router.synaptic_fatigue
        idle_idx = int(torch.argmax(fatigue).item())
        if fatigue[idle_idx].item() < 0.995:
            return False

        keep = [i for i in range(cnt) if i != idle_idx]
        wrapper.experts = nn.ModuleList([wrapper.experts[i] for i in keep])
        old_p = wrapper.router.router_proj
        new_p = nn.Linear(old_p.in_features, cnt - 1).to(old_p.weight.device)
        with torch.no_grad():
            new_p.weight.copy_(old_p.weight[keep])
            new_p.bias.copy_(old_p.bias[keep])
        wrapper.router.router_proj = new_p
        idx_t = torch.tensor(keep, device=fatigue.device)
        wrapper.router.hcp_adj = wrapper.router.hcp_adj.index_select(0, idx_t).index_select(1, idx_t)
        wrapper.router.synaptic_fatigue = fatigue[idx_t]
        return True
