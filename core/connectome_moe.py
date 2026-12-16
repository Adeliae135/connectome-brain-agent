import torch
import torch.nn as nn
import torch.nn.functional as F

def ste_ternary_quantize(w: torch.Tensor) -> torch.Tensor:
    """1.58-bit BitNet 방식(-1, 0, +1) STE 양자화: 순전파는 이산 시냅스, 역전파는 연속 기울기 유지"""
    scale = w.abs().mean().clamp(min=1e-6)
    w_ternary = torch.round(w / scale).clamp(-1.0, 1.0) * scale
    return w + (w_ternary - w).detach()

class H01MicroExpert(nn.Module):
    def __init__(self, hidden_dim: int, h01_mask: torch.Tensor, use_ternary: bool = True):
        super().__init__()
        self.use_ternary = use_ternary
        self.register_buffer("h01_mask", h01_mask)
        self.w_in = nn.Parameter(torch.randn(hidden_dim, hidden_dim).abs() * 0.02)
        self.w_out = nn.Parameter(torch.randn(hidden_dim, hidden_dim).abs() * 0.02)
        self.gate = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wi = self.w_in.abs() * self.h01_mask
        wo = self.w_out.abs() * self.h01_mask.t()
        if self.use_ternary:
            wi, wo = ste_ternary_quantize(wi), ste_ternary_quantize(wo)
        h = F.silu(F.linear(x, wi)) * torch.tanh(self.gate(x))
        return F.linear(h, wo)

class HCPConnectomeRouter(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, hcp_adj: torch.Tensor, fatigue_decay: float = 0.85):
        super().__init__()
        self.top_k, self.fatigue_decay = top_k, fatigue_decay
        self.router_proj = nn.Linear(hidden_dim, num_experts)
        self.register_buffer("hcp_adj", hcp_adj)
        self.register_buffer("synaptic_fatigue", torch.ones(num_experts))

    def forward(self, x: torch.Tensor):
        k = min(self.top_k, self.router_proj.out_features)
        logits = (self.router_proj(x) + self.hcp_adj.mean(dim=0)) * self.synaptic_fatigue
        top_vals, top_idx = torch.topk(logits, k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)
        if not self.training:
            used = torch.zeros_like(self.synaptic_fatigue).scatter_(0, top_idx.view(-1), 1.0)
            self.synaptic_fatigue = torch.clamp(self.synaptic_fatigue * (1.0 - 0.15 * used) + (1.0 - self.fatigue_decay) * 0.1, 0.3, 1.0)
        return top_idx, weights
