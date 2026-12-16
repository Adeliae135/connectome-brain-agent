import torch
import torch.nn as nn
import torch.nn.functional as F

class H01MicroExpert(nn.Module):
    def __init__(self, hidden_dim: int, h01_mask: torch.Tensor):
        super().__init__()
        self.register_buffer("h01_mask", h01_mask)
        self.w_in = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.w_out = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.gate = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(F.linear(x, self.w_in * self.h01_mask)) * torch.tanh(self.gate(x))
        return F.linear(h, self.w_out * self.h01_mask.t())

class HCPConnectomeRouter(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, hcp_adj: torch.Tensor, fatigue_decay: float = 0.85):
        super().__init__()
        self.top_k = top_k
        self.fatigue_decay = fatigue_decay
        self.router_proj = nn.Linear(hidden_dim, num_experts)
        self.register_buffer("hcp_adj", hcp_adj)
        self.register_buffer("synaptic_fatigue", torch.ones(num_experts))

    def forward(self, x: torch.Tensor):
        adjusted_logits = (self.router_proj(x) + self.hcp_adj.mean(dim=0)) * self.synaptic_fatigue
        top_vals, top_idx = torch.topk(adjusted_logits, self.top_k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)
        if not self.training:
            used_mask = torch.zeros_like(self.synaptic_fatigue).scatter_(0, top_idx.view(-1), 1.0)
            self.synaptic_fatigue = torch.clamp(
                self.synaptic_fatigue * (1.0 - 0.15 * used_mask) + (1.0 - self.fatigue_decay) * 0.1,
                min=0.3, max=1.0
            )
        return top_idx, weights
