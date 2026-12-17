import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_ternary_quantize(w: torch.Tensor) -> torch.Tensor:
    """Straight-through ternary quantization with a stable per-tensor scale."""
    scale = w.abs().mean().clamp(min=1e-6)
    quantized = torch.round(w / scale).clamp(-1.0, 1.0) * scale
    return w + (quantized - w).detach()


class H01MicroExpert(nn.Module):
    def __init__(self, hidden_dim: int, h01_mask: torch.Tensor, use_ternary: bool = True):
        super().__init__()
        if h01_mask.ndim != 2 or tuple(h01_mask.shape) != (hidden_dim, hidden_dim):
            raise ValueError(
                f"h01_mask must have shape {(hidden_dim, hidden_dim)}, got {tuple(h01_mask.shape)}"
            )
        self.use_ternary = use_ternary
        self.register_buffer("h01_mask", h01_mask.to(dtype=torch.float32))
        self.w_in = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.w_out = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.02)
        self.gate = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The signed connectome mask fixes E/I polarity. Learn only synaptic
        # magnitude; abs() must never be applied to the signed mask itself.
        wi = self.w_in.abs() * self.h01_mask
        wo = self.w_out.abs() * self.h01_mask.t()
        if self.use_ternary:
            wi = ste_ternary_quantize(wi)
            wo = ste_ternary_quantize(wo)
        hidden = F.silu(F.linear(x, wi)) * torch.tanh(self.gate(x))
        return F.linear(hidden, wo)


class HCPConnectomeRouter(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        hcp_adj: torch.Tensor,
        fatigue_decay: float = 0.85,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be at least 1")
        if hcp_adj.ndim != 2 or tuple(hcp_adj.shape) != (num_experts, num_experts):
            raise ValueError(
                f"hcp_adj must have shape {(num_experts, num_experts)}, got {tuple(hcp_adj.shape)}"
            )
        if not 0.0 <= float(fatigue_decay) <= 1.0:
            raise ValueError("fatigue_decay must be between 0 and 1")
        self.top_k = max(1, int(top_k))
        self.fatigue_decay = float(fatigue_decay)
        self.router_proj = nn.Linear(hidden_dim, num_experts)
        self.register_buffer("hcp_adj", hcp_adj.to(dtype=torch.float32))
        self.register_buffer("synaptic_fatigue", torch.ones(num_experts))

    def forward(self, x: torch.Tensor):
        k = min(self.top_k, self.router_proj.out_features)
        adjacency_bias = self.hcp_adj.mean(dim=0).to(dtype=x.dtype, device=x.device)
        fatigue = self.synaptic_fatigue.to(dtype=x.dtype, device=x.device)
        logits = (self.router_proj(x) + adjacency_bias) * fatigue
        top_vals, top_idx = torch.topk(logits, k, dim=-1)
        weights = F.softmax(top_vals, dim=-1)

        # Fatigue is activity-dependent and must evolve in both train and eval
        # modes. Keep this state update outside autograd.
        with torch.no_grad():
            used = torch.zeros_like(self.synaptic_fatigue)
            used.scatter_add_(
                0,
                top_idx.detach().reshape(-1).to(used.device),
                torch.ones(top_idx.numel(), device=used.device, dtype=used.dtype),
            )
            used.clamp_(max=1.0)
            recovery = (1.0 - self.fatigue_decay) * 0.1
            self.synaptic_fatigue.mul_(1.0 - 0.15 * used).add_(recovery)
            self.synaptic_fatigue.clamp_(0.3, 1.0)
        return top_idx, weights
