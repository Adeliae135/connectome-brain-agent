import torch
import torch.nn as nn
import torch.nn.functional as F

from core.neural_state import RouterState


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

    def forward_with_activity(self, x: torch.Tensor):
        """Return output plus pre/post analog activities for explicit event encoding.

        The returned activities are observations only; this method does not
        create spikes, mutate synapses, or alter the normal forward state.
        """
        wi = self.w_in.abs() * self.h01_mask
        wo = self.w_out.abs() * self.h01_mask.t()
        if self.use_ternary:
            wi = ste_ternary_quantize(wi)
            wo = ste_ternary_quantize(wo)
        hidden = F.silu(F.linear(x, wi)) * torch.tanh(self.gate(x))
        output = F.linear(hidden, wo)
        return output, x, hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _, _ = self.forward_with_activity(x)
        return output


class HCPConnectomeRouter(nn.Module):
    """Stateless router; activity-dependent fatigue is carried by RouterState."""

    def __init__(
        self, hidden_dim: int, num_experts: int, top_k: int,
        hcp_adj: torch.Tensor, fatigue_decay: float = 0.85,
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
        self.num_experts = int(num_experts)
        self.top_k = max(1, int(top_k))
        self.fatigue_decay = float(fatigue_decay)
        self.router_proj = nn.Linear(hidden_dim, num_experts)
        self.register_buffer("hcp_adj", hcp_adj.to(dtype=torch.float32))

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> RouterState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        param = self.router_proj.weight
        return RouterState(torch.ones(
            batch_size, self.num_experts,
            device=device or param.device, dtype=dtype or param.dtype,
        ))

    def route(self, x: torch.Tensor, state: RouterState):
        if x.ndim != 2:
            raise ValueError("router input must have shape [batch, hidden]")
        expected = (x.shape[0], self.num_experts)
        if tuple(state.fatigue.shape) != expected:
            raise ValueError(f"router fatigue state must have shape {expected}")
        if state.fatigue.device != x.device:
            raise ValueError("router state and input must be on the same device")
        adjacency_bias = self.hcp_adj.mean(dim=0).to(dtype=x.dtype, device=x.device)
        fatigue = state.fatigue.to(dtype=x.dtype)
        logits = (self.router_proj(x) + adjacency_bias) * fatigue
        top_vals, top_idx = torch.topk(logits, min(self.top_k, self.num_experts), dim=-1)
        return top_idx, F.softmax(top_vals, dim=-1)

    def update_state(self, state: RouterState, top_idx: torch.Tensor) -> RouterState:
        if top_idx.ndim != 2 or top_idx.shape[0] != state.fatigue.shape[0]:
            raise ValueError("top_idx must have shape [batch, top_k]")
        used = torch.zeros_like(state.fatigue)
        used.scatter_add_(1, top_idx.to(device=used.device), torch.ones_like(top_idx, dtype=used.dtype, device=used.device))
        used.clamp_(max=1.0)
        recovery = (1.0 - self.fatigue_decay) * 0.1
        next_fatigue = state.fatigue * (1.0 - 0.15 * used) + recovery
        return RouterState(next_fatigue.clamp(0.3, 1.0))

    def forward(
        self, x: torch.Tensor, state: RouterState | None = None, *,
        update_state: bool = False, return_state: bool = False,
    ):
        # No state is stored on the module. The no-state form is a stateless
        # compatibility path and intentionally does not accumulate fatigue.
        if state is None:
            state = self.initial_state(x.shape[0], device=x.device, dtype=x.dtype)
        top_idx, weights = self.route(x, state)
        if return_state or update_state:
            next_state = self.update_state(state, top_idx) if update_state else state
            return top_idx, weights, next_state
        return top_idx, weights
