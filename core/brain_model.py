import torch
import torch.nn as nn
from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory

class NeuromodulatorAndMetabolism(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.modulator_net = nn.Linear(hidden_dim + 2, 3)

    def forward(self, x: torch.Tensor, vram_ratio: float = 0.8, latency_budget: float = 1.0):
        meta = torch.tensor([[vram_ratio, latency_budget]], device=x.device).expand(x.shape[0], -1)
        signals = torch.sigmoid(self.modulator_net(torch.cat([x, meta], dim=-1)))
        return signals[:, 0:1], signals[:, 1:2], signals[:, 2:3]

class AstrocyteContextBuffer(nn.Module):
    def __init__(self, hidden_dim: int, decay: float = 0.96):
        super().__init__()
        self.decay = decay
        self.register_buffer("glia_state", torch.zeros(1, hidden_dim))
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.glia_state = self.decay * self.glia_state + (1.0 - self.decay) * x.detach().mean(dim=0, keepdim=True)
        mod = torch.sigmoid(self.gate(torch.cat([x, self.glia_state.expand_as(x)], dim=-1)))
        return x * mod + 0.15 * self.glia_state

class HemisphericDualCortex(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int, hcp_adj: torch.Tensor, h01_mask: torch.Tensor):
        super().__init__()
        half = max(2, num_experts // 2)
        self.left_router = HCPConnectomeRouter(hidden_dim, half, top_k=2, hcp_adj=hcp_adj[:half, :half])
        self.left_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.right_router = HCPConnectomeRouter(hidden_dim, half, top_k=2, hcp_adj=hcp_adj[half:, half:])
        self.right_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.corpus_callosum = nn.Linear(hidden_dim * 2, hidden_dim)
        self.astrocyte = AstrocyteContextBuffer(hidden_dim)
        self.hippocampus = HippocampalFastMemory(hidden_dim)

    def _run_hemisphere(self, h: torch.Tensor, router: nn.Module, experts: nn.ModuleList, explore_gain: torch.Tensor):
        noisy_h = h + torch.randn_like(h) * (0.05 * explore_gain) if not self.training else h
        top_idx, weights = router(noisy_h)
        out = torch.zeros_like(h)
        for i in range(top_idx.shape[-1]):
            out += weights[0, i] * experts[top_idx[0, i].item()](h)
        return out

    def forward(self, h: torch.Tensor, surprise: float, focus_gain: torch.Tensor, explore_gain: torch.Tensor = None) -> torch.Tensor:
        if explore_gain is None:
            explore_gain = torch.zeros_like(focus_gain)
        boost = explore_gain * (1.0 + surprise)
        lh = self._run_hemisphere(h, self.left_router, self.left_experts, boost)
        lh = lh + 0.5 * self._run_hemisphere(lh, self.left_router, self.left_experts, boost)
        rh = self._run_hemisphere(h, self.right_router, self.right_experts, boost)
        merged = torch.tanh(self.corpus_callosum(torch.cat([lh, rh], dim=-1))) * focus_gain
        merged = self.astrocyte(h + merged)
        out = merged + 0.3 * self.hippocampus(merged, surprise_error=surprise)
        k = max(1, int(out.shape[-1] * 0.05))
        _, indices = torch.topk(out.abs(), k, dim=-1)
        return out * torch.zeros_like(out).scatter_(-1, indices, 1.0)
