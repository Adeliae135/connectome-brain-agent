import torch
import torch.nn as nn

from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory


class NeuromodulatorAndMetabolism(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.modulator_net = nn.Linear(hidden_dim + 2, 3)

    def forward(self, x: torch.Tensor, vram_ratio: float = 0.8, latency_budget: float = 1.0):
        meta = x.new_tensor([vram_ratio, latency_budget]).expand(x.shape[0], -1)
        signals = torch.sigmoid(self.modulator_net(torch.cat([x, meta], dim=-1)))
        return signals[:, 0:1], signals[:, 1:2], signals[:, 2:3]


class AstrocyteContextBuffer(nn.Module):
    def __init__(self, hidden_dim: int, decay: float = 0.96):
        super().__init__()
        self.decay = decay
        self.register_buffer("glia_state", torch.zeros(1, hidden_dim))
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = x.detach().mean(dim=0, keepdim=True)
        with torch.no_grad():
            self.glia_state.mul_(self.decay).add_(context.to(self.glia_state), alpha=1.0 - self.decay)
        glia = self.glia_state.to(device=x.device, dtype=x.dtype).expand_as(x)
        mod = torch.sigmoid(self.gate(torch.cat([x, glia], dim=-1)))
        return x * mod + 0.15 * glia


class HemisphericDualCortex(nn.Module):
    def __init__(\n        self,\n        hidden_dim: int,\n        num_experts: int,\n        hcp_adj: torch.Tensor,\n        h01_mask: torch.Tensor,\n        top_k: int = 2,\n        fatigue_decay: float = 0.85,\n        memory_lr: float = 0.01,\n    ):\n        super().__init__()\n        if num_experts < 4 or num_experts % 2:\n            raise ValueError("num_experts must be an even number >= 4")\n        half = num_experts // 2\n        if hcp_adj.shape[0] < num_experts or hcp_adj.shape[1] < num_experts:\n            raise ValueError("hcp_adj is smaller than num_experts")\n        self.left_router = HCPConnectomeRouter(\n            hidden_dim, half, top_k=top_k, hcp_adj=hcp_adj[:half, :half], fatigue_decay=fatigue_decay\n        )
        self.left_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.right_router = HCPConnectomeRouter(\n            hidden_dim, half, top_k=top_k, hcp_adj=hcp_adj[half:num_experts, half:num_experts], fatigue_decay=fatigue_decay\n        )
        self.right_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.corpus_callosum = nn.Linear(hidden_dim * 2, hidden_dim)
        self.astrocyte = AstrocyteContextBuffer(hidden_dim)
        self.hippocampus = HippocampalFastMemory(hidden_dim, lr=memory_lr)

    @staticmethod
    def _run_hemisphere(
        h: torch.Tensor,
        router: nn.Module,
        experts: nn.ModuleList,
        explore_gain: torch.Tensor,
    ) -> torch.Tensor:
        if len(experts) == 0:
            raise RuntimeError("A hemisphere must contain at least one expert.")

        routed_input = h
        if router.training and explore_gain is not None:
            routed_input = h + torch.randn_like(h) * (0.05 * explore_gain)

        top_idx, weights = router(routed_input)
        if top_idx.shape != weights.shape or top_idx.shape[0] != h.shape[0]:
            raise RuntimeError(
                f"Invalid router output: indices={tuple(top_idx.shape)}, "
                f"weights={tuple(weights.shape)}, input={tuple(h.shape)}"
            )

        # Each row is an independent token/sample. Never reuse row zero's route
        # for the rest of the batch.
        out = torch.zeros_like(h)
        for expert_idx, expert in enumerate(experts):
            selected = top_idx.eq(expert_idx)
            row_mask = selected.any(dim=-1)
            if not torch.any(row_mask):
                continue
            route_weight = (weights * selected.to(weights.dtype)).sum(dim=-1, keepdim=True)
            expert_out = expert(h[row_mask])
            out[row_mask] = out[row_mask] + route_weight[row_mask] * expert_out
        return out

    def forward(
        self,
        h: torch.Tensor,
        surprise: float,
        focus_gain: torch.Tensor,
        explore_gain: torch.Tensor = None,
    ) -> torch.Tensor:
        if explore_gain is None:
            explore_gain = torch.zeros_like(focus_gain)
        boost = explore_gain * (1.0 + float(surprise))
        lh = self._run_hemisphere(h, self.left_router, self.left_experts, boost)
        lh = lh + 0.5 * self._run_hemisphere(lh, self.left_router, self.left_experts, boost)
        rh = self._run_hemisphere(h, self.right_router, self.right_experts, boost)
        merged = torch.tanh(self.corpus_callosum(torch.cat([lh, rh], dim=-1))) * focus_gain
        merged = self.astrocyte(h + merged)
        out = merged + 0.3 * self.hippocampus(merged, surprise_error=surprise)
        k = max(1, int(out.shape[-1] * 0.05))
        _, indices = torch.topk(out.abs(), k, dim=-1)
        mask = torch.zeros_like(out).scatter_(-1, indices, 1.0)
        return out * mask
