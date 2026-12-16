import torch
import torch.nn as nn
import torch.nn.functional as F
from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory

class NeuromodulatorAndMetabolism(nn.Module):
    """신경조절물질(도파민/노르아드레날린/아세틸콜린) 모드 전환 + 시상하부 에너지 대사 예산 제어"""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.modulator_net = nn.Linear(hidden_dim + 2, 3)  # [explore_gain, focus_gain, compute_budget]

    def forward(self, x: torch.Tensor, vram_ratio: float = 0.8, latency_budget: float = 1.0):
        meta = torch.tensor([[vram_ratio, latency_budget]], device=x.device).expand(x.shape[0], -1)
        signals = torch.sigmoid(self.modulator_net(torch.cat([x, meta], dim=-1)))
        return signals[:, 0:1], signals[:, 1:2], signals[:, 2:3]

class AstrocyteContextBuffer(nn.Module):
    """성상교세포(Astrocyte) 기반 느린 시간척도 전역 문맥·톤 유지 버퍼"""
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
    """좌뇌(논리·기호 Deep) + 우뇌(맥락·공간 Wide) 비대칭 백본 및 뇌량(Corpus Callosum) 교차 통합"""
    def __init__(self, hidden_dim: int, num_experts: int, hcp_adj: torch.Tensor, h01_mask: torch.Tensor):
        super().__init__()
        half_experts = max(2, num_experts // 2)
        self.left_router = HCPConnectomeRouter(hidden_dim, half_experts, top_k=2, hcp_adj=hcp_adj[:half_experts, :half_experts])
        self.left_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half_experts)])

        self.right_router = HCPConnectomeRouter(hidden_dim, half_experts, top_k=2, hcp_adj=hcp_adj[half_experts:, half_experts:])
        self.right_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half_experts)])

        # 뇌량(Corpus Callosum) 양반구 교차 어텐션 게이트
        self.corpus_callosum = nn.Linear(hidden_dim * 2, hidden_dim)
        self.astrocyte = AstrocyteContextBuffer(hidden_dim)
        self.hippocampus = HippocampalFastMemory(hidden_dim)

    def _run_hemisphere(self, h: torch.Tensor, router: nn.Module, experts: nn.ModuleList):
        top_idx, weights = router(h)
        out = torch.zeros_like(h)
        for i in range(top_idx.shape[-1]):
            out += weights[0, i] * experts[top_idx[0, i].item()](h)
        return out

    def forward(self, h: torch.Tensor, surprise: float, focus_gain: torch.Tensor) -> torch.Tensor:
        # 좌반구(2단 깊이 논리) & 우반구(단일 광역 맥락) 비대칭 연산
        left_h = self._run_hemisphere(h, self.left_router, self.left_experts)
        left_h = left_h + 0.5 * self._run_hemisphere(left_h, self.left_router, self.left_experts)
        right_h = self._run_hemisphere(h, self.right_router, self.right_experts)

        # 뇌량 통합 + 아스트로사이트 버퍼 + 해마 실시간 가소성
        merged = torch.tanh(self.corpus_callosum(torch.cat([left_h, right_h], dim=-1))) * focus_gain
        merged = self.astrocyte(h + merged)
        mem = self.hippocampus(merged, surprise_error=surprise)
        out = merged + 0.3 * mem

        # SDR (Sparse Distributed Representation): 상위 5% 뉴런만 활성화
        k = max(1, int(out.shape[-1] * 0.05))
        _, indices = torch.topk(out.abs(), k, dim=-1)
        return out * torch.zeros_like(out).scatter_(-1, indices, 1.0)
