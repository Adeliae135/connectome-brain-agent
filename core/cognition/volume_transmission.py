import torch
import torch.nn as nn

class VolumeTransmissionField(nn.Module):
    """비시냅스 부피 전달: 3D 공간상 인접 클러스터 간 국소 평균장(NO/확산 신호) 공유"""
    def __init__(self, hidden_dim: int, kernel_size: int = 5):
        super().__init__()
        self.diffuser = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.constant_(self.diffuser.weight, 1.0 / kernel_size)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # [B, D] -> [B, 1, D] 인접 뉴런 차원 간 국소 확산 동기화
        diffused = self.diffuser(h.unsqueeze(1)).squeeze(1)
        return h + torch.tanh(self.alpha) * diffused
