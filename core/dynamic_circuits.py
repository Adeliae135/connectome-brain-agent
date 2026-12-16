import torch
import torch.nn as nn
import torch.nn.functional as F

class HippocampalFastMemory(nn.Module):
    def __init__(self, hidden_dim: int, lr: float = 0.01):
        super().__init__()
        self.lr = lr
        self.register_buffer("fast_weights", torch.zeros(hidden_dim, hidden_dim))
        self.key_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, surprise_error: float = 0.0) -> torch.Tensor:
        k = F.normalize(self.key_proj(x), dim=-1)
        v = self.val_proj(x)
        mem_out = torch.matmul(k, self.fast_weights)
        eff_lr = self.lr * (1.0 + surprise_error * 2.0)
        delta_w = torch.einsum("...i,...j->ij", k.detach(), v.detach()) / max(x.shape[0], 1)
        self.fast_weights = torch.clamp(0.99 * self.fast_weights + eff_lr * delta_w, -1.0, 1.0)
        return mem_out

class CerebellumFastTrack(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, action_dim)
        )
        self.confidence_head = nn.Linear(hidden_dim // 4, 1)

    def forward(self, x: torch.Tensor):
        feat = self.net[1](self.net[0](x))
        return self.net[2](feat), torch.sigmoid(self.confidence_head(feat))
