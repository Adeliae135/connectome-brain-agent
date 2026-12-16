import torch
import torch.nn as nn

class ThalamusAttentionGate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.screen_proj = nn.Linear(hidden_dim, hidden_dim)
        self.camera_proj = nn.Linear(hidden_dim, hidden_dim)
        self.audio_proj = nn.Linear(hidden_dim, hidden_dim)
        self.spotlight_gate = nn.Linear(hidden_dim * 3, 3)

    def forward(self, screen_emb, camera_emb, audio_emb, prev_state=None):
        s, c, a = self.screen_proj(screen_emb), self.camera_proj(camera_emb), self.audio_proj(audio_emb)
        weights = torch.softmax(self.spotlight_gate(torch.cat([s, c, a], dim=-1)), dim=-1)
        fused = weights[:, 0:1] * s + weights[:, 1:2] * c + weights[:, 2:3] * a
        surprise = torch.norm(fused - prev_state, dim=-1).mean().item() if prev_state is not None else 1.0
        return fused, weights, surprise
