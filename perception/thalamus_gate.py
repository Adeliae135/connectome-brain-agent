"""Validity-aware multimodal fusion gate."""
import torch
import torch.nn as nn


class ThalamusAttentionGate(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.screen_proj = nn.Linear(hidden_dim, hidden_dim)
        self.camera_proj = nn.Linear(hidden_dim, hidden_dim)
        self.audio_proj = nn.Linear(hidden_dim, hidden_dim)
        self.spotlight_gate = nn.Linear(hidden_dim * 3, 3)

    def forward(self, screen_emb, camera_emb, audio_emb, prev_state=None, modality_mask=None):
        s, c, a = self.screen_proj(screen_emb), self.camera_proj(camera_emb), self.audio_proj(audio_emb)
        logits = self.spotlight_gate(torch.cat([s, c, a], dim=-1))
        if modality_mask is None:
            valid = torch.ones_like(logits, dtype=torch.bool)
        else:
            if modality_mask.shape != logits.shape:
                raise ValueError(f"modality_mask must have shape {tuple(logits.shape)}")
            valid = modality_mask.to(device=logits.device, dtype=torch.bool)
            if not torch.all(valid.any(dim=-1)):
                raise ValueError("each batch item must contain at least one valid modality")
        weights = torch.softmax(logits.masked_fill(~valid, torch.finfo(logits.dtype).min), dim=-1)
        fused = (weights.unsqueeze(-1) * torch.stack([s, c, a], dim=1)).sum(dim=1)
        if prev_state is None:
            surprise = 1.0
        else:
            if prev_state.shape != fused.shape:
                raise ValueError("prev_state must match fused embedding shape")
            # Keep the scalar API expected by the world-model/action path.
            surprise = torch.linalg.vector_norm(fused - prev_state, dim=-1).mean().item()
        return fused, weights, surprise
