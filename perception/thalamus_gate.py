"""Validity-aware multimodal attention gate."""
from __future__ import annotations

import torch
import torch.nn as nn


class ThalamusAttentionGate(nn.Module):
    """Fuse screen, camera, and audio embeddings while excluding invalid inputs.

    modality_mask columns are [screen, camera, audio]. Invalid embeddings are
    removed before both attention scoring and fusion, so they cannot influence
    valid modalities through the attention network.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.screen_proj = nn.Linear(hidden_dim, hidden_dim)
        self.camera_proj = nn.Linear(hidden_dim, hidden_dim)
        self.audio_proj = nn.Linear(hidden_dim, hidden_dim)
        self.spotlight_gate = nn.Linear(hidden_dim * 3, 3)

    def forward(
        self,
        screen_emb: torch.Tensor,
        camera_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        prev_state: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
    ):
        if (
            screen_emb.ndim != 2
            or camera_emb.shape != screen_emb.shape
            or audio_emb.shape != screen_emb.shape
        ):
            raise ValueError(
                "all modality embeddings must share shape [batch, hidden_dim]"
            )
        if (
            screen_emb.device != camera_emb.device
            or screen_emb.device != audio_emb.device
        ):
            raise ValueError("all modality embeddings must share a device")
        if (
            screen_emb.dtype != camera_emb.dtype
            or screen_emb.dtype != audio_emb.dtype
        ):
            raise ValueError("all modality embeddings must share a dtype")
        if not screen_emb.is_floating_point():
            raise TypeError("modality embeddings must use a floating-point dtype")

        batch_size = screen_emb.shape[0]
        if modality_mask is None:
            valid = torch.ones(
                (batch_size, 3), device=screen_emb.device, dtype=torch.bool
            )
        else:
            if modality_mask.shape != (batch_size, 3):
                raise ValueError("modality_mask must have shape [batch, 3]")
            if modality_mask.device != screen_emb.device:
                raise ValueError("modality_mask must share embedding device")
            valid = modality_mask.to(dtype=torch.bool)
            if not torch.all(valid.any(dim=-1)):
                raise ValueError(
                    "each batch item must contain at least one valid modality"
                )

        projected = torch.stack(
            (
                self.screen_proj(screen_emb),
                self.camera_proj(camera_emb),
                self.audio_proj(audio_emb),
            ),
            dim=1,
        )
        # Mask before attention scoring as well as before weighted fusion.
        # Otherwise an invalid modality can still alter the logits of valid
        # modalities through the concatenated spotlight_gate input.
        masked_projected = projected.masked_fill(~valid.unsqueeze(-1), 0.0)
        logits = self.spotlight_gate(masked_projected.flatten(start_dim=1))
        weights = torch.softmax(
            logits.masked_fill(~valid, torch.finfo(logits.dtype).min), dim=-1
        )
        fused = (weights.unsqueeze(-1) * masked_projected).sum(dim=1)

        if prev_state is None:
            surprise = 1.0
        else:
            if prev_state.shape != fused.shape:
                raise ValueError("prev_state must match fused embedding shape")
            if (
                prev_state.device != fused.device
                or prev_state.dtype != fused.dtype
            ):
                raise ValueError(
                    "prev_state must match fused embedding device and dtype"
                )
            surprise = (
                torch.linalg.vector_norm(fused - prev_state, dim=-1).mean().item()
            )
        return fused, weights, surprise

    def forward_spiking(self, screen_emb, camera_emb, audio_emb, *,
                        modality_mask, circuit_gate, session_id, initial_state=None):
        """Explicit offline fixed-circuit research path; normal forward is unchanged.

        Returns a separate SpikingGateResult with actual circuit-derived fusion
        or an explicit abstention, plus caller-owned channel state. No default
        agent, daemon, or action path selects this method automatically.
        """
        from perception.spiking_thalamic_gate import FixedSpikingThalamicGate

        if not isinstance(circuit_gate, FixedSpikingThalamicGate):
            raise TypeError("expected FixedSpikingThalamicGate")
        return circuit_gate.advance(
            self, (screen_emb, camera_emb, audio_emb), modality_mask,
            session_id=session_id, initial_state=initial_state,
        )
