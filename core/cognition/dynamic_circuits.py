import torch
import torch.nn as nn
import torch.nn.functional as F

from core.neural_state import HippocampalMemoryState


class HippocampalFastMemory(nn.Module):
    """Fast associative memory whose mutable weights belong to a stream state."""

    def __init__(self, hidden_dim: int, lr: float = 0.01, decay: float = 0.99):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        if lr < 0:
            raise ValueError("lr must be non-negative")
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be between 0 and 1")
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.decay = float(decay)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> HippocampalMemoryState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        param = self.key_proj.weight
        device = device or param.device
        dtype = dtype or param.dtype
        return HippocampalMemoryState(torch.zeros(
            batch_size, self.hidden_dim, self.hidden_dim, device=device, dtype=dtype
        ))

    def _validate(self, x: torch.Tensor, state: HippocampalMemoryState) -> None:
        if x.ndim != 2 or x.shape[-1] != self.hidden_dim:
            raise ValueError(f"x must have shape [batch, {self.hidden_dim}]")
        expected = (x.shape[0], self.hidden_dim, self.hidden_dim)
        if tuple(state.fast_weights.shape) != expected:
            raise ValueError(f"memory state must have shape {expected}")
        if state.fast_weights.device != x.device:
            raise ValueError("memory state and input must be on the same device")

    def read(self, x: torch.Tensor, state: HippocampalMemoryState) -> torch.Tensor:
        self._validate(x, state)
        keys = F.normalize(self.key_proj(x), dim=-1)
        return torch.bmm(keys.unsqueeze(1), state.fast_weights).squeeze(1)

    def update(
        self, x: torch.Tensor, state: HippocampalMemoryState, surprise_error: float = 0.0
    ) -> HippocampalMemoryState:
        self._validate(x, state)
        keys = F.normalize(self.key_proj(x.detach()), dim=-1)
        values = self.val_proj(x.detach())
        # Surprise modulation is bounded to prevent unstable one-step writes.
        surprise = max(0.0, min(float(surprise_error), 2.0))
        effective_lr = self.lr * (1.0 + surprise)
        delta = torch.einsum("bi,bj->bij", keys, values)
        weights = self.decay * state.fast_weights + effective_lr * delta
        return HippocampalMemoryState(weights.clamp(-1.0, 1.0))

    def forward(
        self, x: torch.Tensor, state: HippocampalMemoryState, *,
        update_state: bool = False, surprise_error: float = 0.0,
    ):
        output = self.read(x, state)
        if not update_state:
            return output
        return output, self.update(x, state, surprise_error)


class CerebellumFastTrack(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        intermediate = max(1, hidden_dim // 4)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, intermediate),
            nn.GELU(),
            nn.Linear(intermediate, action_dim)
        )
        self.confidence_head = nn.Linear(intermediate, 1)

    def forward(self, x: torch.Tensor):
        feat = self.net[1](self.net[0](x))
        return self.net[2](feat), torch.sigmoid(self.confidence_head(feat))
