import torch
import torch.nn as nn

from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory
from core.neural_state import AstrocyteState, CortexState, HippocampalMemoryState, RouterState


class NeuromodulatorAndMetabolism(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.modulator_net = nn.Linear(hidden_dim + 2, 3)

    def forward(self, x: torch.Tensor, vram_ratio: float = 0.8, latency_budget: float = 1.0):
        meta = x.new_tensor([vram_ratio, latency_budget]).expand(x.shape[0], -1)
        signals = torch.sigmoid(self.modulator_net(torch.cat([x, meta], dim=-1)))
        return signals[:, 0:1], signals[:, 1:2], signals[:, 2:3]


class AstrocyteContextBuffer(nn.Module):
    """Astrocyte-like context modulation with caller-owned temporal state."""

    def __init__(self, hidden_dim: int, decay: float = 0.96):
        super().__init__()
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be between 0 and 1")
        self.decay = float(decay)
        self.hidden_dim = int(hidden_dim)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> AstrocyteState:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        param = self.gate.weight
        return AstrocyteState(torch.zeros(
            batch_size, self.hidden_dim,
            device=device or param.device, dtype=dtype or param.dtype,
        ))

    def forward(
        self, x: torch.Tensor, state: AstrocyteState, *, update_state: bool = False
    ):
        if x.ndim != 2 or tuple(state.context.shape) != tuple(x.shape):
            raise ValueError("astrocyte input and state must have matching [batch, hidden] shapes")
        if state.context.device != x.device:
            raise ValueError("astrocyte state and input must be on the same device")
        glia = state.context.to(dtype=x.dtype)
        mod = torch.sigmoid(self.gate(torch.cat([x, glia], dim=-1)))
        output = x * mod + 0.15 * glia
        if not update_state:
            return output
        next_context = self.decay * glia + (1.0 - self.decay) * x.detach()
        return output, AstrocyteState(next_context)


class HemisphericDualCortex(nn.Module):
    def __init__(
        self, hidden_dim: int, num_experts: int, hcp_adj: torch.Tensor,
        h01_mask: torch.Tensor, top_k: int = 2,
        fatigue_decay: float = 0.85, memory_lr: float = 0.01,
    ):
        super().__init__()
        if num_experts < 4 or num_experts % 2:
            raise ValueError("num_experts must be an even number >= 4")
        half = num_experts // 2
        if hcp_adj.shape[0] < num_experts or hcp_adj.shape[1] < num_experts:
            raise ValueError("hcp_adj is smaller than num_experts")
        self.hidden_dim = hidden_dim
        self.left_router = HCPConnectomeRouter(
            hidden_dim, half, top_k=top_k, hcp_adj=hcp_adj[:half, :half],
            fatigue_decay=fatigue_decay,
        )
        self.left_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.right_router = HCPConnectomeRouter(
            hidden_dim, half, top_k=top_k, hcp_adj=hcp_adj[half:num_experts, half:num_experts],
            fatigue_decay=fatigue_decay,
        )
        self.right_experts = nn.ModuleList([H01MicroExpert(hidden_dim, h01_mask) for _ in range(half)])
        self.corpus_callosum = nn.Linear(hidden_dim * 2, hidden_dim)
        self.astrocyte = AstrocyteContextBuffer(hidden_dim)
        self.hippocampus = HippocampalFastMemory(hidden_dim, lr=memory_lr)

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> CortexState:
        return CortexState(
            self.left_router.initial_state(batch_size, device=device, dtype=dtype),
            self.right_router.initial_state(batch_size, device=device, dtype=dtype),
            self.astrocyte.initial_state(batch_size, device=device, dtype=dtype),
            self.hippocampus.initial_state(batch_size, device=device, dtype=dtype),
            torch.empty(
                batch_size, 0, self.hidden_dim,
                device=device or next(self.parameters()).device,
                dtype=dtype or next(self.parameters()).dtype,
            ),
            torch.empty(
                batch_size, 0, self.hidden_dim,
                device=device or next(self.parameters()).device,
                dtype=dtype or next(self.parameters()).dtype,
            ),
            (),
        )

    @staticmethod
    def _run_hemisphere(
        h: torch.Tensor, router: HCPConnectomeRouter, experts: nn.ModuleList,
        explore_gain: torch.Tensor, state: RouterState, *, update_state: bool,
    ):
        if len(experts) == 0:
            raise RuntimeError("A hemisphere must contain at least one expert.")
        routed_input = h
        if router.training and explore_gain is not None:
            routed_input = h + torch.randn_like(h) * (0.05 * explore_gain)
        top_idx, weights = router.route(routed_input, state)
        out = torch.zeros_like(h)
        for expert_idx, expert in enumerate(experts):
            selected = top_idx.eq(expert_idx)
            row_mask = selected.any(dim=-1)
            if not torch.any(row_mask):
                continue
            route_weight = (weights * selected.to(weights.dtype)).sum(dim=-1, keepdim=True)
            out[row_mask] += route_weight[row_mask] * expert(h[row_mask])
        next_state = router.update_state(state, top_idx) if update_state else state
        return out, next_state

    def forward(
        self, h: torch.Tensor, surprise: float, focus_gain: torch.Tensor,
        explore_gain: torch.Tensor = None, state: CortexState | None = None, *,
        update_state: bool = False, return_state: bool = False,
    ):
        if h.ndim != 2 or h.shape[-1] != self.hidden_dim:
            raise ValueError(f"h must have shape [batch, {self.hidden_dim}]")
        if state is None:
            state = self.initial_state(h.shape[0], device=h.device, dtype=h.dtype)
        if explore_gain is None:
            explore_gain = torch.zeros_like(focus_gain)
        boost = explore_gain * (1.0 + max(0.0, min(float(surprise), 2.0)))

        lh, left_state = self._run_hemisphere(
            h, self.left_router, self.left_experts, boost, state.left_router,
            update_state=update_state,
        )
        lh2, left_state = self._run_hemisphere(
            lh, self.left_router, self.left_experts, boost, left_state,
            update_state=update_state,
        )
        rh, right_state = self._run_hemisphere(
            h, self.right_router, self.right_experts, boost, state.right_router,
            update_state=update_state,
        )
        merged = torch.tanh(self.corpus_callosum(torch.cat([lh + 0.5 * lh2, rh], dim=-1))) * focus_gain
        if update_state:
            merged, astro_state = self.astrocyte(
                h + merged, state.astrocyte, update_state=True
            )
        else:
            merged = self.astrocyte(h + merged, state.astrocyte)
            astro_state = state.astrocyte
        memory_out = self.hippocampus.read(merged, state.hippocampus)
        memory_state = (
            self.hippocampus.update(merged, state.hippocampus, surprise)
            if update_state else state.hippocampus
        )
        memory_keys = state.cortical_memory_keys
        memory_values = state.cortical_memory_values
        if memory_keys is None and memory_values is None:
            cortical_memory_out = torch.zeros_like(merged)
        elif memory_keys is None or memory_values is None:
            raise ValueError("cortical key and value memory must be present together")
        elif memory_keys.ndim == 3 and memory_keys.shape[1] == 0 and memory_values.ndim == 3 and memory_values.shape[1] == 0:
            if state.cortical_memory_ids:
                raise ValueError("empty cortical memory tensors cannot have stored slot identities")
            cortical_memory_out = torch.zeros_like(merged)
        else:
            expected = (merged.shape[0], len(state.cortical_memory_ids), self.hidden_dim)
            if tuple(memory_keys.shape) != expected or tuple(memory_values.shape) != expected:
                raise ValueError("cortical key/value memory shapes do not match slot identities")
            if memory_keys.device != merged.device or memory_values.device != merged.device:
                raise ValueError("cortical key/value memory and input must share a device")
            if memory_keys.dtype != merged.dtype or memory_values.dtype != merged.dtype:
                raise ValueError("cortical key/value memory and input must share a dtype")
            query = torch.nn.functional.normalize(
                self.hippocampus.key_proj(merged), dim=-1
            )
            similarities = torch.bmm(
                memory_keys, query.unsqueeze(-1)
            ).squeeze(-1) * (self.hidden_dim ** 0.5)
            active_count = min(4, similarities.shape[1])
            top_scores, top_indices = torch.topk(similarities, active_count, dim=-1)
            retrieval_weights = torch.softmax(top_scores, dim=-1)
            selected_values = torch.gather(
                memory_values,
                1,
                top_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim),
            )
            cortical_memory_out = torch.sum(
                retrieval_weights.unsqueeze(-1) * selected_values, dim=1
            )
        out = merged + 0.3 * memory_out + 0.3 * cortical_memory_out
        k = max(1, int(out.shape[-1] * 0.05))
        _, indices = torch.topk(out.abs(), k, dim=-1)
        mask = torch.zeros_like(out).scatter_(-1, indices, 1.0)
        out = out * mask

        if return_state:
            next_state = CortexState(
                left_state, right_state, astro_state, memory_state,
                memory_keys, memory_values, state.cortical_memory_ids,
            )
            return out, next_state
        return out
