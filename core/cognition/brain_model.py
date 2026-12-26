import torch
import torch.nn as nn

from core.connectome_moe import H01MicroExpert, HCPConnectomeRouter
from core.dynamic_circuits import HippocampalFastMemory
from core.neural_state import AstrocyteState, CortexState, HippocampalMemoryState, RouterState
from core.memory.hippocampal_cortical_consolidation import CorticalAssociativeMemoryState
from core.memory.cortical_memory_attention import CorticalMemoryAttention
from core.cortical_plasticity_runtime import CorticalPlasticityRuntime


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
        self.memory_attention = CorticalMemoryAttention(hidden_dim)

    def initial_state(self, batch_size: int, *, device=None, dtype=None) -> CortexState:
        return CortexState(
            self.left_router.initial_state(batch_size, device=device, dtype=dtype),
            self.right_router.initial_state(batch_size, device=device, dtype=dtype),
            self.astrocyte.initial_state(batch_size, device=device, dtype=dtype),
            self.hippocampus.initial_state(batch_size, device=device, dtype=dtype),
        )

    @staticmethod
    def _run_hemisphere(
        h: torch.Tensor, router: HCPConnectomeRouter, experts: nn.ModuleList,
        explore_gain: torch.Tensor, state: RouterState, *, update_state: bool,
        plasticity_runtime: CorticalPlasticityRuntime | None = None,
        plasticity_stream_ids: tuple[str, ...] | None = None,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
        hemisphere: str = "",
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
            if plasticity_runtime is None:
                expert_output = expert(h[row_mask])
            else:
                selected_rows = torch.nonzero(row_mask, as_tuple=False).flatten()
                selected_stream_ids = tuple(
                    plasticity_stream_ids[index] for index in selected_rows.tolist()
                )
                if torch.is_tensor(plasticity_modulator) and plasticity_modulator.ndim == 1:
                    selected_modulator = plasticity_modulator.index_select(
                        0, selected_rows.to(device=plasticity_modulator.device)
                    )
                else:
                    selected_modulator = plasticity_modulator
                expert_output, pre_activity, post_activity = expert.forward_with_activity(
                    h[row_mask]
                )
                plasticity_runtime.observe(
                    f"{hemisphere}:{expert_idx}",
                    selected_stream_ids,
                    pre_activity,
                    post_activity,
                    dt_ms=plasticity_dt_ms,
                    modulator=selected_modulator,
                )
            out[row_mask] += route_weight[row_mask] * expert_output
        next_state = router.update_state(state, top_idx) if update_state else state
        return out, next_state

    def forward(
        self, h: torch.Tensor, surprise: float, focus_gain: torch.Tensor,
        explore_gain: torch.Tensor = None, state: CortexState | None = None, *,
        update_state: bool = False, return_state: bool = False,
        return_hemispheric_context: bool = False,
        associative_memory_state: CorticalAssociativeMemoryState | None = None,
        plasticity_runtime: CorticalPlasticityRuntime | None = None,
        plasticity_stream_ids: tuple[str, ...] | None = None,
        plasticity_dt_ms: float | None = None,
        plasticity_modulator: float | torch.Tensor | None = None,
    ):
        if h.ndim != 2 or h.shape[-1] != self.hidden_dim:
            raise ValueError(f"h must have shape [batch, {self.hidden_dim}]")
        if state is None:
            state = self.initial_state(h.shape[0], device=h.device, dtype=h.dtype)
        if explore_gain is None:
            explore_gain = torch.zeros_like(focus_gain)
        if plasticity_runtime is None:
            if any(value is not None for value in (
                plasticity_stream_ids, plasticity_dt_ms, plasticity_modulator
            )):
                raise ValueError("plasticity arguments require a plasticity_runtime")
        else:
            if not isinstance(plasticity_runtime, CorticalPlasticityRuntime):
                raise TypeError("plasticity_runtime must be a CorticalPlasticityRuntime")
            plasticity_runtime.validate_cortex(self)
            if plasticity_stream_ids is None or plasticity_dt_ms is None or plasticity_modulator is None:
                raise ValueError(
                    "local plasticity requires stream IDs, dt_ms, and an explicit third-factor modulator"
                )
            if len(plasticity_stream_ids) != h.shape[0]:
                raise ValueError("plasticity_stream_ids length must match the input batch")
            if len(set(plasticity_stream_ids)) != len(plasticity_stream_ids):
                raise ValueError("plasticity_stream_ids must be unique within the batch")
            if torch.is_tensor(plasticity_modulator):
                if not plasticity_modulator.is_floating_point():
                    raise TypeError("plasticity_modulator tensor must be floating point")
                if plasticity_modulator.ndim not in (0, 1):
                    raise ValueError("plasticity_modulator must be scalar or shape [batch]")
                if plasticity_modulator.ndim == 1 and plasticity_modulator.shape != (h.shape[0],):
                    raise ValueError("plasticity_modulator vector must match the input batch")
                if not torch.isfinite(plasticity_modulator).all():
                    raise ValueError("plasticity_modulator must be finite")
            elif isinstance(plasticity_modulator, bool) or not isinstance(
                plasticity_modulator, (int, float)
            ):
                raise TypeError("plasticity_modulator must be a finite scalar or tensor")
            plasticity_runtime.validate_execution()
        boost = explore_gain * (1.0 + max(0.0, min(float(surprise), 2.0)))

        lh, left_state = self._run_hemisphere(
            h, self.left_router, self.left_experts, boost, state.left_router,
            update_state=update_state, plasticity_runtime=plasticity_runtime,
            plasticity_stream_ids=plasticity_stream_ids, plasticity_dt_ms=plasticity_dt_ms,
            plasticity_modulator=plasticity_modulator, hemisphere="left",
        )
        lh2, left_state = self._run_hemisphere(
            lh, self.left_router, self.left_experts, boost, left_state,
            update_state=update_state, plasticity_runtime=plasticity_runtime,
            plasticity_stream_ids=plasticity_stream_ids, plasticity_dt_ms=plasticity_dt_ms,
            plasticity_modulator=plasticity_modulator, hemisphere="left",
        )
        rh, right_state = self._run_hemisphere(
            h, self.right_router, self.right_experts, boost, state.right_router,
            update_state=update_state, plasticity_runtime=plasticity_runtime,
            plasticity_stream_ids=plasticity_stream_ids, plasticity_dt_ms=plasticity_dt_ms,
            plasticity_modulator=plasticity_modulator, hemisphere="right",
        )
        hemispheric_context = torch.cat([lh + 0.5 * lh2, rh], dim=-1)
        merged = torch.tanh(self.corpus_callosum(hemispheric_context)) * focus_gain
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
        out = merged + 0.3 * memory_out
        if associative_memory_state is not None:
            out = self.memory_attention(out, associative_memory_state).fused
        k = max(1, int(out.shape[-1] * 0.05))
        _, indices = torch.topk(out.abs(), k, dim=-1)
        mask = torch.zeros_like(out).scatter_(-1, indices, 1.0)
        out = out * mask

        if return_state:
            next_state = CortexState(left_state, right_state, astro_state, memory_state)
            if return_hemispheric_context:
                return out, next_state, hemispheric_context
            return out, next_state
        if return_hemispheric_context:
            return out, hemispheric_context
        return out
