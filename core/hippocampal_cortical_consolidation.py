"""Sleep-dependent transfer from hippocampal fast weights to cortical slow memory.

The cortical store is a bounded, stateful associative matrix. It transfers
replayed key/value associations; it does not infer symbolic concepts or
semantic facts from raw embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

from core.dynamic_circuits import HippocampalFastMemory
from core.neural_state import HippocampalMemoryState
from core.sleep_runtime import EpisodicTensorTrace


@dataclass(frozen=True)
class CorticalAssociativeMemoryState:
    """Per-stream slow associative weights and per-stream consolidation counts."""

    slow_weights: torch.Tensor
    consolidation_counts: torch.Tensor

    def __post_init__(self) -> None:
        if not torch.is_tensor(self.slow_weights) or self.slow_weights.ndim != 3:
            raise ValueError("slow_weights must have shape [batch, hidden, hidden]")
        batch, hidden, other = self.slow_weights.shape
        if batch < 1 or hidden < 1 or hidden != other:
            raise ValueError("slow_weights must be non-empty square matrices per batch")
        if not torch.is_floating_point(self.slow_weights) or not torch.isfinite(self.slow_weights).all():
            raise ValueError("slow_weights must be finite floating-point values")
        if (not torch.is_tensor(self.consolidation_counts)
                or self.consolidation_counts.shape != (batch,)
                or self.consolidation_counts.dtype != torch.int64):
            raise ValueError("consolidation_counts must be int64 with shape [batch]")
        if self.consolidation_counts.device != self.slow_weights.device:
            raise ValueError("state tensors must share a device")
        if torch.any(self.consolidation_counts < 0):
            raise ValueError("consolidation_counts cannot be negative")

    @property
    def hidden_dim(self) -> int:
        return int(self.slow_weights.shape[-1])

    def clone(self) -> "CorticalAssociativeMemoryState":
        return CorticalAssociativeMemoryState(
            self.slow_weights.clone(), self.consolidation_counts.clone()
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "slow_weights": self.slow_weights.detach().cpu().tolist(),
            "dtype": str(self.slow_weights.dtype).replace("torch.", ""),
            "consolidation_counts": self.consolidation_counts.detach().cpu().tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict, *, device=None) -> "CorticalAssociativeMemoryState":
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("unsupported cortical associative memory schema")
        dtype_names = {
            "float16": torch.float16,
            "float32": torch.float32,
            "float64": torch.float64,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_names.get(payload.get("dtype"))
        if dtype is None:
            raise ValueError("unsupported cortical memory dtype")
        target = torch.device(device or "cpu")
        try:
            weights = torch.tensor(payload["slow_weights"], dtype=dtype, device=target)
            counts = torch.tensor(
                payload["consolidation_counts"], dtype=torch.int64, device=target
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("malformed cortical associative memory checkpoint") from exc
        return cls(weights, counts)


@dataclass(frozen=True)
class CorticalConsolidationReport:
    transferred_trace_ids: Tuple[str, ...]
    skipped_trace_ids: Tuple[str, ...]
    candidate_state: CorticalAssociativeMemoryState
    baseline_state_unchanged: bool
    transferred_associations: int
    mean_transfer_strength: float


class HippocampalCorticalConsolidator:
    """Transfer replayed hippocampal associations into a slower cortical store.

    For each replayed trace, the hippocampus supplies the associated value and
    the original trace supplies the retrieval key. The cortical matrix changes
    only in the returned candidate state; model parameters and the input state
    are never mutated.
    """

    def __init__(
        self,
        learning_rate: float = 0.02,
        replay_count_decay: float = 0.5,
        max_abs_weight: float = 10.0,
    ) -> None:
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if replay_count_decay < 0 or not torch.isfinite(torch.tensor(replay_count_decay)):
            raise ValueError("replay_count_decay must be finite and non-negative")
        if max_abs_weight <= 0 or not torch.isfinite(torch.tensor(max_abs_weight)):
            raise ValueError("max_abs_weight must be finite and positive")
        self.learning_rate = float(learning_rate)
        self.replay_count_decay = float(replay_count_decay)
        self.max_abs_weight = float(max_abs_weight)

    def initial_state(
        self, batch_size: int, hidden_dim: int, *, device=None, dtype=None
    ) -> CorticalAssociativeMemoryState:
        if batch_size < 1 or hidden_dim < 1:
            raise ValueError("batch_size and hidden_dim must be positive")
        return CorticalAssociativeMemoryState(
            torch.zeros(batch_size, hidden_dim, hidden_dim, device=device, dtype=dtype),
            torch.zeros(batch_size, device=device, dtype=torch.int64),
        )

    def consolidate(
        self,
        hippocampus: HippocampalFastMemory,
        hippocampal_state: HippocampalMemoryState,
        cortical_state: CorticalAssociativeMemoryState,
        traces: Sequence[EpisodicTensorTrace],
    ) -> CorticalConsolidationReport:
        if not isinstance(hippocampus, HippocampalFastMemory):
            raise TypeError("hippocampus must be a HippocampalFastMemory")
        if not isinstance(hippocampal_state, HippocampalMemoryState):
            raise TypeError("hippocampal_state must be a HippocampalMemoryState")
        if not isinstance(cortical_state, CorticalAssociativeMemoryState):
            raise TypeError("cortical_state must be a CorticalAssociativeMemoryState")
        if cortical_state.hidden_dim != hippocampus.hidden_dim:
            raise ValueError("cortical and hippocampal hidden dimensions must match")
        if tuple(hippocampal_state.fast_weights.shape) != tuple(cortical_state.slow_weights.shape):
            raise ValueError("hippocampal and cortical memory state shapes must match")
        if hippocampal_state.fast_weights.device != cortical_state.slow_weights.device:
            raise ValueError("hippocampal and cortical states must share a device")
        if hippocampal_state.fast_weights.dtype != cortical_state.slow_weights.dtype:
            raise ValueError("hippocampal and cortical states must share a dtype")

        before = cortical_state.slow_weights.detach().clone()
        candidate = cortical_state.clone()
        transferred = []
        skipped = []
        strengths = []
        seen = set()
        with torch.no_grad():
            for trace in traces:
                if not isinstance(trace, EpisodicTensorTrace):
                    raise TypeError("traces must contain EpisodicTensorTrace values")
                if trace.trace_id in seen:
                    raise ValueError(f"duplicate trace_id: {trace.trace_id}")
                seen.add(trace.trace_id)
                embedding = trace.embedding.to(
                    device=candidate.slow_weights.device,
                    dtype=candidate.slow_weights.dtype,
                )
                expected = (candidate.slow_weights.shape[0], hippocampus.hidden_dim)
                if tuple(embedding.shape) != expected:
                    skipped.append(trace.trace_id)
                    continue

                gate = trace.importance * trace.recency * (1.0 - trace.conflict)
                if gate <= 0.0:
                    skipped.append(trace.trace_id)
                    continue
                keys = F.normalize(embedding, dim=-1, eps=1e-8)
                values = hippocampus.read(embedding, hippocampal_state)
                if not torch.isfinite(values).all():
                    raise ValueError("hippocampal retrieval produced non-finite values")
                delta = torch.bmm(keys.unsqueeze(-1), values.unsqueeze(1))
                count = candidate.consolidation_counts.to(candidate.slow_weights.dtype)
                per_stream_rate = (
                    self.learning_rate * gate
                    / torch.pow(1.0 + count, self.replay_count_decay)
                )
                candidate_weights = candidate.slow_weights + (
                    per_stream_rate.view(-1, 1, 1) * delta
                )
                candidate = CorticalAssociativeMemoryState(
                    candidate_weights.clamp(-self.max_abs_weight, self.max_abs_weight),
                    candidate.consolidation_counts + 1,
                )
                transferred.append(trace.trace_id)
                strengths.append(float(per_stream_rate.mean().item()))

        return CorticalConsolidationReport(
            transferred_trace_ids=tuple(transferred),
            skipped_trace_ids=tuple(skipped),
            candidate_state=candidate,
            baseline_state_unchanged=torch.equal(before, cortical_state.slow_weights),
            transferred_associations=len(transferred),
            mean_transfer_strength=(sum(strengths) / len(strengths)) if strengths else 0.0,
        )

    @staticmethod
    def recall(
        query: torch.Tensor, state: CorticalAssociativeMemoryState
    ) -> torch.Tensor:
        if not torch.is_tensor(query) or query.ndim != 2:
            raise ValueError("query must have shape [batch, hidden]")
        if tuple(query.shape) != (state.slow_weights.shape[0], state.hidden_dim):
            raise ValueError("query shape does not match cortical memory state")
        if query.device != state.slow_weights.device:
            raise ValueError("query and cortical memory state must share a device")
        if query.dtype != state.slow_weights.dtype:
            raise ValueError("query and cortical memory state must share a dtype")
        keys = F.normalize(query, dim=-1, eps=1e-8)
        return torch.bmm(keys.unsqueeze(1), state.slow_weights).squeeze(1)


__all__ = [
    "CorticalAssociativeMemoryState",
    "CorticalConsolidationReport",
    "HippocampalCorticalConsolidator",
]
