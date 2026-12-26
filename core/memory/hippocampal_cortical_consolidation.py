"""Expandable hippocampal-to-cortical associative memory.

NREM replay writes explicit key/value associations into a separate slow-memory
state. Unlike a fixed-size associative matrix, the slot dimension grows with
the number of distinct replayed traces. Retrieval is differentiable with
respect to the query and returns a similarity-weighted value representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

from core.dynamic_circuits import HippocampalFastMemory
from core.neural_state import HippocampalMemoryState
from core.memory.sleep_runtime import EpisodicTensorTrace


@dataclass(frozen=True)
class CorticalAssociativeMemoryState:
    keys: torch.Tensor
    values: torch.Tensor
    trace_ids: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        if not torch.is_tensor(self.keys) or self.keys.ndim != 3:
            raise ValueError("keys must have shape [slots, batch, hidden]")
        if not torch.is_tensor(self.values) or self.values.shape != self.keys.shape:
            raise ValueError("values must match keys shape")
        if not self.keys.is_floating_point() or not self.values.is_floating_point():
            raise TypeError("associative keys and values must be floating-point tensors")
        if self.keys.device != self.values.device or self.keys.dtype != self.values.dtype:
            raise ValueError("keys and values must share device and dtype")
        if not torch.isfinite(self.keys).all().item() or not torch.isfinite(self.values).all().item():
            raise ValueError("associative memory tensors must be finite")
        if self.keys.shape[1] < 1 or self.keys.shape[2] < 1:
            raise ValueError("batch and hidden dimensions must be positive")
        if self.keys.shape[0] != len(self.trace_ids) or len(self.trace_ids) != len(self.provenance):
            raise ValueError("metadata length must match associative memory slots")
        if len(set(self.trace_ids)) != len(self.trace_ids):
            raise ValueError("trace_ids must be unique")
        if any(not item for item in self.trace_ids):
            raise ValueError("trace_ids must be non-empty")
        if any(not item for item in self.provenance):
            raise ValueError("provenance entries must be non-empty")

    @property
    def slot_count(self) -> int:
        return int(self.keys.shape[0])

    @property
    def batch_size(self) -> int:
        return int(self.keys.shape[1])

    @property
    def hidden_dim(self) -> int:
        return int(self.keys.shape[2])

    def clone(self) -> "CorticalAssociativeMemoryState":
        return CorticalAssociativeMemoryState(
            self.keys.clone(), self.values.clone(), self.trace_ids, self.provenance
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "shape": list(self.keys.shape),
            "keys": self.keys.detach().cpu().tolist(),
            "values": self.values.detach().cpu().tolist(),
            "dtype": str(self.keys.dtype).replace("torch.", ""),
            "trace_ids": list(self.trace_ids),
            "provenance": list(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: dict, *, device=None) -> "CorticalAssociativeMemoryState":
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("unsupported cortical associative memory schema")
        dtypes = {
            "float16": torch.float16, "float32": torch.float32,
            "float64": torch.float64, "bfloat16": torch.bfloat16,
        }
        dtype = dtypes.get(payload.get("dtype"))
        if dtype is None:
            raise ValueError("unsupported cortical associative memory dtype")
        try:
            target = torch.device(device or "cpu")
            shape = tuple(payload["shape"])
            if len(shape) != 3 or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 0
                for size in shape
            ):
                raise ValueError("invalid cortical associative memory shape")
            if shape[0] == 0:
                keys = torch.empty(shape, dtype=dtype, device=target)
                values = torch.empty(shape, dtype=dtype, device=target)
            else:
                keys = torch.tensor(payload["keys"], dtype=dtype, device=target)
                values = torch.tensor(payload["values"], dtype=dtype, device=target)
            ids = tuple(payload["trace_ids"])
            provenance = tuple(payload["provenance"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("malformed cortical associative memory checkpoint") from exc
        return cls(keys, values, ids, provenance)


@dataclass(frozen=True)
class CorticalConsolidationReport:
    transferred_trace_ids: tuple[str, ...]
    skipped_trace_ids: tuple[str, ...]
    candidate_state: CorticalAssociativeMemoryState
    baseline_state_unchanged: bool


class HippocampalCorticalConsolidator:
    """Append replayed hippocampal associations without an artificial slot cap."""

    def initial_state(
        self, batch_size: int, hidden_dim: int, *, device=None, dtype=None
    ) -> CorticalAssociativeMemoryState:
        if batch_size < 1 or hidden_dim < 1:
            raise ValueError("batch_size and hidden_dim must be positive")
        empty = torch.empty((0, batch_size, hidden_dim), device=device, dtype=dtype)
        return CorticalAssociativeMemoryState(empty, empty.clone(), (), ())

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
        if cortical_state.hidden_dim != hippocampus.hidden_dim:
            raise ValueError("cortical and hippocampal hidden dimensions must match")
        expected_state_shape = (
            cortical_state.batch_size, hippocampus.hidden_dim, hippocampus.hidden_dim
        )
        if tuple(hippocampal_state.fast_weights.shape) != expected_state_shape:
            raise ValueError("hippocampal state shape does not match cortical memory")
        if (hippocampal_state.fast_weights.device != cortical_state.keys.device
                or hippocampal_state.fast_weights.dtype != cortical_state.keys.dtype):
            raise ValueError("hippocampal and cortical states must share device and dtype")

        before_keys = cortical_state.keys.detach().clone()
        before_values = cortical_state.values.detach().clone()
        known = set(cortical_state.trace_ids)
        new_keys, new_values, new_ids, new_provenance, skipped = [], [], [], [], []
        with torch.no_grad():
            for trace in traces:
                if not isinstance(trace, EpisodicTensorTrace):
                    raise TypeError("traces must contain EpisodicTensorTrace values")
                if trace.trace_id in known:
                    continue
                embedding = trace.embedding.to(
                    device=cortical_state.keys.device, dtype=cortical_state.keys.dtype
                )
                if tuple(embedding.shape) != (
                    cortical_state.batch_size, hippocampus.hidden_dim
                ):
                    skipped.append(trace.trace_id)
                    continue
                value = hippocampus.read(embedding, hippocampal_state)
                if not torch.isfinite(value).all().item():
                    raise FloatingPointError("hippocampal retrieval produced non-finite values")
                new_keys.append(embedding.detach().clone())
                new_values.append(value.detach().clone())
                new_ids.append(trace.trace_id)
                new_provenance.append(trace.provenance or "unspecified")
                known.add(trace.trace_id)

        if new_keys:
            keys = torch.cat((cortical_state.keys, torch.stack(new_keys)), dim=0)
            values = torch.cat((cortical_state.values, torch.stack(new_values)), dim=0)
            candidate = CorticalAssociativeMemoryState(
                keys, values,
                cortical_state.trace_ids + tuple(new_ids),
                cortical_state.provenance + tuple(new_provenance),
            )
        else:
            candidate = cortical_state.clone()

        unchanged = (
            torch.equal(before_keys, cortical_state.keys)
            and torch.equal(before_values, cortical_state.values)
        )
        return CorticalConsolidationReport(
            tuple(new_ids), tuple(skipped), candidate, unchanged
        )

    @staticmethod
    def recall(
        query: torch.Tensor,
        state: CorticalAssociativeMemoryState,
        *,
        top_k: int | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        if not torch.is_tensor(query) or query.ndim != 2:
            raise ValueError("query must have shape [batch, hidden]")
        if tuple(query.shape) != (state.batch_size, state.hidden_dim):
            raise ValueError("query shape does not match cortical associative memory")
        if query.device != state.keys.device or query.dtype != state.keys.dtype:
            raise ValueError("query and memory must share device and dtype")
        if not torch.isfinite(query).all().item():
            raise ValueError("query must contain only finite values")
        if not torch.isfinite(torch.tensor(float(temperature))) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if state.slot_count == 0:
            return torch.zeros_like(query)

        query_keys = F.normalize(query, dim=-1, eps=1e-8)
        stored_keys = F.normalize(state.keys, dim=-1, eps=1e-8)
        scores = torch.einsum("nbh,bh->nb", stored_keys, query_keys) / float(temperature)
        if top_k is not None and top_k < state.slot_count:
            selected_scores, indices = scores.topk(top_k, dim=0)
            selected_values = state.values[indices, torch.arange(
                state.batch_size, device=query.device
            ).unsqueeze(0)]
            weights = torch.softmax(selected_scores, dim=0)
            return torch.sum(weights.unsqueeze(-1) * selected_values, dim=0)
        weights = torch.softmax(scores, dim=0)
        return torch.sum(weights.unsqueeze(-1) * state.values, dim=0)


__all__ = [
    "CorticalAssociativeMemoryState",
    "CorticalConsolidationReport",
    "HippocampalCorticalConsolidator",
]
