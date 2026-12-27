"""Experiment: independent native Metal budget row traversal on pinned parent ABI.

This never patches a shared class, function, shader cache or global setting.
Only a fully checked circuit instance gets an alternative library. Everything
that accesses it at runtime is inherited from the original wrapper.
"""
from pathlib import Path

import torch

from evaluation import native_metal_learning_chunk as base
from evaluation.metal_contiguous_budget import (
    MAX_EDGES, checked_contiguous_budget_rows, contiguous_budget_source,
    dictionary_shader_source, verify_base_wrapper,
)


class NativeMetalContiguousBudgetCircuit(base.NativeMetalLearningCircuit):
    """Explicit checked dictionary/competitive profile. No implicit fallback."""
    def __init__(self, config, *, native_guard=False, skip_zero_reward=True):
        if type(native_guard) is not bool or type(skip_zero_reward) is not bool:
            raise TypeError("guard and zero-reward flags must be boolean")
        verify_base_wrapper(Path(base.__file__).read_bytes())
        g=config.connectivity
        if (type(config.max_delay) is not int or config.max_delay!=4
                or not 1<=g.n_pre==g.n_post<=131072 or not 1<=g.edge_count<=MAX_EDGES):
            raise ValueError("contiguous budget requires bounded four-delay square recurrent graph")
        # Construct via the exact original native profile. It enforces
        # actual FP32 MPS, no fallback, every layout proof and guard clone.
        super().__init__(config, skip_zero_reward=skip_zero_reward, native_guard=native_guard,
            packed_edge_indices=True, single_pass_projection=True, shared_post_factor=True,
            budget_identity=True, target_major=True, aggregate_edge_validity=True,
            target_block=True, projection_word=True, compact_neuron_parameters=True,
            edge_group_size=256)
        if not self._native_budget:
            raise ValueError("contiguous budget requires a reward learner with budget")
        # Identity is a stronger one-time proof over the actual private row
        # tensor. Its original clone stays in the per-chunk validation flow.
        rows=self._budget_layout[1]
        checked_contiguous_budget_rows(rows.detach().cpu().numpy(),g.edge_count)
        count=self._intrinsic_table_tensors[0].shape[1]
        source=contiguous_budget_source(dictionary_shader_source(base,g.n_post,config.max_delay,count))
        # Replace only this instance's library after successful source
        # construction and compile. Original cached baseline is untouched.
        self._library=torch.mps.compile_shader(source)
        self._contiguous_budget_rows=True
