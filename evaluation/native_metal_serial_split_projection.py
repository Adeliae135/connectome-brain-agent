"""Isolated candidate; original Metal contiguous-budget wrapper is not patched."""
from pathlib import Path

import torch

from evaluation import native_metal_learning_chunk as base
from evaluation.native_metal_contiguous_budget import NativeMetalContiguousBudgetCircuit
from evaluation.metal_contiguous_budget import contiguous_budget_source, dictionary_shader_source
from evaluation.metal_serial_split_learning_projection import (
    MAX_NEURONS, MAX_EDGES, split_group_layout, serial_split_source, verify_sources,
)


class NativeMetalSerialSplitProjectionCircuit(NativeMetalContiguousBudgetCircuit):
    """Retain the precise validated #535 profile, change only emission storage/traversal."""
    def __init__(self, config, *, native_guard=False, skip_zero_reward=True):
        verify_sources(Path(base.__file__).resolve().parents[1])
        g = config.connectivity
        if (not 1 <= g.n_pre == g.n_post <= MAX_NEURONS
                or not 1 <= g.edge_count <= MAX_EDGES or config.max_delay != 4):
            raise ValueError("serial split requires bounded square four-delay MPS graph")
        super().__init__(config, native_guard=native_guard,
                         skip_zero_reward=skip_zero_reward)
        if self._projection_group_tensors or self._group_parallel_projection:
            raise RuntimeError("serial split requires original one-thread-per-target profile")
        n, e = g.n_post, g.edge_count
        ptr, degree, key, bptr, present = self._native_layout
        if not e <= key.numel() <= 2 * e:
            raise ValueError("serial split padded slot cap")
        arrays = tuple(t.detach().cpu().contiguous().numpy()
                       for t in (ptr, degree, key, bptr, present))
        split, ends, stats = split_group_layout(*arrays, n, e)
        device_split = torch.from_numpy(split).to(g.device).contiguous()
        device_ends = torch.from_numpy(ends).to(g.device).contiguous()
        if (device_split.storage_offset() != 0 or device_ends.storage_offset() != 0
                or device_split.dtype != torch.uint8 or device_split.numel() != 3 * key.numel()
                or device_ends.dtype != torch.int32 or device_ends.shape != (2, n)):
            raise RuntimeError("serial split private binding metadata mismatch")
        # Verify actual device transfer before changing this instance's
        # private shader. Guard ordering from the original wrapper remains
        # exact, including the final target-major original-weight guard.
        if (not torch.equal(device_split.cpu(), torch.from_numpy(split))
                or not torch.equal(device_ends.cpu(), torch.from_numpy(ends))):
            raise ValueError("serial split MPS transfer roundtrip failed")
        if len(self._target_major_tensors) != 3:
            raise RuntimeError("serial split expected original target-major guard")
        extra = (device_split, device_ends)
        guards = self._native_guard[:-3] + tuple(t.clone() for t in extra) + self._native_guard[-3:]
        count = self._intrinsic_table_tensors[0].shape[1]
        source = contiguous_budget_source(dictionary_shader_source(base, n, 4, count))
        library = torch.mps.compile_shader(serial_split_source(source, n))
        self._projection_group_tensors = extra
        self._native_guard = guards
        self._library = library
        self.serial_split_stats = stats
        self._serial_split_projection = True
