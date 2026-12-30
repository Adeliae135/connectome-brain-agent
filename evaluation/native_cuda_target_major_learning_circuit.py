"""Standalone opt-in target-major CUDA adapter around the pinned generic binary."""
import hashlib
from pathlib import Path

import torch

from evaluation.native_cuda_learning_chunk import NativeCudaChunkLearningCircuit
from evaluation.native_cuda_target_major_learning_layout import (
    Canonical, CheckedTargetMajorLayout, NativeTargetMajorCall,
    extra_reserve_bytes, worst_extra_reserve_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
from evaluation.native_cuda_target_major_learning_plan import BASE_NAME, SOURCE_BLOBS


def check_source_pins(root=ROOT):
    for path, expected in SOURCE_BLOBS.items():
        f = root / path
        if f.is_symlink() or not f.is_file():
            raise ValueError("missing exact pinned CUDA source: " + path)
        raw = f.read_bytes()
        actual = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        if actual != expected:
            raise ValueError("pinned CUDA source changed: " + path)


def check_extra_available(device, needed):
    # Use the existing measured-free host/cgroup function, no presumed GPU
    # size. Benchmark admission independently includes the old two-variant
    # long-horizon reservation before either circuit/fixture is constructed.
    from evaluation.native_cuda_budget_long_benchmark import host_available
    free, total = torch.cuda.mem_get_info(device)
    h = host_available()
    if not (type(h) is int and h >= needed and int(free) >= needed and int(free) <= int(total)):
        raise ValueError("additional target-major measured-free reserve refused")
    return dict(host_available_bytes=h, cuda_free_bytes=int(free),
                cuda_total_bytes=int(total), additional_required_bytes=needed)


class NativeCudaTargetMajorLearningCircuit(NativeCudaChunkLearningCircuit):
    """Original generic CUDA kernel with only a private edge layout adapter.

    No stackable optimization options. Public graph and checkpoint remain
    identical to the base class. The original native validity aggregation,
    prepared static graph guards and all outer state validation are untouched.
    """
    def __init__(self, config, *, skip_zero_reward=True):
        if type(skip_zero_reward) is not bool:
            raise TypeError("skip_zero_reward must be bool")
        check_source_pins()
        g = config.connectivity
        if (g.device.type != "cuda" or g.dtype != torch.float32
                or not torch.cuda.is_available() or torch.version.cuda is None
                or getattr(torch.version, "hip", None)):
            raise ValueError("actual NVIDIA FP32 CUDA required")
        if g.n_pre != g.n_post:
            raise ValueError("native recurrent layout requires square graph")
        self.target_major_worst_admission = check_extra_available(
            g.device, worst_extra_reserve_bytes(g.n_post, g.edge_count))
        super().__init__(config, skip_zero_reward=skip_zero_reward,
                         skip_inactive_projection=True, compact_indices=False,
                         four_delay_projection=False, budget_identity=False,
                         budget_identity_profile=False)
        if (self._native_chunk.__name__ != BASE_NAME or self._native_compact_endpoints
                or self._four_delay_projection or self._budget_identity
                or self._budget_identity_profile):
            raise ValueError("wrong or stacked native binary")
        g = self._config.connectivity
        self._check_static_graph()
        ptr, degree, key, rows, present = self._native_layout
        bptr, brows = self._budget_layout
        self.target_major_actual_admission = check_extra_available(
            g.device, extra_reserve_bytes(g.n_post, g.edge_count, rows.numel()))
        c = Canonical(g.pre_indices.contiguous(), g.post_indices.contiguous(),
                      self._native_delay, g.is_inhibitory.contiguous(),
                      g.weights_nS.contiguous(), ptr, degree, key, rows, present, bptr, brows)
        self._target_major_layout = CheckedTargetMajorLayout.build(
            c, g.n_post, self._config.max_delay)
        self._native_chunk = NativeTargetMajorCall(self._native_chunk, self._target_major_layout)

    def target_major_proxy(self):
        return self._target_major_layout.adjacent_target_counts()
