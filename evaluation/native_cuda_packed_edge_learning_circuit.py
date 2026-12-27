"""A separate class, so the original #522/#527 wrapper hash remains valid."""
from pathlib import Path
import torch
from evaluation.native_cuda_packed_edge_layout import packed_edge_metadata
from evaluation import native_cuda_learning_chunk as native
from evaluation.native_cuda_packed_edge_learning_builder import (
    assert_candidate_sources, build_candidate, BASE_NAME, CANDIDATE_NAME,
)


class NativeCudaPackedEdgeLearningCircuit(native.NativeCudaChunkLearningCircuit):
    """Isolated packed-edge four-delay competitive experiment.

    All state, tag, native call, and restoration checks are inherited.
    Only the guarded private delay slot is replaced; the canonical graph is unchanged. No additional option can stack any previous experiment.
    """
    def __init__(self, config):
        assert_candidate_sources(Path(native.__file__).resolve().parent)
        if config.max_delay != 4:
            raise ValueError("isolated four-delay packed-edge experiment required")
        super().__init__(config, skip_zero_reward=True, skip_inactive_projection=True,
                         compact_indices=False, four_delay_projection=False,
                         budget_identity=False, budget_identity_profile=False)
        if not self._native_budget or self._native_chunk.__name__ != BASE_NAME:
            raise ValueError("isolated generic active competitive learning required")
        # The pinned prepared circuit guards its private canonical graph on
        # every simulate entry. Do not infer endpoint validity from a hash.
        self._check_static_graph()
        old=self._native_delay
        offset=len(self._native_layout)+len(self._budget_layout)
        existing=list(self._native_layout_guard)
        if not torch.equal(existing[offset],old):
            raise ValueError("original private canonical delay guard changed")
        replacement_delay=packed_edge_metadata(self._config.connectivity,old,self._config.max_delay)
        if replacement_delay.dtype!=old.dtype or replacement_delay.device!=old.device or replacement_delay.shape!=old.shape:
            raise RuntimeError("packed metadata changed private buffer contract")
        # Reuse the existing int64 ABI slot and guard, preserving every other
        # original guard and all canonical graph/tensor references.
        self._native_delay=replacement_delay
        existing[offset]=replacement_delay.clone()
        self._native_layout_guard=tuple(existing)
        replacement = build_candidate()
        if replacement.__name__ != CANDIDATE_NAME:
            raise RuntimeError("unexpected packed-edge native module")
        self._native_chunk = replacement
