"""A separate class, so the original #522/#527 wrapper hash remains valid."""
from pathlib import Path
import torch
from evaluation.native_cuda_budget_partition_layout import partitioned_budget_layout
from evaluation import native_cuda_learning_chunk as native
from evaluation.native_cuda_budget_partition_learning_builder import (
    assert_candidate_sources, build_candidate, BASE_NAME, CANDIDATE_NAME,
)


class NativeCudaBudgetPartitionLearningCircuit(native.NativeCudaChunkLearningCircuit):
    """Isolated budget-partition four-delay competitive experiment.

    All state, tag, native call, and restoration checks are inherited.
    Only the guarded budget row ordering is replaced. No additional option can stack any previous experiment.
    """
    def __init__(self, config):
        assert_candidate_sources(Path(native.__file__).resolve().parent)
        if config.max_delay != 4:
            raise ValueError("isolated four-delay budget-partition experiment required")
        super().__init__(config, skip_zero_reward=True, skip_inactive_projection=True,
                         compact_indices=False, four_delay_projection=False,
                         budget_identity=False, budget_identity_profile=False)
        if not self._native_budget or self._native_chunk.__name__ != BASE_NAME:
            raise ValueError("isolated generic active competitive learning required")
        old_ptr,old_rows=self._budget_layout
        offset=len(self._native_layout)
        existing=list(self._native_layout_guard)
        if not (torch.equal(existing[offset],old_ptr) and torch.equal(existing[offset+1],old_rows)):
            raise ValueError("original private budget layout guard changed")
        new_ptr,new_rows=partitioned_budget_layout(self._learner.graph,self._budget_layout)
        if new_ptr is not old_ptr:
            raise RuntimeError("unexpected target boundary replacement")
        # Preserve every original guard except the candidate's independently
        # verified replacement rows. A fresh clone keeps mutation detection.
        self._budget_layout=(new_ptr,new_rows)
        existing[offset+1]=new_rows.clone()
        self._native_layout_guard=tuple(existing)
        replacement = build_candidate()
        if replacement.__name__ != CANDIDATE_NAME:
            raise RuntimeError("unexpected budget-partition native module")
        self._native_chunk = replacement
