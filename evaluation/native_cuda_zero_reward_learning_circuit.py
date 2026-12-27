"""A separate class, so the original #522/#527 wrapper hash remains valid."""
from pathlib import Path
from evaluation import native_cuda_learning_chunk as native
from evaluation.native_cuda_zero_reward_learning_builder import (
    assert_candidate_sources, build_candidate, BASE_NAME, CANDIDATE_NAME,
)


class NativeCudaZeroRewardEdgeLearningCircuit(native.NativeCudaChunkLearningCircuit):
    """Isolated zero-reward four-delay competitive experiment.

    All layout, state, tag, native call, and restoration checks are inherited
    unchanged. No additional option can stack any previous experiment.
    """
    def __init__(self, config):
        assert_candidate_sources(Path(native.__file__).resolve().parent)
        if config.max_delay != 4:
            raise ValueError("isolated four-delay zero-reward experiment required")
        super().__init__(config, skip_zero_reward=True, skip_inactive_projection=True,
                         compact_indices=False, four_delay_projection=False,
                         budget_identity=False, budget_identity_profile=False)
        if not self._native_budget or self._native_chunk.__name__ != BASE_NAME:
            raise ValueError("isolated generic active competitive learning required")
        replacement = build_candidate()
        if replacement.__name__ != CANDIDATE_NAME:
            raise RuntimeError("unexpected zero-reward native module")
        self._native_chunk = replacement
