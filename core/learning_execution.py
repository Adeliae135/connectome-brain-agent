"""Explicit prepared-learning backend selection without automatic promotion.

The reference remains the default. Native Metal is a strict opt-in;
unsupported devices, numerical configurations, or packed layouts still
fail through the same checked native constructor. No silent fallback.
"""
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit

_PROFILES = ("reference", "metal-packed", "metal-measured", "metal-dictionary")
_MEASURED_EDGE512 = (4096, 65536)


def metal_edge_group_size(neurons, edges, competitive, *, measured=False):
    """Select only the scale/mode of the existing matched Metal evidence.

    This is a conservative geometry policy, not a prediction of performance
    for arbitrary real-world connectivity with the same dimensions.
    """
    if type(neurons) is not int or neurons < 1 or type(edges) is not int or edges < 0:
        raise ValueError("invalid circuit dimensions")
    if type(competitive) is not bool or type(measured) is not bool:
        raise TypeError("geometry policy flags must be boolean")
    if measured and competitive and neurons in _MEASURED_EDGE512 and edges == 16 * neurons:
        return 512
    return 256


def prepare_learning_circuit(config, *, profile="reference", skip_zero_reward=True):
    """Construct a prepared circuit with unchanged public trace/state API.

    "reference": existing reference implementation; no native backend import.
    "metal-packed": validated planar packed separate Metal profile, edge256.
    "metal-measured": same native profile; edge512 only for measured
    competitive 4K/65K dimensions, edge256 otherwise. Requires actual
    precise MPS/FP32 and the native layout's own checks.
    "metal-dictionary": explicit packed scalar edge256 with checked exact
    intrinsic parameter dictionary for competitive learning. Constructor
    rejects non-beneficial or unsupported parameter layouts; no fallback.
    Measured speed applies only to the validated synthetic 262K/2.097M
    condition, not arbitrary connectivity or smaller sizes. No extra trace
    compression, reduced validity checking, or implicit CPU execution.
    """
    if not isinstance(profile, str) or profile not in _PROFILES:
        raise ValueError("unknown prepared learning profile")
    if type(skip_zero_reward) is not bool:
        raise TypeError("skip_zero_reward must be boolean")
    if profile == "reference":
        return PreparedLearningCircuit(config, skip_zero_reward=skip_zero_reward)
    graph = config.connectivity
    competitive = (isinstance(config.plasticity_parameters, ThreeFactorSTDPParameters)
                   and config.excitatory_budget_nS is not None)
    if graph.n_pre != graph.n_post:
        raise ValueError("native learning requires a recurrent square circuit")
    dictionary = profile == "metal-dictionary"
    if dictionary and not competitive:
        raise ValueError("metal-dictionary requires competitive learning")
    geometry = metal_edge_group_size(graph.n_pre, graph.edge_count, competitive,
                                     measured=profile == "metal-measured")
    # The checked native implementation is still maintained in evaluation;
    # import it only on explicit opt-in. Keep kernel extraction separate.
    from evaluation.native_metal_learning_chunk import NativeMetalLearningCircuit
    return NativeMetalLearningCircuit(config, skip_zero_reward=skip_zero_reward,
        packed_edge_indices=True, single_pass_projection=True, shared_post_factor=True,
        budget_identity=True, target_major=True, aggregate_edge_validity=True,
        target_block=True, projection_word=True, edge_group_size=geometry,
        **({"compact_neuron_parameters": True} if dictionary else {}))
