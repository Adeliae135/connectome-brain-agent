"""Isolated CPU FP32 eager learned preparation with a delay-maximum cache.

Only the immutable delay-tuple reduction in the configuration property is
changed. Original numerical transaction, learner, graph/checkpoint guards,
pending shape/cap and serialization are inherited without modification.
"""
from __future__ import annotations

from pathlib import Path

from evaluation.prepared_delay_max_cache_plan import (
    MAX_FIXTURE_NEURONS, MAX_FIXTURE_EDGES, verify_source_pins,
    _bind_immutable_delay_configuration,
)

# Exact known original source bytes, not full import/environment authentication.
verify_source_pins(Path(__file__).resolve().parents[1])

import torch
from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
from core.prepared_heterogeneous_circuit import PreparedLearningCircuit, PreparedFixedCircuit
from core.synaptic_plasticity import PairSTDPParameters
from core.eligibility_traces import ThreeFactorSTDPParameters

_ORIGINAL_MAX_DELAY = HeterogeneousCircuitConfiguration.__dict__["max_delay"]


class DelayMaxCacheLearningCPU(PreparedLearningCircuit):
    """Small opt-in evaluation only; no compact guard/group/scratch stacking.

    Valid original CPU float32 inputs only, fused_active_csr_i32, reference
    validation, eager learning/dynamics, normal zero-reward skip, no flat
    history and no recheck. Reject unsupported modes; no silent switch.
    The private configuration subclass is never an exported checkpoint
    object, pickling/API or production adoption contract.
    """
    def __init__(self, config, *, skip_zero_reward=True, recheck_configuration=False,
                 projection_mode="fused_active_csr_i32", validation_mode="reference",
                 dynamics_mode="eager", learning_mode="eager", flat_history=False):
        if (skip_zero_reward is not True or recheck_configuration is not False
                or validation_mode != "reference" or dynamics_mode != "eager"
                or learning_mode != "eager" or flat_history is not False
                or projection_mode != "fused_active_csr_i32"):
            raise ValueError("unsupported isolated delay maximum cache mode")
        super().__init__(config, skip_zero_reward=skip_zero_reward,
                         recheck_configuration=recheck_configuration,
                         projection_mode=projection_mode, validation_mode=validation_mode,
                         dynamics_mode=dynamics_mode, learning_mode=learning_mode,
                         flat_history=flat_history)

    def _prepare(self, config, recheck_configuration, projection_mode, dynamics_mode):
        # This override is invoked after the original learning constructor
        # validates its ordinary flags and presence of plasticity. Restrict
        # the optional experiment to the reviewed small valid-input path.
        if (recheck_configuration is not False or projection_mode != "fused_active_csr_i32"
                or dynamics_mode != "eager"):
            raise ValueError("unsupported isolated delay maximum cache mode")
        if type(config) is not HeterogeneousCircuitConfiguration:
            raise ValueError("expected exact original delay configuration")
        if type(config.plasticity_parameters) not in (PairSTDPParameters, ThreeFactorSTDPParameters):
            raise ValueError("unsupported isolated delay maximum cache learner")
        graph = config.connectivity
        if graph.device.type != "cpu" or graph.dtype != torch.float32:
            raise ValueError("delay maximum cache requires CPU float32")
        if (not 1 <= graph.n_pre <= MAX_FIXTURE_NEURONS
                or not 1 <= graph.n_post <= MAX_FIXTURE_NEURONS
                or not 0 <= graph.edge_count <= MAX_FIXTURE_EDGES):
            raise ValueError("outside bounded delay cache fixture")
        wrapper = _bind_immutable_delay_configuration(
            config, HeterogeneousCircuitConfiguration, _ORIGINAL_MAX_DELAY)
        # Exactly the original detached graph/record copy, full fingerprint,
        # projection setup and independent graph guard. No class/identity
        # replacement after this binding, no overriding validation or numerics.
        PreparedFixedCircuit._prepare(
            self, wrapper, recheck_configuration, projection_mode, dynamics_mode)
        if (type(self._config) is not type(wrapper)
                or self._config is not self._bound_config
                or self._config.delay_steps is not config.delay_steps
                or self._config.connectivity is graph):
            raise RuntimeError("original preparation did not preserve private delay binding")
