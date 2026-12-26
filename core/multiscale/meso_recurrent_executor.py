"""Meso-scale executor for the recurrent conductance-based LIF population.

The executor adapts the existing Torch reference population backend to the
adaptive Macro/Meso/Micro orchestration contract. It does not perform tier
conversion; callers must register a separately validated state adapter.
"""
from __future__ import annotations

from core.adaptive_multiscale_runtime import (
    TierExecutionContext,
    TierExecutionResult,
)
from core.adaptive_resolution import ResolutionTier
from core.neural_population_runtime import (
    PopulationRuntimeState,
    PopulationSimulationRequest,
    TorchRecurrentPopulationBackend,
)


class MesoRecurrentLIFTierExecutor:
    """Run the existing recurrent LIF + conductance + pair-STDP population."""

    def __init__(
        self,
        backend: TorchRecurrentPopulationBackend | None = None,
    ) -> None:
        self.backend = backend or TorchRecurrentPopulationBackend()

    def execute(self, context: TierExecutionContext) -> TierExecutionResult:
        if context.tier != ResolutionTier.MESO:
            raise ValueError("MesoRecurrentLIFTierExecutor only supports the MESO tier")
        if not isinstance(context.payload, PopulationSimulationRequest):
            raise TypeError("MESO payload must be a PopulationSimulationRequest")

        request = context.payload
        if context.state is not None:
            if not isinstance(context.state, PopulationRuntimeState):
                raise TypeError("MESO runtime state must be PopulationRuntimeState")
            if request.initial_runtime_state is not None:
                raise ValueError(
                    "state must be supplied either in context or payload, not both"
                )
            request = PopulationSimulationRequest(
                current_pA=request.current_pA,
                dt_ms=request.dt_ms,
                connectivity=request.connectivity,
                initial_weights_nS=None,
                stdp_parameters=request.stdp_parameters,
                conductance_parameters=request.conductance_parameters,
                initial_runtime_state=context.state,
            )

        initial = request.initial_runtime_state
        if initial is not None:
            if initial.logical_step != context.logical_step:
                raise ValueError("MESO payload state logical_step does not match context")
            if context.config_fingerprint is not None and (
                initial.config_fingerprint != context.config_fingerprint
            ):
                raise ValueError("MESO payload state fingerprint does not match context")
        elif context.logical_step != 0:
            raise ValueError("MESO cannot resume a nonzero logical_step without runtime state")

        result = self.backend.simulate(request)
        state = result.final_runtime_state
        return TierExecutionResult(
            output={
                "voltage_mV": result.voltage_mV,
                "spikes": result.spikes,
                "synaptic_current_pA": result.synaptic_current_pA,
                "excitatory_current_pA": result.excitatory_current_pA,
                "inhibitory_current_pA": result.inhibitory_current_pA,
                "weights_nS": result.weights_nS,
                "delta_weights_nS": result.delta_weights_nS,
                "metadata": result.metadata,
            },
            state=state,
            logical_step=state.logical_step,
            config_fingerprint=state.config_fingerprint,
        )
