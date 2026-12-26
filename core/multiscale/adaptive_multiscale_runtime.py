"""Orchestrate circuit execution across adaptive Macro/Meso/Micro tiers.

The runtime deliberately separates scheduling from model-specific execution.
Tier executors and state-transition adapters must be registered explicitly;
missing implementations never trigger a silent fallback or lossy conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from core.adaptive_resolution import (
    AdaptiveResolutionScheduler,
    CircuitDemand,
    ResolutionPlan,
    ResolutionTier,
)


class AdaptiveRuntimeError(RuntimeError):
    """Base error for adaptive multi-scale execution."""


class MissingTierExecutorError(AdaptiveRuntimeError):
    """Raised when a selected tier has no registered executor."""


class MissingStateAdapterError(AdaptiveRuntimeError):
    """Raised when a live circuit needs an unregistered tier conversion."""


class StateTransitionError(AdaptiveRuntimeError):
    """Raised when a tier adapter fails to preserve logical continuity."""


@dataclass(frozen=True)
class CircuitRuntimeState:
    """Caller-owned state envelope carried between execution calls."""

    circuit_id: str
    tier: ResolutionTier
    state: object
    logical_step: int
    config_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.circuit_id, str) or not self.circuit_id.strip():
            raise ValueError("circuit_id must be a non-empty string")
        if not isinstance(self.tier, ResolutionTier):
            raise TypeError("tier must be a ResolutionTier")
        if isinstance(self.logical_step, bool) or not isinstance(self.logical_step, int):
            raise TypeError("logical_step must be an integer")
        if self.logical_step < 0:
            raise ValueError("logical_step must be non-negative")
        if not isinstance(self.config_fingerprint, str) or not self.config_fingerprint.strip():
            raise ValueError("config_fingerprint must be a non-empty string")


@dataclass(frozen=True)
class CircuitExecutionRequest:
    """One circuit's demand, tier-specific input payload, and optional prior state."""

    demand: CircuitDemand
    payload: object
    initial_state: CircuitRuntimeState | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.demand, CircuitDemand):
            raise TypeError("demand must be a CircuitDemand")
        if self.initial_state is not None:
            if not isinstance(self.initial_state, CircuitRuntimeState):
                raise TypeError("initial_state must be a CircuitRuntimeState")
            if self.initial_state.circuit_id != self.demand.circuit_id:
                raise ValueError("initial state circuit_id does not match demand")


@dataclass(frozen=True)
class TierExecutionContext:
    """Inputs supplied to one explicitly selected tier executor."""

    circuit_id: str
    tier: ResolutionTier
    payload: object
    state: object | None
    logical_step: int
    config_fingerprint: str | None


@dataclass(frozen=True)
class TierExecutionResult:
    """Output and complete resumable state returned by a tier executor."""

    output: object
    state: object
    logical_step: int
    config_fingerprint: str


class TierExecutor(Protocol):
    """Adapter around a concrete Macro, Meso, or Micro simulation engine."""

    def execute(self, context: TierExecutionContext) -> TierExecutionResult:
        """Execute one circuit without mutating caller-owned input state."""


class TierStateAdapter(Protocol):
    """Explicit conversion between two representations of the same circuit."""

    def convert(
        self,
        state: CircuitRuntimeState,
        target_tier: ResolutionTier,
    ) -> CircuitRuntimeState:
        """Convert state while preserving its logical simulation time."""


@dataclass(frozen=True)
class CircuitExecutionRecord:
    circuit_id: str
    tier: ResolutionTier
    previous_tier: ResolutionTier | None
    logical_step_before: int
    logical_step_after: int
    estimated_cost: float
    output: object


@dataclass(frozen=True)
class AdaptiveMultiScaleResult:
    """A completed plan plus states the caller may commit atomically."""

    plan: ResolutionPlan
    records: tuple[CircuitExecutionRecord, ...]
    states: Mapping[str, CircuitRuntimeState]

    @property
    def by_circuit(self) -> dict[str, CircuitExecutionRecord]:
        return {record.circuit_id: record for record in self.records}


class AdaptiveMultiScaleRuntime:
    """Execute a scheduler plan through explicitly registered tier adapters.

    This class does not invent a Macro model or assume that a Meso state can be
    represented as a Micro state. The application supplies model-specific
    executors and, when changing tiers, a scientifically validated adapter.
    """

    def __init__(
        self,
        scheduler: AdaptiveResolutionScheduler | None = None,
    ) -> None:
        self.scheduler = scheduler or AdaptiveResolutionScheduler()
        self._executors: dict[ResolutionTier, TierExecutor] = {}
        self._state_adapters: dict[
            tuple[ResolutionTier, ResolutionTier], TierStateAdapter
        ] = {}

    def register_executor(
        self,
        tier: ResolutionTier,
        executor: TierExecutor,
    ) -> None:
        if not isinstance(tier, ResolutionTier):
            raise TypeError("tier must be a ResolutionTier")
        if not callable(getattr(executor, "execute", None)):
            raise TypeError("executor must provide execute(context)")
        if tier in self._executors:
            raise ValueError(f"an executor is already registered for {tier.name}")
        self._executors[tier] = executor

    def register_state_adapter(
        self,
        source_tier: ResolutionTier,
        target_tier: ResolutionTier,
        adapter: TierStateAdapter,
    ) -> None:
        if not isinstance(source_tier, ResolutionTier) or not isinstance(
            target_tier, ResolutionTier
        ):
            raise TypeError("source_tier and target_tier must be ResolutionTier")
        if source_tier == target_tier:
            raise ValueError("same-tier state reuse does not need an adapter")
        if not callable(getattr(adapter, "convert", None)):
            raise TypeError("adapter must provide convert(state, target_tier)")
        key = (source_tier, target_tier)
        if key in self._state_adapters:
            raise ValueError(
                f"a state adapter is already registered for "
                f"{source_tier.name}->{target_tier.name}"
            )
        self._state_adapters[key] = adapter

    def run(
        self,
        requests: tuple[CircuitExecutionRequest, ...] | list[CircuitExecutionRequest],
        *,
        budget: float,
    ) -> AdaptiveMultiScaleResult:
        """Plan and execute all circuits; return new states only on full success.

        Executors and adapters are required to be functional with respect to
        input state. The runtime itself does not persist or mutate live circuit
        state: callers commit the returned state mapping after this call
        succeeds. This avoids a partially committed runtime-owned state map.
        """
        items = tuple(requests)
        if any(not isinstance(item, CircuitExecutionRequest) for item in items):
            raise TypeError("requests must contain CircuitExecutionRequest records")
        circuit_ids = [item.demand.circuit_id for item in items]
        if len(circuit_ids) != len(set(circuit_ids)):
            raise ValueError("request circuit_id values must be unique")

        plan = self.scheduler.plan((item.demand for item in items), budget=budget)
        decisions = plan.by_circuit
        records: list[CircuitExecutionRecord] = []
        next_states: dict[str, CircuitRuntimeState] = {}

        for request in sorted(items, key=lambda item: item.demand.circuit_id):
            circuit_id = request.demand.circuit_id
            target_tier = decisions[circuit_id].tier
            prior = request.initial_state
            previous_tier = prior.tier if prior is not None else None
            logical_step_before = prior.logical_step if prior is not None else 0

            if prior is not None and prior.tier != target_tier:
                adapter = self._state_adapters.get((prior.tier, target_tier))
                if adapter is None:
                    raise MissingStateAdapterError(
                        f"no state adapter registered for "
                        f"{prior.tier.name}->{target_tier.name} ({circuit_id})"
                    )
                converted = adapter.convert(prior, target_tier)
                if not isinstance(converted, CircuitRuntimeState):
                    raise StateTransitionError(
                        "state adapter must return CircuitRuntimeState"
                    )
                if converted.circuit_id != circuit_id:
                    raise StateTransitionError("state adapter changed circuit_id")
                if converted.tier != target_tier:
                    raise StateTransitionError("state adapter returned the wrong tier")
                if converted.logical_step != logical_step_before:
                    raise StateTransitionError(
                        "tier conversion must preserve logical_step exactly"
                    )
                prior = converted

            executor = self._executors.get(target_tier)
            if executor is None:
                raise MissingTierExecutorError(
                    f"no executor registered for selected tier {target_tier.name}"
                )

            context = TierExecutionContext(
                circuit_id=circuit_id,
                tier=target_tier,
                payload=request.payload,
                state=prior.state if prior is not None else None,
                logical_step=logical_step_before,
                config_fingerprint=(
                    prior.config_fingerprint if prior is not None else None
                ),
            )
            result = executor.execute(context)
            if not isinstance(result, TierExecutionResult):
                raise TypeError("tier executor must return TierExecutionResult")
            if isinstance(result.logical_step, bool) or not isinstance(
                result.logical_step, int
            ):
                raise ValueError("executor logical_step must be an integer")
            if result.logical_step < logical_step_before:
                raise ValueError("executor cannot move logical_step backwards")
            if not isinstance(result.config_fingerprint, str) or not result.config_fingerprint.strip():
                raise ValueError("executor must return a non-empty config_fingerprint")

            next_state = CircuitRuntimeState(
                circuit_id=circuit_id,
                tier=target_tier,
                state=result.state,
                logical_step=result.logical_step,
                config_fingerprint=result.config_fingerprint,
            )
            next_states[circuit_id] = next_state
            records.append(
                CircuitExecutionRecord(
                    circuit_id=circuit_id,
                    tier=target_tier,
                    previous_tier=previous_tier,
                    logical_step_before=logical_step_before,
                    logical_step_after=result.logical_step,
                    estimated_cost=decisions[circuit_id].estimated_cost,
                    output=result.output,
                )
            )

        return AdaptiveMultiScaleResult(
            plan=plan,
            records=tuple(records),
            states=dict(next_states),
        )
