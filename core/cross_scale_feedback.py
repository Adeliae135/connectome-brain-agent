"""Explicit signal-level closed-loop execution across Macro/Meso/Micro tiers.

This coordinator routes observables through caller-provided processors and
projections. It does not convert simulator state or infer biological wiring.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from core.adaptive_resolution import ResolutionTier
from core.cross_scale_signals import CrossScaleProjection, CrossScaleSignal


class CrossScaleFeedbackError(RuntimeError):
    """Raised when a feedback cycle violates its execution contract."""


SignalProcessor = Callable[[CrossScaleSignal], CrossScaleSignal]


@dataclass(frozen=True)
class CrossScaleFeedbackResult:
    """Signals emitted at each stage of one completed feedback cycle."""

    macro_to_meso: CrossScaleSignal
    meso_to_micro: CrossScaleSignal
    micro_to_meso: CrossScaleSignal
    meso_to_macro: CrossScaleSignal
    final_macro: CrossScaleSignal

    @property
    def stages(self) -> tuple[CrossScaleSignal, ...]:
        return (
            self.macro_to_meso,
            self.meso_to_micro,
            self.micro_to_meso,
            self.meso_to_macro,
            self.final_macro,
        )


class CrossScaleFeedbackLoop:
    """Run one Macro→Meso→Micro→Meso→Macro signal-feedback cycle.

    The caller supplies each tier's processor and all four directional
    projections. Each processor must return a CrossScaleSignal on the same
    time grid (same sample interval, logical start, time length, and batch).
    Feature count and semantic labels may change as defined by the next
    projection. This strict baseline intentionally performs no interpolation,
    clock-drift correction, or implicit time-step conversion.
    """

    _ROUTES = (
        (ResolutionTier.MACRO, ResolutionTier.MESO),
        (ResolutionTier.MESO, ResolutionTier.MICRO),
        (ResolutionTier.MICRO, ResolutionTier.MESO),
        (ResolutionTier.MESO, ResolutionTier.MACRO),
    )

    def __init__(
        self,
        *,
        processors: Mapping[ResolutionTier, SignalProcessor],
        projections: Mapping[
            tuple[ResolutionTier, ResolutionTier], CrossScaleProjection
        ],
    ) -> None:
        required_tiers = {
            ResolutionTier.MACRO,
            ResolutionTier.MESO,
            ResolutionTier.MICRO,
        }
        if not required_tiers.issubset(processors):
            missing = required_tiers.difference(processors)
            raise ValueError(f"missing tier processors: {sorted(t.name for t in missing)}")
        for tier in required_tiers:
            if not callable(processors[tier]):
                raise TypeError(f"processor for {tier.name} must be callable")

        for route in self._ROUTES:
            projection = projections.get(route)
            if not isinstance(projection, CrossScaleProjection):
                raise ValueError(
                    f"missing CrossScaleProjection for {route[0].name}->{route[1].name}"
                )
            if (
                projection.source_tier != route[0]
                or projection.target_tier != route[1]
            ):
                raise ValueError(
                    f"projection key does not match {route[0].name}->{route[1].name}"
                )

        self._processors = dict(processors)
        self._projections = dict(projections)

    @staticmethod
    def _validate_processor_output(
        source: CrossScaleSignal,
        output: object,
        expected_tier: ResolutionTier,
    ) -> CrossScaleSignal:
        if not isinstance(output, CrossScaleSignal):
            raise CrossScaleFeedbackError(
                f"{expected_tier.name} processor must return CrossScaleSignal"
            )
        if output.tier != expected_tier:
            raise CrossScaleFeedbackError(
                f"{expected_tier.name} processor returned a signal for {output.tier.name}"
            )
        if (
            output.dt_ms != source.dt_ms
            or output.logical_start_step != source.logical_start_step
            or output.time_steps != source.time_steps
            or output.values.shape[1] != source.values.shape[1]
        ):
            raise CrossScaleFeedbackError(
                "processor changed the time grid or batch dimension; "
                "explicit temporal resampling is required"
            )
        return output

    def _process(
        self, signal: CrossScaleSignal, tier: ResolutionTier
    ) -> CrossScaleSignal:
        result = self._processors[tier](signal)
        return self._validate_processor_output(signal, result, tier)

    def _project(
        self,
        signal: CrossScaleSignal,
        source: ResolutionTier,
        target: ResolutionTier,
    ) -> CrossScaleSignal:
        if signal.tier != source:
            raise CrossScaleFeedbackError(
                f"expected {source.name} signal before projection, got {signal.tier.name}"
            )
        return self._projections[(source, target)].apply(signal)

    def run(self, initial_macro: CrossScaleSignal) -> CrossScaleFeedbackResult:
        """Execute one complete feedback cycle from an initial Macro signal."""
        if not isinstance(initial_macro, CrossScaleSignal):
            raise TypeError("initial_macro must be a CrossScaleSignal")
        if initial_macro.tier != ResolutionTier.MACRO:
            raise CrossScaleFeedbackError("initial signal must belong to MACRO tier")

        macro_input = self._process(initial_macro, ResolutionTier.MACRO)
        macro_to_meso = self._project(
            macro_input, ResolutionTier.MACRO, ResolutionTier.MESO
        )

        meso_output = self._process(macro_to_meso, ResolutionTier.MESO)
        meso_to_micro = self._project(
            meso_output, ResolutionTier.MESO, ResolutionTier.MICRO
        )

        micro_output = self._process(meso_to_micro, ResolutionTier.MICRO)
        micro_to_meso = self._project(
            micro_output, ResolutionTier.MICRO, ResolutionTier.MESO
        )

        meso_feedback = self._process(micro_to_meso, ResolutionTier.MESO)
        meso_to_macro = self._project(
            meso_feedback, ResolutionTier.MESO, ResolutionTier.MACRO
        )

        final_macro = self._process(meso_to_macro, ResolutionTier.MACRO)
        return CrossScaleFeedbackResult(
            macro_to_meso=macro_to_meso,
            meso_to_micro=meso_to_micro,
            micro_to_meso=micro_to_meso,
            meso_to_macro=meso_to_macro,
            final_macro=final_macro,
        )
