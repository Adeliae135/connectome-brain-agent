import pytest
import torch

from core.adaptive_resolution import ResolutionTier
from core.cross_scale_feedback import (
    CrossScaleFeedbackError,
    CrossScaleFeedbackLoop,
)
from core.cross_scale_signals import CrossScaleProjection, CrossScaleSignal


def _projection(source, target):
    return CrossScaleProjection(
        source_tier=source,
        target_tier=target,
        weights=torch.ones((1, 1)),
        source_semantics="activity",
        source_units="a.u.",
        target_semantics="activity",
        target_units="a.u.",
    )


def _increment_processor(tier):
    def process(signal):
        return CrossScaleSignal(
            values=signal.values + 1,
            tier=tier,
            semantics="activity",
            units="a.u.",
            dt_ms=signal.dt_ms,
            logical_start_step=signal.logical_start_step,
        )
    return process


def _loop(processors=None):
    processors = processors or {
        tier: _increment_processor(tier) for tier in ResolutionTier
    }
    projections = {
        (ResolutionTier.MACRO, ResolutionTier.MESO): _projection(
            ResolutionTier.MACRO, ResolutionTier.MESO
        ),
        (ResolutionTier.MESO, ResolutionTier.MICRO): _projection(
            ResolutionTier.MESO, ResolutionTier.MICRO
        ),
        (ResolutionTier.MICRO, ResolutionTier.MESO): _projection(
            ResolutionTier.MICRO, ResolutionTier.MESO
        ),
        (ResolutionTier.MESO, ResolutionTier.MACRO): _projection(
            ResolutionTier.MESO, ResolutionTier.MACRO
        ),
    }
    return CrossScaleFeedbackLoop(
        processors=processors, projections=projections
    )


def test_feedback_cycle_runs_macro_meso_micro_and_returns_to_macro():
    loop = _loop()
    initial = CrossScaleSignal(
        values=torch.zeros((3, 2, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=2.0,
        logical_start_step=10,
    )

    result = loop.run(initial)

    assert len(result.stages) == 5
    assert result.macro_to_meso.tier == ResolutionTier.MESO
    assert result.meso_to_micro.tier == ResolutionTier.MICRO
    assert result.micro_to_meso.tier == ResolutionTier.MESO
    assert result.meso_to_macro.tier == ResolutionTier.MACRO
    assert result.final_macro.tier == ResolutionTier.MACRO
    torch.testing.assert_close(result.final_macro.values, torch.full((3, 2, 1), 5.0))
    for signal in result.stages:
        assert signal.dt_ms == 2.0
        assert signal.logical_start_step == 10
        assert signal.values.shape[:2] == (3, 2)


def test_feedback_loop_requires_all_four_directional_projections():
    with pytest.raises(ValueError, match="missing CrossScaleProjection"):
        CrossScaleFeedbackLoop(
            processors={tier: _increment_processor(tier) for tier in ResolutionTier},
            projections={},
        )


def test_feedback_loop_rejects_processor_time_grid_change():
    def bad_meso(signal):
        return CrossScaleSignal(
            values=signal.values,
            tier=ResolutionTier.MESO,
            semantics="activity",
            units="a.u.",
            dt_ms=signal.dt_ms * 2,
            logical_start_step=signal.logical_start_step,
        )

    processors = {
        ResolutionTier.MACRO: lambda signal: signal,
        ResolutionTier.MESO: bad_meso,
        ResolutionTier.MICRO: lambda signal: signal,
    }
    loop = _loop(processors)
    initial = CrossScaleSignal(
        values=torch.zeros((2, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )
    with pytest.raises(CrossScaleFeedbackError, match="time grid"):
        loop.run(initial)


def test_feedback_loop_rejects_wrong_initial_tier():
    loop = _loop()
    initial = CrossScaleSignal(
        values=torch.zeros((1, 1, 1)),
        tier=ResolutionTier.MESO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )
    with pytest.raises(CrossScaleFeedbackError, match="initial signal"):
        loop.run(initial)



def _scale_processor(tier, factor):
    def process(signal):
        return CrossScaleSignal(
            values=signal.values * factor,
            tier=tier,
            semantics=signal.semantics,
            units=signal.units,
            dt_ms=signal.dt_ms,
            logical_start_step=signal.logical_start_step,
        )
    return process


def test_iterative_feedback_stops_when_macro_residual_is_within_tolerance():
    loop = _loop({
        tier: _scale_processor(tier, 0.5) for tier in ResolutionTier
    })
    initial = CrossScaleSignal(
        values=torch.ones((2, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
        logical_start_step=4,
    )

    result = loop.run_until_converged(
        initial, tolerance=1e-3, max_iterations=10
    )

    assert result.converged
    assert result.iterations == 3
    assert result.residual <= 1e-3
    torch.testing.assert_close(
        result.final_signal.values,
        torch.full((2, 1, 1), 0.5 ** 15),
    )


def test_iterative_feedback_reports_iteration_limit_without_claiming_convergence():
    loop = _loop()
    initial = CrossScaleSignal(
        values=torch.zeros((1, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )

    result = loop.run_until_converged(
        initial, tolerance=1e-6, max_iterations=2, relaxation=0.5
    )

    assert not result.converged
    assert result.iterations == 2
    assert result.residual > 1e-6


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"tolerance": -1.0, "max_iterations": 2}, ValueError),
        ({"tolerance": 0.1, "max_iterations": 0}, ValueError),
        ({"tolerance": 0.1, "max_iterations": 2, "relaxation": 0.0}, ValueError),
        ({"tolerance": 0.1, "max_iterations": 2, "norm": "l2"}, ValueError),
    ],
)
def test_iterative_feedback_validates_solver_controls(kwargs, error):
    loop = _loop()
    initial = CrossScaleSignal(
        values=torch.ones((1, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )
    with pytest.raises(error):
        loop.run_until_converged(initial, **kwargs)


def test_iterative_feedback_rejects_macro_feature_space_changes():
    def expand_macro(signal):
        return CrossScaleSignal(
            values=torch.cat((signal.values, signal.values), dim=2),
            tier=ResolutionTier.MACRO,
            semantics=signal.semantics,
            units=signal.units,
            dt_ms=signal.dt_ms,
            logical_start_step=signal.logical_start_step,
        )

    processors = {
        ResolutionTier.MACRO: expand_macro,
        ResolutionTier.MESO: lambda signal: signal,
        ResolutionTier.MICRO: lambda signal: signal,
    }
    projections = {
        (ResolutionTier.MACRO, ResolutionTier.MESO): CrossScaleProjection(
            source_tier=ResolutionTier.MACRO,
            target_tier=ResolutionTier.MESO,
            weights=torch.ones((1, 2)),
            source_semantics="activity",
            source_units="a.u.",
            target_semantics="activity",
            target_units="a.u.",
        ),
        (ResolutionTier.MESO, ResolutionTier.MICRO): _projection(
            ResolutionTier.MESO, ResolutionTier.MICRO
        ),
        (ResolutionTier.MICRO, ResolutionTier.MESO): _projection(
            ResolutionTier.MICRO, ResolutionTier.MESO
        ),
        (ResolutionTier.MESO, ResolutionTier.MACRO): CrossScaleProjection(
            source_tier=ResolutionTier.MESO,
            target_tier=ResolutionTier.MACRO,
            weights=torch.ones((2, 1)),
            source_semantics="activity",
            source_units="a.u.",
            target_semantics="activity",
            target_units="a.u.",
        ),
    }
    loop = CrossScaleFeedbackLoop(processors=processors, projections=projections)
    initial = CrossScaleSignal(
        values=torch.ones((1, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )

    with pytest.raises(CrossScaleFeedbackError, match="matching Macro"):
        loop.run_until_converged(initial, tolerance=0.1, max_iterations=2)



def test_iteration_limit_returns_last_computed_macro_candidate():
    loop = _loop()
    initial = CrossScaleSignal(
        values=torch.zeros((1, 1, 1)),
        tier=ResolutionTier.MACRO,
        semantics="activity",
        units="a.u.",
        dt_ms=1.0,
    )

    result = loop.run_until_converged(
        initial, tolerance=1e-6, max_iterations=2, relaxation=0.5
    )

    assert not result.converged
    torch.testing.assert_close(
        result.final_signal.values,
        result.last_cycle.final_macro.values,
    )
    torch.testing.assert_close(
        result.final_signal.values,
        torch.full((1, 1, 1), 9.0),
    )
