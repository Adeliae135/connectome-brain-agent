"""Calibrated dense/sparse execution selection with hysteresis.

This controller chooses between measured Dense and Sparse implementations.
It does not assume that sparsity is faster, and it never invents a universal
activity threshold. Profiles are tied to an explicit workload/backend context.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Mapping, Sequence


class ExecutionMode(str, Enum):
    DENSE = "dense"
    SPARSE = "sparse"


@dataclass(frozen=True)
class ExecutionCostPoint:
    """Paired measured latency at one exact active-input ratio."""

    active_ratio: float
    dense_us: float
    sparse_us: float

    def __post_init__(self) -> None:
        for name in ("active_ratio", "dense_us", "sparse_us"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= float(self.active_ratio) <= 1.0:
            raise ValueError("active_ratio must be in [0, 1]")
        if self.dense_us <= 0 or self.sparse_us <= 0:
            raise ValueError("measured latencies must be positive")


@dataclass(frozen=True)
class ExecutionCostProfile:
    """Measured cost curve for one explicitly identified execution workload."""

    calibration_id: str
    backend: str
    device: str
    feature_count: int
    batch_size: int
    edge_count: int
    dtype: str
    source_commit: str
    points: tuple[ExecutionCostPoint, ...]
    benchmark_kind: str = "projection"
    post_count: int | None = None
    simulation_steps: int | None = None
    dt_ms: float | None = None
    conductance_cutoff_nS: float | None = None

    def __post_init__(self) -> None:
        for name in ("calibration_id", "backend", "device", "dtype", "source_commit"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("feature_count", "batch_size", "edge_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.benchmark_kind not in ("projection", "matched_dense_sparse_projection_conductance_lif"):
            raise ValueError("unsupported benchmark_kind")
        matched_values = (self.post_count, self.simulation_steps, self.dt_ms, self.conductance_cutoff_nS)
        if self.benchmark_kind == "matched_dense_sparse_projection_conductance_lif":
            if any(value is None for value in matched_values):
                raise ValueError("matched neural-step profiles require complete workload identity")
            for name in ("post_count", "simulation_steps"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            for name in ("dt_ms", "conductance_cutoff_nS"):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"{name} must be finite and numeric")
            if self.dt_ms <= 0 or self.conductance_cutoff_nS < 0:
                raise ValueError("matched workload timestep must be positive and cutoff non-negative")
        elif any(value is not None for value in matched_values):
            raise ValueError("projection-only profiles cannot declare matched neural-step identity")
        if len(self.points) < 2:
            raise ValueError("at least two calibration points are required")
        if any(not isinstance(point, ExecutionCostPoint) for point in self.points):
            raise TypeError("points must contain ExecutionCostPoint values")
        ratios = [point.active_ratio for point in self.points]
        if ratios != sorted(set(ratios)):
            raise ValueError("calibration active ratios must be unique and increasing")
        if ratios[0] != 0.0 or ratios[-1] != 1.0:
            raise ValueError("calibration must cover the full [0, 1] activity range")

    @classmethod
    def from_benchmark_report(
        cls,
        report: Mapping[str, object],
        *,
        calibration_id: str,
    ) -> "ExecutionCostProfile":
        """Build a profile from the event-driven benchmark JSON report."""
        try:
            environment = report["environment"]
            configuration = report["configuration"]
            results = report["results"]
            if not isinstance(environment, Mapping):
                raise TypeError("environment must be a mapping")
            if not isinstance(configuration, Mapping):
                raise TypeError("configuration must be a mapping")
            if not isinstance(results, Sequence):
                raise TypeError("results must be a sequence")
            dense: dict[float, float] = {}
            sparse: dict[float, float] = {}
            for result in results:
                if not isinstance(result, Mapping):
                    continue
                name = result.get("name")
                ratio = result.get("active_ratio")
                median = result.get("median_seconds")
                if not isinstance(name, str) or ratio is None or median is None:
                    continue
                ratio_value = float(ratio)
                latency_us = float(median) * 1_000_000.0
                if name.startswith("dense_projection_pipeline["):
                    dense[ratio_value] = latency_us
                elif name.startswith("sparse_extraction_plus_projection["):
                    sparse[ratio_value] = latency_us
            if set(dense) != set(sparse):
                raise ValueError("benchmark report has unmatched dense/sparse ratios")
            points = tuple(
                ExecutionCostPoint(ratio, dense[ratio], sparse[ratio])
                for ratio in sorted(dense)
            )
            return cls(
                calibration_id=calibration_id,
                backend=str(environment["device_type"]),
                device=str(environment["device"]),
                feature_count=int(configuration["feature_count"]),
                batch_size=int(configuration["batch_size"]),
                edge_count=int(configuration["sensory_edge_count"]),
                dtype=str(configuration["dtype"]),
                source_commit=str(environment.get("github_sha") or "unknown"),
                points=points,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid event-driven benchmark report: {exc}") from exc

    @classmethod
    def from_matched_neural_step_report(
        cls,
        report: Mapping[str, object],
        *,
        calibration_id: str,
    ) -> "ExecutionCostProfile":
        """Build a workload-bound profile from matched Dense/Sparse neural-step timings."""
        expected_kind = "matched_dense_sparse_projection_conductance_lif"
        try:
            if report.get("benchmark_kind") != expected_kind:
                raise ValueError("report is not a matched neural-step benchmark")
            environment = report["environment"]
            configuration = report["configuration"]
            results = report["results"]
            if not isinstance(environment, Mapping) or not isinstance(configuration, Mapping):
                raise TypeError("environment and configuration must be mappings")
            if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
                raise TypeError("results must be a sequence")
            dense: dict[float, float] = {}
            sparse: dict[float, float] = {}
            for result in results:
                if not isinstance(result, Mapping):
                    continue
                name = result.get("name")
                if not isinstance(name, str):
                    continue
                is_dense = name.startswith("matched_dense_neural_step[")
                is_sparse = name.startswith("matched_sparse_neural_step[")
                if not (is_dense or is_sparse):
                    continue
                ratio = result.get("active_ratio")
                median = result.get("median_seconds")
                if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                    raise ValueError("matched result has an invalid active_ratio")
                if isinstance(median, bool) or not isinstance(median, (int, float)):
                    raise ValueError("matched result has an invalid median_seconds")
                ratio_value, median_value = float(ratio), float(median)
                if not math.isfinite(ratio_value) or not 0.0 <= ratio_value <= 1.0:
                    raise ValueError("matched result active_ratio must be finite and in [0, 1]")
                if not math.isfinite(median_value) or median_value <= 0:
                    raise ValueError("matched result median_seconds must be finite and positive")
                equivalence = result.get("equivalence")
                if not isinstance(equivalence, Mapping) or equivalence.get("equivalent") is not True:
                    raise ValueError("matched result lacks a passing Dense/Sparse equivalence record")
                target = dense if is_dense else sparse
                if ratio_value in target:
                    raise ValueError("matched report contains duplicate mode/ratio measurements")
                target[ratio_value] = median_value * 1_000_000.0
            if not dense or set(dense) != set(sparse):
                raise ValueError("matched benchmark report has missing or unmatched Dense/Sparse ratios")
            points = tuple(ExecutionCostPoint(ratio, dense[ratio], sparse[ratio]) for ratio in sorted(dense))
            return cls(
                calibration_id=calibration_id,
                backend=str(environment["device_type"]),
                device=str(environment["device"]),
                feature_count=int(configuration["n_pre"]),
                batch_size=int(configuration["batch_size"]),
                edge_count=int(configuration["edge_count"]),
                dtype=str(configuration["dtype"]),
                source_commit=str(environment.get("github_sha") or "unknown"),
                points=points,
                benchmark_kind=expected_kind,
                post_count=int(configuration["n_post"]),
                simulation_steps=int(configuration["steps"]),
                dt_ms=float(configuration["dt_ms"]),
                conductance_cutoff_nS=float(configuration["conductance_cutoff_nS"]),
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"invalid matched neural-step benchmark report: {exc}") from exc

    def estimate_us(self, mode: ExecutionMode, active_ratio: float) -> float:
        """Linearly interpolate measured latency; never extrapolate."""
        if not isinstance(mode, ExecutionMode):
            raise TypeError("mode must be an ExecutionMode")
        if isinstance(active_ratio, bool) or not isinstance(active_ratio, (int, float)):
            raise TypeError("active_ratio must be numeric")
        ratio = float(active_ratio)
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("active_ratio must be finite and in [0, 1]")
        values = [
            point.dense_us if mode is ExecutionMode.DENSE else point.sparse_us
            for point in self.points
        ]
        ratios = [point.active_ratio for point in self.points]
        if ratio <= ratios[0]:
            return values[0]
        if ratio >= ratios[-1]:
            return values[-1]
        for index in range(1, len(ratios)):
            if ratio <= ratios[index]:
                left_ratio, right_ratio = ratios[index - 1], ratios[index]
                fraction = (ratio - left_ratio) / (right_ratio - left_ratio)
                return values[index - 1] + fraction * (values[index] - values[index - 1])
        raise RuntimeError("unreachable interpolation state")


@dataclass(frozen=True)
class AdaptiveExecutionState:
    """Caller-owned state used to provide deterministic hysteresis."""

    mode: ExecutionMode | None = None
    last_mode_change_step: int = -1
    last_step: int = -1
    calibration_id: str | None = None

    def __post_init__(self) -> None:
        if self.mode is not None and not isinstance(self.mode, ExecutionMode):
            raise TypeError("mode must be an ExecutionMode or None")
        for name in ("last_mode_change_step", "last_step"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < -1:
                raise ValueError(f"{name} must be an integer >= -1")
        if self.last_mode_change_step > self.last_step:
            raise ValueError("last mode change cannot be after last_step")
        if self.calibration_id is not None and (
            not isinstance(self.calibration_id, str) or not self.calibration_id.strip()
        ):
            raise ValueError("calibration_id must be a non-empty string or None")


@dataclass(frozen=True)
class AdaptiveExecutionDecision:
    mode: ExecutionMode
    active_ratio: float
    estimated_dense_us: float
    estimated_sparse_us: float
    selected_estimate_us: float
    switched: bool
    calibration_id: str


class AdaptiveExecutionController:
    """Select Dense or Sparse from a measured profile, with anti-thrashing rules.

    The caller supplies a profile calibrated for the exact backend/workload.
    Near-equal estimates retain the current mode. A minimum dwell interval
    prevents rapid mode changes when activity fluctuates around the crossover.
    """

    def __init__(
        self,
        profile: ExecutionCostProfile,
        *,
        minimum_relative_gain: float = 0.05,
        minimum_dwell_steps: int = 3,
    ) -> None:
        if not isinstance(profile, ExecutionCostProfile):
            raise TypeError("profile must be an ExecutionCostProfile")
        if (
            isinstance(minimum_relative_gain, bool)
            or not isinstance(minimum_relative_gain, (int, float))
            or not math.isfinite(float(minimum_relative_gain))
            or not 0.0 <= float(minimum_relative_gain) < 1.0
        ):
            raise ValueError("minimum_relative_gain must be finite and in [0, 1)")
        if (
            isinstance(minimum_dwell_steps, bool)
            or not isinstance(minimum_dwell_steps, int)
            or minimum_dwell_steps < 0
        ):
            raise ValueError("minimum_dwell_steps must be a non-negative integer")
        self.profile = profile
        self.minimum_relative_gain = float(minimum_relative_gain)
        self.minimum_dwell_steps = minimum_dwell_steps

    def select(
        self,
        active_event_count: int,
        total_input_count: int,
        *,
        step_index: int,
        state: AdaptiveExecutionState | None = None,
        post_count: int | None = None,
        simulation_steps: int | None = None,
        dt_ms: float | None = None,
        conductance_cutoff_nS: float | None = None,
        pre_count: int | None = None,
        batch_size: int | None = None,
        edge_count: int | None = None,
        dtype: str | None = None,
        backend: str | None = None,
        device: str | None = None,
    ) -> tuple[AdaptiveExecutionDecision, AdaptiveExecutionState]:
        if isinstance(active_event_count, bool) or not isinstance(active_event_count, int):
            raise TypeError("active_event_count must be an integer")
        if isinstance(total_input_count, bool) or not isinstance(total_input_count, int):
            raise TypeError("total_input_count must be an integer")
        if total_input_count < 1 or not 0 <= active_event_count <= total_input_count:
            raise ValueError("event counts must satisfy 0 <= active <= total and total > 0")
        if self.profile.benchmark_kind == "matched_dense_sparse_projection_conductance_lif":
            supplied = (post_count, simulation_steps, dt_ms, conductance_cutoff_nS, pre_count, batch_size, edge_count, dtype, backend, device)
            if any(value is None for value in supplied):
                raise ValueError("matched neural-step selection requires post_count, simulation_steps, dt_ms, and conductance_cutoff_nS")
            if (post_count != self.profile.post_count or simulation_steps != self.profile.simulation_steps
                    or pre_count != self.profile.feature_count or batch_size != self.profile.batch_size
                    or edge_count != self.profile.edge_count):
                raise ValueError("runtime population, connectivity, or simulation length does not match matched calibration")
            if dtype != self.profile.dtype or backend != self.profile.backend or device != self.profile.device:
                raise ValueError("runtime dtype, backend, or device does not match matched calibration")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (dt_ms, conductance_cutoff_nS)):
                raise ValueError("runtime timestep and cutoff must be finite numeric values")
            if not math.isclose(float(dt_ms), float(self.profile.dt_ms), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("runtime dt_ms does not match matched calibration")
            if not math.isclose(float(conductance_cutoff_nS), float(self.profile.conductance_cutoff_nS), rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("runtime conductance cutoff does not match matched calibration")
        elif any(value is not None for value in (post_count, simulation_steps, dt_ms, conductance_cutoff_nS, pre_count, batch_size, edge_count, dtype, backend, device)):
            raise ValueError("workload identity arguments are only valid with a matched neural-step profile")
        expected_inputs = self.profile.feature_count * self.profile.batch_size
        if total_input_count != expected_inputs:
            raise ValueError(
                "total_input_count must match the calibrated batch_size * feature_count"
            )
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            raise ValueError("step_index must be a non-negative integer")
        current_state = state or AdaptiveExecutionState()
        if not isinstance(current_state, AdaptiveExecutionState):
            raise TypeError("state must be an AdaptiveExecutionState or None")
        if step_index <= current_state.last_step:
            raise ValueError("step_index must increase strictly")
        if current_state.calibration_id not in (None, self.profile.calibration_id):
            raise ValueError("state belongs to a different calibration profile")

        ratio = active_event_count / total_input_count
        dense_us = self.profile.estimate_us(ExecutionMode.DENSE, ratio)
        sparse_us = self.profile.estimate_us(ExecutionMode.SPARSE, ratio)
        candidate = (
            ExecutionMode.SPARSE if sparse_us < dense_us else ExecutionMode.DENSE
        )
        switched = False

        if current_state.mode is None:
            selected = candidate
            changed_step = step_index
        else:
            selected = current_state.mode
            changed_step = current_state.last_mode_change_step
            if candidate is not current_state.mode:
                dwell_elapsed = step_index - current_state.last_mode_change_step
                current_cost = (
                    dense_us if current_state.mode is ExecutionMode.DENSE else sparse_us
                )
                candidate_cost = (
                    dense_us if candidate is ExecutionMode.DENSE else sparse_us
                )
                relative_gain = (current_cost - candidate_cost) / current_cost
                if (
                    dwell_elapsed >= self.minimum_dwell_steps
                    and relative_gain >= self.minimum_relative_gain
                ):
                    selected = candidate
                    changed_step = step_index
                    switched = True

        selected_us = dense_us if selected is ExecutionMode.DENSE else sparse_us
        decision = AdaptiveExecutionDecision(
            mode=selected,
            active_ratio=ratio,
            estimated_dense_us=dense_us,
            estimated_sparse_us=sparse_us,
            selected_estimate_us=selected_us,
            switched=switched,
            calibration_id=self.profile.calibration_id,
        )
        next_state = AdaptiveExecutionState(
            mode=selected,
            last_mode_change_step=changed_step,
            last_step=step_index,
            calibration_id=self.profile.calibration_id,
        )
        return decision, next_state
