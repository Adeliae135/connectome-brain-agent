"""Opt-in CPU Ornstein-Uhlenbeck current reference for heterogeneous AdEx.

No empirical noise default, global RNG, runtime wiring, or changed AdEx kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import platform
import sys
from typing import Any, Mapping

import torch

from core.dynamics.adaptive_dynamics import AdExState
from core.dynamics.heterogeneous_adex import (
    HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron,
)

SECTION = "stochastic_ou_adex_runtime"
SCHEMA_VERSION = 2
MODEL = "heterogeneous-adex-ou-current-left-held-v2"
RNG_ENGINE = "torch-cpu-generator-randn-same-shape-step-v1"
_DTYPES = (torch.float32, torch.float64)


def _number(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be an explicit real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _seed(value):
    if _integer(value, "seed") >= 2**63:
        raise ValueError("seed must be less than 2**63")
    return value


def _rng_context():
    # Exact continuation is only promised within the same CPU RNG context.
    # This records the observed context; it does not change global settings.
    probe = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
    capability = probe() if callable(probe) else "unreported"
    if type(capability) is not str or not capability:
        raise ValueError("invalid CPU dispatch capability context")
    return (RNG_ENGINE, str(torch.__version__), str(torch.version.git_version),
            platform.system(), platform.machine(), sys.byteorder,
            torch.get_num_threads(), capability)


@dataclass(frozen=True)
class StochasticOUAdExConfiguration:
    """Explicit engineering parameters; tau is intended to be fixed prospectively."""
    neurons: HeterogeneousAdExConfiguration
    dt_ms: float
    substeps: int
    noise_tau_ms: float
    noise_stationary_std_pA: float

    def __post_init__(self):
        if not isinstance(self.neurons, HeterogeneousAdExConfiguration):
            raise TypeError("neurons must be an ordered heterogeneous AdEx configuration")
        dt = _number(self.dt_ms, "dt_ms", positive=True)
        substeps = _integer(self.substeps, "substeps", 1)
        tau = _number(self.noise_tau_ms, "noise_tau_ms", positive=True)
        std = _number(self.noise_stationary_std_pA, "noise_stationary_std_pA")
        try:
            ratio, inner_dt = dt / tau, dt / substeps
        except OverflowError as exc:
            raise ValueError("time ratios must be finite positive") from exc
        if not (math.isfinite(ratio) and ratio > 0 and math.isfinite(inner_dt) and inner_dt > 0):
            raise ValueError("time ratios must be finite positive")
        object.__setattr__(self, "dt_ms", dt)
        object.__setattr__(self, "noise_tau_ms", tau)
        object.__setattr__(self, "noise_stationary_std_pA", std)

    def fingerprint(self):
        payload = {
            "schema_version": SCHEMA_VERSION, "model": MODEL, "rng_engine": RNG_ENGINE,
            "neuron_fingerprint": self.neurons.fingerprint(dt_ms=self.dt_ms, substeps=self.substeps),
            "noise_tau_ms": self.noise_tau_ms,
            "noise_stationary_std_pA": self.noise_stationary_std_pA,
            "noise_initialization": "zero-transient",
        }
        return hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")).hexdigest()

    def coefficients(self, dtype):
        """Exact OU sampled-transition coefficients, rounded once to CPU dtype."""
        if dtype not in _DTYPES:
            raise TypeError("stochastic reference supports CPU float32 or float64 only")
        ratio = self.dt_ms / self.noise_tau_ms
        try:
            a = torch.tensor(math.exp(-ratio), dtype=dtype, device="cpu")
            b = torch.tensor(
                self.noise_stationary_std_pA * math.sqrt(-math.expm1(-2.0 * ratio)),
                dtype=dtype, device="cpu",
            )
        except (RuntimeError, OverflowError) as exc:
            raise ValueError("noise coefficients not representable in requested dtype") from exc
        if self.noise_stationary_std_pA > 0:
            if not (torch.isfinite(a).item() and torch.isfinite(b).item()
                    and 0 <= a.item() < 1 and b.item() > 0):
                raise ValueError("positive-noise coefficients not representable in requested dtype")
        return a, b


def _trajectory_fingerprint(config_fingerprint, batch_size, dtype, seed, context):
    payload = {"schema_version": SCHEMA_VERSION, "model": MODEL,
               "config_fingerprint": config_fingerprint, "genesis_batch_size": batch_size,
               "genesis_dtype": dtype, "seed": seed, "rng_context": list(context)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _check_config(config):
    if not isinstance(config, StochasticOUAdExConfiguration):
        raise TypeError("expected StochasticOUAdExConfiguration")


def _tensor(value, name, *, shape=None, dtype=None):
    if not torch.is_tensor(value) or value.layout != torch.strided:
        raise TypeError(f"{name} must be a strided tensor")
    if value.device.type != "cpu" or value.dtype not in _DTYPES:
        raise ValueError(f"{name} must be CPU float32 or float64")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name} shape mismatch")
    if dtype is not None and value.dtype != dtype:
        raise ValueError(f"{name} dtype mismatch")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must be finite")
    return value


def _owned(tensor):
    return tensor.detach().clone().contiguous()


def _neuron_shape(neuron, config):
    if not isinstance(neuron, AdExState):
        raise TypeError("neuron must be an AdExState")
    v = _tensor(neuron.voltage_mV, "voltage")
    if v.ndim != 2 or v.shape[0] < 1 or v.shape[1] != len(config.neurons.neuron_ids):
        raise ValueError("neuron shape must be [batch, ordered neuron]")
    _tensor(neuron.adaptation_pA, "adaptation", shape=v.shape, dtype=v.dtype)
    return tuple(v.shape), v.dtype


def _copy_neuron(neuron):
    return AdExState(_owned(neuron.voltage_mV), _owned(neuron.adaptation_pA))


@dataclass(frozen=True)
class StochasticOUAdExRuntimeState:
    """Caller-owned boundary state; tensors remain mutable by their owner."""
    neuron: AdExState
    noise_current_pA: torch.Tensor
    rng_state: torch.Tensor
    seed: int
    logical_step: int
    rng_draw_steps: int
    config_fingerprint: str
    neuron_ids: tuple[str, ...]
    rng_context: tuple
    genesis_batch_size: int
    genesis_dtype: str
    trajectory_fingerprint: str

    def validate(self, config):
        _validated_generator(self, config)

    def to_sections(self, *, config: StochasticOUAdExConfiguration) -> dict[str, Any]:
        self.validate(config)
        return {SECTION: {
            "schema_version": SCHEMA_VERSION,
            "logical_step": self.logical_step,
            "rng_draw_steps": self.rng_draw_steps,
            "config_fingerprint": self.config_fingerprint,
            "neuron_ids": list(self.neuron_ids),
            "batch_size": self.genesis_batch_size,
            "dtype": self.genesis_dtype,
            "trajectory_fingerprint": self.trajectory_fingerprint,
            "seed": self.seed,
            "rng_context": list(self.rng_context),
            "voltage_mV": _owned(self.neuron.voltage_mV),
            "adaptation_pA": _owned(self.neuron.adaptation_pA),
            "noise_current_pA": _owned(self.noise_current_pA),
            "rng_state": _owned(self.rng_state),
        }}

    @classmethod
    def from_sections(cls, sections: Mapping[str, Any], *,
                      config: StochasticOUAdExConfiguration,
                      expected_logical_step: int | None = None):
        _check_config(config)
        fields = {"schema_version", "logical_step", "rng_draw_steps", "config_fingerprint", "neuron_ids",
                  "batch_size", "dtype", "trajectory_fingerprint", "seed", "rng_context", "voltage_mV",
                  "adaptation_pA", "noise_current_pA", "rng_state"}
        if not isinstance(sections, Mapping) or SECTION not in sections:
            raise ValueError("missing stochastic OU AdEx checkpoint section")
        s = sections[SECTION]
        if not isinstance(s, Mapping) or set(s) != fields:
            raise ValueError("stochastic OU AdEx checkpoint fields mismatch")
        if type(s["schema_version"]) is not int or s["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported stochastic OU AdEx checkpoint schema")
        if not isinstance(s["neuron_ids"], (list, tuple)) or not isinstance(s["rng_context"], (list, tuple)):
            raise ValueError("invalid checkpoint identity or RNG context")
        n = AdExState(s["voltage_mV"], s["adaptation_pA"])
        shape, dtype = _neuron_shape(n, config)
        if (_integer(s["batch_size"], "batch_size", 1) != shape[0]
                or type(s["dtype"]) is not str or s["dtype"] != str(dtype)):
            raise ValueError("checkpoint batch size or dtype mismatch")
        raw = cls(n, s["noise_current_pA"], s["rng_state"], s["seed"], s["logical_step"],
                  s["rng_draw_steps"], s["config_fingerprint"], tuple(s["neuron_ids"]), tuple(s["rng_context"]),
                  s["batch_size"], s["dtype"], s["trajectory_fingerprint"])
        raw.validate(config)
        if expected_logical_step is not None:
            _integer(expected_logical_step, "expected_logical_step")
            if raw.logical_step != expected_logical_step:
                raise ValueError("checkpoint logical_step differs from enclosing snapshot")
        # No device or dtype conversion of the RNG or logical trajectory.
        return _copy_runtime(raw)


def _copy_runtime(state):
    return StochasticOUAdExRuntimeState(
        _copy_neuron(state.neuron), _owned(state.noise_current_pA), _owned(state.rng_state),
        state.seed, state.logical_step, state.rng_draw_steps, state.config_fingerprint, state.neuron_ids,
        state.rng_context, state.genesis_batch_size, state.genesis_dtype,
        state.trajectory_fingerprint,
    )


def _validated_generator(state, config):
    _check_config(config)
    if not isinstance(state, StochasticOUAdExRuntimeState):
        raise TypeError("expected StochasticOUAdExRuntimeState")
    _integer(state.logical_step, "logical_step")
    if _integer(state.rng_draw_steps, "rng_draw_steps") != (
            state.logical_step if config.noise_stationary_std_pA > 0 else 0):
        raise ValueError("RNG draw-step counter mismatch")
    seed = _seed(state.seed)
    if (type(state.neuron_ids) is not tuple
            or any(type(i) is not str for i in state.neuron_ids)
            or state.neuron_ids != config.neurons.neuron_ids
            or type(state.config_fingerprint) is not str
            or state.config_fingerprint != config.fingerprint()):
        raise ValueError("stochastic OU AdEx checkpoint configuration mismatch")
    context = _rng_context()
    if (type(state.rng_context) is not tuple or len(state.rng_context) != len(context)
            or any(type(a) is not type(b) or a != b for a, b in zip(state.rng_context, context))):
        raise ValueError("CPU RNG context mismatch; exact continuation not admitted")
    shape, dtype = _neuron_shape(state.neuron, config)
    if (_integer(state.genesis_batch_size, "genesis_batch_size", 1) != shape[0]
            or type(state.genesis_dtype) is not str or state.genesis_dtype != str(dtype)):
        raise ValueError("stochastic OU AdEx genesis geometry mismatch")
    expected_trajectory = _trajectory_fingerprint(
        state.config_fingerprint, state.genesis_batch_size, state.genesis_dtype, seed, context,
    )
    if type(state.trajectory_fingerprint) is not str or state.trajectory_fingerprint != expected_trajectory:
        raise ValueError("stochastic OU AdEx trajectory fingerprint mismatch")
    config.coefficients(dtype)
    noise = _tensor(state.noise_current_pA, "noise current", shape=shape, dtype=dtype)
    if (state.logical_step == 0 or config.noise_stationary_std_pA == 0) and torch.count_nonzero(noise).item():
        raise ValueError("genesis/zero-noise checkpoint must have zero noise current")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fresh = gen.get_state()
    rng = state.rng_state
    if (not torch.is_tensor(rng) or rng.layout != torch.strided or rng.device.type != "cpu"
            or rng.dtype != torch.uint8 or rng.ndim != 1 or rng.shape != fresh.shape
            or not rng.is_contiguous()):
        raise ValueError("invalid CPU RNG state tensor")
    if (state.logical_step == 0 or config.noise_stationary_std_pA == 0) and not torch.equal(rng, fresh):
        raise ValueError("genesis/zero-noise RNG must be unconsumed")
    try:
        gen.set_state(_owned(rng))
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("invalid CPU RNG state payload") from exc
    if gen.initial_seed() != seed:
        raise ValueError("CPU RNG state seed mismatch")
    return gen


def initialize_stochastic_ou_adex(
    config: StochasticOUAdExConfiguration, *, batch_size: int, seed: int,
    dtype: torch.dtype, initial_neuron: AdExState | None = None,
) -> StochasticOUAdExRuntimeState:
    """Start a new explicit-seed, zero-OU-state trajectory (not stationary genesis)."""
    _check_config(config)
    _integer(batch_size, "batch_size", 1)
    _seed(seed)
    config.coefficients(dtype)
    model = HeterogeneousAdExNeuron(config.neurons)
    neuron = (model.initial_state(batch_size, device="cpu", dtype=dtype)
              if initial_neuron is None else initial_neuron)
    shape, actual_dtype = _neuron_shape(neuron, config)
    if shape[0] != batch_size or actual_dtype != dtype:
        raise ValueError("initial neuron batch size/dtype mismatch")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    fingerprint, context, dtype_name = config.fingerprint(), _rng_context(), str(dtype)
    state = StochasticOUAdExRuntimeState(
        _copy_neuron(neuron), torch.zeros(shape, dtype=dtype, device="cpu"),
        _owned(generator.get_state()), seed, 0, 0, fingerprint,
        config.neurons.neuron_ids, context, batch_size, dtype_name,
        _trajectory_fingerprint(fingerprint, batch_size, dtype_name, seed, context),
    )
    state.validate(config)
    return state


@dataclass(frozen=True)
class StochasticOUAdExTrace:
    voltage_mV: torch.Tensor
    spikes: torch.Tensor
    adaptation_pA: torch.Tensor
    applied_noise_pA: torch.Tensor
    final_state: StochasticOUAdExRuntimeState


def run_stochastic_ou_adex_chunk(
    config: StochasticOUAdExConfiguration, current_pA: torch.Tensor, *,
    initial_runtime_state: StochasticOUAdExRuntimeState, max_trace_elements: int,
    synaptic_current_pA: torch.Tensor | None = None,
) -> StochasticOUAdExTrace:
    """Advance outer ticks once, hold left OU sample, return fresh state and trace.

    max_trace_elements is a caller cap on four returned trace tensor element
    counts, not an allocator/RSS or wall-time claim. Input cursors are external.
    """
    _check_config(config)
    cap = _integer(max_trace_elements, "max_trace_elements", 1)
    generator = _validated_generator(initial_runtime_state, config)
    shape, dtype = _neuron_shape(initial_runtime_state.neuron, config)
    current = _tensor(current_pA, "current", dtype=dtype)
    if current.ndim != 3 or current.shape[0] < 1 or tuple(current.shape[1:]) != shape:
        raise ValueError("current shape must be [time, batch, ordered neuron]")
    if 4 * current.numel() > cap:
        raise ValueError("requested trace elements exceed caller cap")
    if synaptic_current_pA is not None:
        _tensor(synaptic_current_pA, "synaptic current", shape=current.shape, dtype=dtype)
    model = HeterogeneousAdExNeuron(config.neurons)
    a, b = config.coefficients(dtype)
    enabled = config.noise_stationary_std_pA > 0
    state = _copy_neuron(initial_runtime_state.neuron)
    eta = _owned(initial_runtime_state.noise_current_pA)
    voltages, spikes, adaptations, applied = [], [], [], []
    # All transitions and RNG consumption remain local until successful return.
    # No global RNG, in-place caller update, or noise draw in the zero arm.
    with torch.no_grad():
        for index, drive in enumerate(current.unbind(0)):
            applied.append(eta)
            # A zero latent current must preserve the supplied drive bits,
            # including signed zero. At genuine genesis bypass addition entirely.
            if not enabled or initial_runtime_state.logical_step + index == 0:
                applied_drive = drive
            else:
                applied_drive = torch.where(eta == 0, drive, drive + eta)
            syn = None if synaptic_current_pA is None else synaptic_current_pA[index]
            state, emitted = model.step(applied_drive, state, dt_ms=config.dt_ms,
                                        substeps=config.substeps, synaptic_current_pA=syn)
            _neuron_shape(state, config)
            voltages.append(state.voltage_mV)
            spikes.append(emitted)
            adaptations.append(state.adaptation_pA)
            if enabled:
                eps = torch.randn(shape, generator=generator, dtype=dtype, device="cpu")
                eta = a * eta + b * eps
                _tensor(eta, "updated noise current", shape=shape, dtype=dtype)
        final = StochasticOUAdExRuntimeState(
            _copy_neuron(state), _owned(eta), _owned(generator.get_state()),
            initial_runtime_state.seed, initial_runtime_state.logical_step + current.shape[0],
            initial_runtime_state.rng_draw_steps + (current.shape[0] if enabled else 0),
            initial_runtime_state.config_fingerprint, initial_runtime_state.neuron_ids,
            initial_runtime_state.rng_context, initial_runtime_state.genesis_batch_size,
            initial_runtime_state.genesis_dtype, initial_runtime_state.trajectory_fingerprint,
        )
        final.validate(config)
        return StochasticOUAdExTrace(torch.stack(voltages), torch.stack(spikes),
                                     torch.stack(adaptations), torch.stack(applied), final)
