"""Opt-in, fabricated neuromodulator concentration-field research scaffold.

No default agent, synaptic receptor, task, reward or learning integration.
All parameters are explicit caller claims, not measured biological values.
The CPU FP64 state and proposal are caller-owned. No gradient or hidden state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import re

import torch


BASE_CHANNELS = ("dopamine", "acetylcholine", "noradrenaline", "serotonin")
NO_CHANNEL = "nitric_oxide"
ALL_CHANNELS = BASE_CHANNELS + (NO_CHANNEL,)
SOURCE_KIND = "FABRICATED_ENGINEERING"
MAX_SITES = 256
MAX_EDGES = 4096
MAX_BATCH = 64
MAX_STEP = (1 << 63) - 1
MAX_CONCENTRATION_NM = 1e9
MAX_DT_MS = 1000.0
MAX_RATE_PER_MS = 1000.0
MIN_POLICY_SCALE_NM = 1e-12  # numerical bound, not a measured sensitivity
STATE_SCHEMA = "fabricated-neuromodulator-field-state-v1"


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _int(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _number(value, lo, hi):
    # Reject bool and arbitrary numeric proxy objects before conversion.
    # Range first also rejects adversarial oversized Python integers.
    return type(value) in (int, float) and lo <= value <= hi and math.isfinite(value)


def _id(value):
    return (type(value) is str and len(value) <= 128
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", value) is not None)


def _digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _fingerprint(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True, allow_nan=False).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ParameterSource:
    """Caller-declared fabricated provenance, not authentication or approval."""
    kind: str
    source_id: str
    source_sha256: str

    def validate(self):
        _need(type(self) is ParameterSource and type(self.kind) is str and self.kind == SOURCE_KIND
              and _id(self.source_id) and _digest(self.source_sha256),
              "explicit fabricated parameter or input source")


@dataclass(frozen=True)
class ChannelParameters:
    name: str
    input_kind: str
    clearance_per_ms: float  # first-order effective loss
    spread_per_ms: float  # graph exchange rate before edge scale
    max_input_nM: float  # concentration increment per site per full step
    max_concentration_nM: float
    source: ParameterSource

    def validate(self, expected_name):
        _need(type(self) is ChannelParameters and type(self.name) is str and self.name == expected_name
              and type(self.input_kind) is str and self.input_kind == ("production" if self.name == NO_CHANNEL else "release"),
              "ordered channel identity and explicit input semantics")
        _need(_number(self.clearance_per_ms, 0., MAX_RATE_PER_MS)
              and _number(self.spread_per_ms, 0., MAX_RATE_PER_MS)
              and _number(self.max_concentration_nM, 0., MAX_CONCENTRATION_NM)
              and self.max_concentration_nM > 0.
              and _number(self.max_input_nM, 0., self.max_concentration_nM),
              "finite channel rate or declared concentration cap")
        _need(type(self.source) is ParameterSource, "channel provenance type")
        self.source.validate()


@dataclass(frozen=True)
class FieldEdge:
    """One undirected exchange link between equal-effective-volume sites."""
    site_a: int
    site_b: int
    scale: float


@dataclass(frozen=True)
class FieldConfig:
    site_ids: tuple[str, ...]
    dt_ms: float
    channels: tuple[ChannelParameters, ...]
    edges: tuple[FieldEdge, ...]
    source: ParameterSource  # geometry and integration choice, not atlas mapping

    def _transport(self):
        """Return channel-specific edge fractions and site retention.

        Called only after type/geometry/rate checks. The sum of symmetric
        fractions leaving each site cannot exceed one; no negative Euler term.
        Use fsum for order-independent validation of the representable sum,
        then one exact defined execution order for the exchange calculation.
        """
        n = len(self.site_ids)
        fractions = tuple(tuple(float(self.dt_ms) * float(p.spread_per_ms) *
                                float(e.scale) for p in self.channels)
                          for e in self.edges)
        outgoing = [[[] for _ in range(n)] for _ in self.channels]
        for edge, row in zip(self.edges, fractions):
            for k, f in enumerate(row):
                _need(math.isfinite(f) and 0. <= f <= 1., "unstable exchange fraction")
                outgoing[k][edge.site_a].append(f)
                outgoing[k][edge.site_b].append(f)
        total = tuple(tuple(math.fsum(v) for v in row) for row in outgoing)
        _need(all(0. <= v <= 1. for row in total for v in row),
              "unstable total exchange; use a smaller explicit dt")
        retain = tuple(tuple(1. - v for v in row) for row in total)
        return fractions, retain

    def validate(self):
        _need(type(self) is FieldConfig and type(self.site_ids) is tuple
              and 1 <= len(self.site_ids) <= MAX_SITES
              and all(_id(x) for x in self.site_ids)
              and len(set(self.site_ids)) == len(self.site_ids),
              "unique ordered explicit site IDs")
        _need(_number(self.dt_ms, 0., MAX_DT_MS) and self.dt_ms > 0.,
              "finite positive native field dt_ms")
        _need(type(self.channels) is tuple and len(self.channels) in (4, 5),
              "four required channels and optional NO")
        for p, name in zip(self.channels, ALL_CHANNELS[:len(self.channels)]):
            _need(type(p) is ChannelParameters, "channel configuration type")
            p.validate(name)
        _need(type(self.edges) is tuple and len(self.edges) <= MAX_EDGES,
              "bounded immutable edge geometry")
        last = (-1, -1)
        for e in self.edges:
            _need(type(e) is FieldEdge and _int(e.site_a, 0, len(self.site_ids)-1)
                  and _int(e.site_b, 0, len(self.site_ids)-1)
                  and e.site_a < e.site_b and (e.site_a, e.site_b) > last
                  and _number(e.scale, 0., 1.) and e.scale > 0.,
                  "strict ordered unique undirected positive exchange edges")
            last = (e.site_a, e.site_b)
        _need(type(self.source) is ParameterSource, "field provenance type")
        self.source.validate()
        self._transport()

    def fingerprint(self):
        self.validate()
        return _fingerprint({"schema": "fabricated-neuromodulator-field-config-v1",
                             **asdict(self)})


@dataclass(frozen=True)
class FieldState:
    config_sha256: str
    step: int
    concentration_nM: torch.Tensor  # [batch, channel, site], CPU FP64


@dataclass(frozen=True)
class FieldDrive:
    config_sha256: str
    step: int  # exactly matches the pre-step FieldState
    release_nM: torch.Tensor  # [batch,4,site], caller-declared release-equivalent increment
    no_production_nM: torch.Tensor | None  # [batch,site] if NO configured
    source: ParameterSource
    drive_id: str


@dataclass(frozen=True)
class FieldStepReport:
    """Site concentration sums, proportional to amount for equal site volume.

    Each tensor is [batch, channel], independently owned, CPU FP64.
    No absolute molecule count or quantified biological diffusion is inferred.
    """
    config_sha256: str
    step_before: int
    step_after: int
    drive_id: str
    drive_source: ParameterSource
    before_sum_nM: torch.Tensor
    input_sum_nM: torch.Tensor
    clearance_loss_sum_nM: torch.Tensor
    after_clearance_sum_nM: torch.Tensor
    after_spread_sum_nM: torch.Tensor
    spread_residual_sum_nM: torch.Tensor


@dataclass(frozen=True)
class FieldStepResult:
    state: FieldState
    report: FieldStepReport


def _owned_tensor(value, shape, name):
    _need(type(value) is torch.Tensor and value.layout == torch.strided
          and value.device.type == "cpu" and value.dtype == torch.float64
          and tuple(value.shape) == shape and value.is_contiguous()
          and not value.requires_grad, "exact CPU FP64 contiguous " + name)
    # Caller must serialize concurrent mutation. No live/tamper-hard guarantee.
    own = value.detach().clone(memory_format=torch.contiguous_format)
    _need(bool(torch.isfinite(own).all()) and bool((own >= 0.).all()),
          "finite nonnegative " + name)
    return own


def _channel_vector(values):
    return torch.tensor(tuple(values), dtype=torch.float64, device="cpu").view(1, -1, 1)


def _state_copy(config, state):
    h = config.fingerprint()
    _need(type(state) is FieldState and _digest(state.config_sha256)
          and state.config_sha256 == h and _int(state.step, 0, MAX_STEP), "field state configuration/clock")
    value = state.concentration_nM
    _need(type(value) is torch.Tensor and value.ndim == 3
          and _int(value.shape[0], 1, MAX_BATCH), "bounded field state batch")
    own = _owned_tensor(value, (value.shape[0], len(config.channels), len(config.site_ids)),
                        "concentration_nM")
    caps = _channel_vector(p.max_concentration_nM for p in config.channels)
    _need(bool((own <= caps).all()), "state concentration cap")
    return own


@torch.no_grad()
def initial_field(config: FieldConfig, batch_size: int) -> FieldState:
    """Genuine zero field genesis. No endogenous release inferred."""
    _need(type(config) is FieldConfig and _int(batch_size, 1, MAX_BATCH),
          "explicit bounded field genesis")
    h = config.fingerprint()
    z = torch.zeros((batch_size, len(config.channels), len(config.site_ids)),
                    dtype=torch.float64, device="cpu")
    return FieldState(h, 0, z)


@torch.no_grad()
def snapshot_field(config: FieldConfig, state: FieldState) -> dict:
    """Detached in-memory section; a caller record, not an authority receipt."""
    _need(type(config) is FieldConfig, "exact field configuration")
    own = _state_copy(config, state)
    return {"schema": STATE_SCHEMA, "config_sha256": state.config_sha256,
            "step": state.step, "concentration_nM": own}


@torch.no_grad()
def restore_field(config: FieldConfig, sections: dict) -> FieldState:
    """Exact schema and config-bound validated copy, no hidden mutation."""
    _need(type(config) is FieldConfig and type(sections) is dict
          and all(type(key) is str for key in sections)
          and set(sections) == {"schema", "config_sha256", "step", "concentration_nM"}
          and type(sections["schema"]) is str and sections["schema"] == STATE_SCHEMA, "exact field checkpoint section")
    candidate = FieldState(sections["config_sha256"], sections["step"],
                           sections["concentration_nM"])
    own = _state_copy(config, candidate)
    return FieldState(candidate.config_sha256, candidate.step, own)


def _drive_copy(config, state, batch, drive):
    _need(type(drive) is FieldDrive and _digest(drive.config_sha256)
          and drive.config_sha256 == state.config_sha256 and type(drive.step) is int and drive.step == state.step
          and _id(drive.drive_id) and type(drive.source) is ParameterSource,
          "field drive binding and clock")
    drive.source.validate()
    n = len(config.site_ids)
    release = _owned_tensor(drive.release_nM, (batch, 4, n), "release_nM")
    if len(config.channels) == 5:
        production = _owned_tensor(drive.no_production_nM, (batch, n), "no_production_nM")
        own = torch.cat((release, production.unsqueeze(1)), dim=1)
    else:
        _need(drive.no_production_nM is None, "NO production requires configured NO channel")
        own = release
    caps = _channel_vector(p.max_input_nM for p in config.channels)
    _need(bool((own <= caps).all()), "drive increment cap")
    return own


@torch.no_grad()
def advance_field(config: FieldConfig, state: FieldState, drive: FieldDrive) -> FieldStepResult:
    """Release/production impulse, exact clearance, one synchronous spread.

    Inputs and outputs are separately owned. Concentration caps are checked,
    never concentration-clamped. No calls to a neuron, synapse, actor or learner.
    """
    _need(type(config) is FieldConfig, "exact field configuration")
    before = _state_copy(config, state)
    _need(state.step < MAX_STEP, "field clock overflow")
    increment = _drive_copy(config, state, before.shape[0], drive)
    caps = _channel_vector(p.max_concentration_nM for p in config.channels)
    injected = before + increment
    _need(bool(torch.isfinite(injected).all()) and bool((injected <= caps).all()),
          "post-input concentration cap")
    decay = _channel_vector(math.exp(-float(config.dt_ms) * float(p.clearance_per_ms))
                            for p in config.channels)
    cleared = injected * decay
    fractions, retain = config._transport()
    retention = torch.tensor(retain, dtype=torch.float64, device="cpu").unsqueeze(0)
    # Convex positive synchronous update: only read the same cleared snapshot.
    after = cleared * retention
    for edge, row in zip(config.edges, fractions):
        f = torch.tensor(row, dtype=torch.float64, device="cpu").unsqueeze(0)
        a, b = edge.site_a, edge.site_b
        after[:, :, a] += cleared[:, :, b] * f
        after[:, :, b] += cleared[:, :, a] * f
    _need(bool(torch.isfinite(after).all()) and bool((after >= 0.).all())
          and bool((after <= caps).all()), "post-spread concentration cap")
    bsum = before.sum(dim=2)
    isum = increment.sum(dim=2)
    loss = (injected - cleared).sum(dim=2)
    csum = cleared.sum(dim=2)
    asum = after.sum(dim=2)
    residual = asum - csum
    # A roundoff guard, not an empirical tolerance or fitted biological gate.
    # FP64 nonnegative sums over bounded sites/edges; conservative linear
    # accumulation envelope. Reject any unexplained mass balance discrepancy.
    eps = torch.finfo(torch.float64).eps
    factor = 16. * eps * (len(config.site_ids) + len(config.edges) + 4.)
    transport_limit = factor * csum
    clearance_limit = factor * (bsum + isum)
    _need(bool((residual.abs() <= transport_limit).all())
          and bool(((bsum + isum - loss - csum).abs() <= clearance_limit).all()),
          "numerical concentration-sum balance")
    h, step = state.config_sha256, state.step
    report = FieldStepReport(h, step, step+1, drive.drive_id, drive.source,
                             bsum, isum, loss, csum, asum, residual)
    return FieldStepResult(FieldState(h, step+1, after.contiguous()), report)


@dataclass(frozen=True)
class ChannelProjection:
    """Explicit engineering signed projection, not receptor action."""
    channel: str
    reference_nM: float
    scale_nM: float
    coefficient: float  # any caller-declared sign; zero means ignored


@dataclass(frozen=True)
class LearningSignalPolicy:
    """Opt-in, fabricated policy over one explicitly named local field site."""
    config_sha256: str
    site_id: str
    projections: tuple[ChannelProjection, ...]  # all configured channels in exact order
    source: ParameterSource

    def validate(self, config):
        _need(type(self) is LearningSignalPolicy and type(config) is FieldConfig
              and _digest(self.config_sha256) and self.config_sha256 == config.fingerprint()
              and _id(self.site_id) and self.site_id in config.site_ids
              and type(self.projections) is tuple
              and len(self.projections) == len(config.channels)
              and type(self.source) is ParameterSource,
              "explicit local fabricated projection policy")
        self.source.validate()
        for item, p in zip(self.projections, config.channels):
            _need(type(item) is ChannelProjection and type(item.channel) is str
                  and item.channel == p.name and _number(item.reference_nM, 0., p.max_concentration_nM)
                  and _number(item.scale_nM, MIN_POLICY_SCALE_NM, MAX_CONCENTRATION_NM)
                  and _number(item.coefficient, -1., 1.),
                  "explicit per-channel projection sign, reference and scale")
        _need(math.fsum(abs(float(x.coefficient)) for x in self.projections) <= 1.,
              "sum absolute projection coefficients exceeds one")

    def fingerprint(self, config):
        self.validate(config)
        return _fingerprint({"schema": "fabricated-neuromodulator-projection-policy-v1",
                             **asdict(self)})


@dataclass(frozen=True)
class LearningSignalProposal:
    """Candidate numeric row only. No authority, reward claim or application."""
    config_sha256: str
    policy_sha256: str
    state_step: int
    site_id: str
    proposed_modulator: torch.Tensor  # [batch], independent CPU FP32 in [-1,1]


@torch.no_grad()
def propose_learning_signal(config: FieldConfig, state: FieldState,
                            policy: LearningSignalPolicy) -> LearningSignalProposal:
    """Return one bounded row for an explicit caller, not an endogenous reward.

    No default signs, learner invocation, authority/grant or receipt creation.
    This row is NOT an authenticated outcome under the receipt-bound learner.
    """
    _need(type(config) is FieldConfig and type(policy) is LearningSignalPolicy,
          "explicit field and caller projection policy")
    h = policy.fingerprint(config)
    field = _state_copy(config, state)
    site = config.site_ids.index(policy.site_id)
    signal = torch.zeros(field.shape[0], dtype=torch.float64, device="cpu")
    for i, p in enumerate(policy.projections):
        # Clamp the numerator BEFORE division at the declared numerical scale bound:
        # normalized component is provably finite and bounded.
        scale = float(p.scale_nM)
        centered = field[:, i, site] - float(p.reference_nM)
        normalized = centered.clamp(-scale, scale) / scale
        signal = signal + float(p.coefficient) * normalized
    _need(bool(torch.isfinite(signal).all()), "finite projected signal")
    # Explicit output saturation for a numerical proposal, never alter field state.
    # The absolute coefficient budget already bounds the exact real-valued sum.
    row = signal.clamp(-1., 1.).to(dtype=torch.float32).contiguous()
    return LearningSignalProposal(state.config_sha256, h, state.step, policy.site_id, row)
