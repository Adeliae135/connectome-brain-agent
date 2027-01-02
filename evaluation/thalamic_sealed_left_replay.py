"""Manufactured replay of sealed, supplied OU left-current tapes; no OU generation."""
from dataclasses import dataclass
import hashlib
import math
import struct
import sys

import torch

from perception.spiking_thalamic_gate import FixedSpikingThalamicGate, SpikingGateState
from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration

from evaluation.thalamic_replay_shadow import (
    FixedReplaySpec, ReplaySnapshot, ShadowContinuation, ShadowReceipt,
    _compare_thalamic_shadow, _hash, _sha, _observation, _lineage, _record,
)

LANES = ("screen", "camera", "audio")
ARMS = ("fixed", "zero", "aligned", "permuted")
PERMUTATION = (1, 2, 0)


@dataclass(frozen=True)
class LeftLane:
    source_lane: str
    seed: int
    producer_seal_sha256: str
    left_pA_le: bytes


@dataclass(frozen=True)
class LeftBank:
    fixture_source_sha256: str
    semantic: str
    unit: str
    dtype: str
    dt_ms: float
    first_tick: int
    shape: tuple[int, int, int]
    lanes: tuple[LeftLane, LeftLane, LeftLane]
    seal_sha256: str


@dataclass(frozen=True)
class ArmReceipt:
    arm: str
    source_lanes: tuple[str | None, ...]
    source_seeds: tuple[int | None, ...]
    tape_sha256: tuple[str | None, ...]
    applied_sha256: tuple[str | None, ...]
    replay: ShadowReceipt


@dataclass(frozen=True, eq=False)
class ArmLineage:
    arm: str
    history_sha256: str
    state: ShadowContinuation


@dataclass(frozen=True, eq=False)
class ReplayArms:
    bank_sha256: str
    history_sha256: str
    records: tuple[ArmLineage, ...]
    joint_sha256: str

    @property
    def states(self):
        return tuple(record.state for record in self.records)


def _joint(bank_sha, history, records):
    # A caller-owned integrity record, not cryptographic authentication.
    _sha(bank_sha)
    _sha(history)
    if type(records) is not tuple or len(records) != 4:
        raise ValueError("invalid joint arm roster")
    common = None
    ordered = []
    identities = set()
    for arm, record in zip(ARMS, records):
        if (type(record) is not ArmLineage or record.arm != arm
                or record.history_sha256 != history
                or type(record.state) is not ShadowContinuation
                or type(record.state.native) is not SpikingGateState
                or type(record.state.latest) is not tuple or len(record.state.latest) != 3):
            raise ValueError("joint arm history or roster mismatch")
        state = record.state
        latest = tuple(None if v is None else _observation(v) for v in state.latest)
        if common is None:
            common = latest
        elif latest != common:
            raise ValueError("joint latest observation mismatch")
        if state.lineage_sha256 != _lineage(state.binding_sha256, state.latest, state.native_sha256):
            raise ValueError("joint native lineage mismatch")
        identities.add(id(state.native))
        ordered.append((arm, record.history_sha256, _sha(state.binding_sha256),
                        _sha(state.native_sha256), _sha(state.lineage_sha256)))
    if len(identities) != 4:
        raise ValueError("joint native states must be independent")
    return _hash(["sealed-left-joint-v2", bank_sha, history, ordered, common])


def _ieee(values):
    if values is None:
        return None
    if type(values) is float:
        return struct.pack("<d", values).hex()
    if type(values) is not tuple or any(type(v) is not float for v in values):
        raise ValueError("invalid receipt aggregate")
    return b"".join(struct.pack("<d", v) for v in values).hex()


def _common_receipt(r):
    return (r.session_id, r.contract_sha256, r.observation_sha256, r.valid,
            _ieee(r.dt_ms), r.substeps, r.window_steps, r.start_steps, r.end_steps,
            _ieee(r.ann_weights), _ieee(r.fixed_internal_ann_weights))


def _fixed_zero_outputs(r):
    return (r.status, _common_receipt(r), _ieee(r.rates_hz),
            _ieee(r.snn_weights), _ieee(r.fused_l2))


def _bank_digest(bank):
    if (type(bank) is not LeftBank or type(bank.semantic) is not str or bank.semantic != "eta_left_pA"
            or type(bank.unit) is not str or bank.unit != "pA" or type(bank.dtype) is not str
            or bank.dtype not in ("torch.float32", "torch.float64")
            or type(bank.dt_ms) is not float or not math.isfinite(bank.dt_ms)
            or not 0.05 <= bank.dt_ms <= 1.0
            or type(bank.first_tick) is not int or bank.first_tick != 0
            or type(bank.shape) is not tuple or len(bank.shape) != 3
            or any(type(v) is not int for v in bank.shape)
            or not 1 <= bank.shape[0] <= 256 or bank.shape[1] != 1
            or not 1 <= bank.shape[2] <= 16
            or type(bank.lanes) is not tuple or len(bank.lanes) != 3):
        raise ValueError("invalid sealed fixture left-current identity")
    size = math.prod(bank.shape) * (4 if bank.dtype == "torch.float32" else 8)
    meta = []
    for label, lane in zip(LANES, bank.lanes):
        if (type(lane) is not LeftLane or type(lane.source_lane) is not str
                or lane.source_lane != label or type(lane.seed) is not int
                or not 0 <= lane.seed < 2**63 or type(lane.left_pA_le) is not bytes
                or len(lane.left_pA_le) != size):
            raise ValueError("invalid lane order/seed/left-current bytes")
        meta.append((label, lane.seed, _sha(lane.producer_seal_sha256),
                     hashlib.sha256(lane.left_pA_le).hexdigest()))
    if len({lane.seed for lane in bank.lanes}) != 3:
        raise ValueError("lane seeds must be distinct")
    return _hash(["manufactured-sealed-left-bank-v1", _sha(bank.fixture_source_sha256),
                  bank.semantic, bank.unit, bank.dtype, bank.dt_ms, bank.first_tick,
                  bank.shape, meta, PERMUTATION])


def seal_fixture_bank(bank):
    """Integrity seal for an already supplied fixture; not producer authentication."""
    return _bank_digest(bank)


def _verified_bank(bank, spec, expected_sha256):
    if (type(spec) is not FixedReplaySpec or type(spec.configuration) is not HeterogeneousCircuitConfiguration
            or type(bank) is not LeftBank
            or _bank_digest(bank) != _sha(expected_sha256)
            or _sha(bank.seal_sha256) != expected_sha256
            or bank.fixture_source_sha256 != spec.synthetic_source_sha256
            or bank.dt_ms != float(spec.configuration.dt_ms)
            or bank.dtype != str(spec.configuration.connectivity.dtype)
            or bank.shape[2] != spec.configuration.connectivity.n_pre
            or type(spec.window_steps) is not int or spec.window_steps < 1
            or bank.shape[0] % spec.window_steps or sys.byteorder != "little"):
        raise ValueError("sealed bank binding/dtype/clock mismatch")
    dtype = spec.configuration.connectivity.dtype
    result = tuple(torch.frombuffer(bytearray(lane.left_pA_le), dtype=dtype)
                   .reshape(bank.shape).clone() for lane in bank.lanes)
    if any(not bool(torch.isfinite(t).all()) for t in result):
        raise ValueError("nonfinite sealed left pA bank")
    return result


@torch.no_grad()
def compare_sealed_left_arms(snapshot, thalamus, spec, bank, *, expected_bank_sha256,
                             shadow_session_id, prior=None):
    """Compare fixed/zero/aligned/whole-lane permuted supplied-current arms.

    Cursor = destination lane logical tick; absence pauses it. The whole
    source lane mapping, not individual ticks or neurons, is permuted.
    No epsilon, summed drive, callbacks, RNG, live routing or promotion.
    """
    if (type(shadow_session_id) is not str or not shadow_session_id.startswith("shadow:")
            or not 7 < len(shadow_session_id) <= 128):
        raise ValueError("explicit shadow session required")
    tapes = _verified_bank(bank, spec, expected_bank_sha256)
    if (type(snapshot) is not ReplaySnapshot or type(snapshot.embeddings) is not tuple
            or type(snapshot.observations) is not tuple
            or len(snapshot.embeddings) != 3 or len(snapshot.observations) != 3):
        raise ValueError("explicit three-lane replay snapshot required")
    valid = tuple(x is not None or y is not None
                  for x, y in zip(snapshot.embeddings, snapshot.observations))
    if prior is None:
        states = (None,) * 4
        starts = (0, 0, 0)
        history = _hash(["sealed-left-history-v2", expected_bank_sha256, shadow_session_id])
    else:
        if (type(prior) is not ReplayArms or prior.bank_sha256 != expected_bank_sha256
                or _joint(prior.bank_sha256, prior.history_sha256, prior.records) != prior.joint_sha256):
            raise ValueError("joint arm continuation integrity mismatch")
        states = prior.states
        if any(s.session_id != shadow_session_id or s.native.session_id != shadow_session_id for s in states):
            raise ValueError("joint shadow session mismatch")
        # Verify actual prior native payloads before any arm executes.
        verifier = FixedSpikingThalamicGate(
            spec.configuration, synthetic_source_sha256=_sha(spec.synthetic_source_sha256),
            window_steps=spec.window_steps, current_offset_pA=spec.current_offset_pA,
            current_gain_pA=spec.current_gain_pA)
        if any(_record(verifier, s.native)[1] != s.native_sha256 for s in states):
            raise ValueError("joint native payload changed")
        history = prior.history_sha256
        starts = states[0].native.logical_steps
        if any(s.native.logical_steps != starts for s in states):
            raise ValueError("arm clocks disagree")
    for tick, observed in zip(starts, valid):
        if (type(tick) is not int or tick < 0 or tick % spec.window_steps
                or tick > bank.shape[0] or (observed and tick + spec.window_steps > bank.shape[0])):
            raise ValueError("sealed bank cursor outside horizon")
    receipts, continuations = [], []
    for arm, previous in zip(ARMS, states):
        mapping = PERMUTATION if arm == "permuted" else (0, 1, 2)
        left, labels, seeds, hashes = [], [], [], []
        for i, (tick, observed) in enumerate(zip(starts, valid)):
            source = mapping[i]
            if not observed or arm == "fixed":
                left.append(None); labels.append(None); seeds.append(None); hashes.append(None)
                continue
            tile = tapes[source][tick:tick + spec.window_steps].clone()
            if arm == "zero":
                tile = torch.copysign(torch.zeros_like(tile), tile)
                labels.append(None); seeds.append(None)
            else:
                labels.append(LANES[source]); seeds.append(bank.lanes[source].seed)
            left.append(tile)
            hashes.append(hashlib.sha256(bytes(tile.contiguous().reshape(-1).view(torch.uint8).tolist())).hexdigest())
        arm_binding = ["sealed-left-replay-v1", expected_bank_sha256, arm, mapping]
        r, c, applied = _compare_thalamic_shadow(
            snapshot, thalamus, spec, shadow_session_id=shadow_session_id,
            prior_shadow=previous,
            fixture=(arm_binding, None if arm == "fixed" else tuple(left)))
        receipts.append(ArmReceipt(arm, tuple(labels), tuple(seeds), tuple(hashes), applied, r))
        continuations.append(c)
    # Nothing published until all four arms pass.
    common = _common_receipt(receipts[0].replay)
    if any(_common_receipt(a.replay) != common for a in receipts[1:]):
        raise ArithmeticError("common ANN/observation/clock disagreement")
    if (receipts[0].applied_sha256 != receipts[1].applied_sha256
            or continuations[0].native_sha256 != continuations[1].native_sha256
            or _fixed_zero_outputs(receipts[0].replay) != _fixed_zero_outputs(receipts[1].replay)):
        raise ArithmeticError("zero-current control differs from fixed")
    history = _hash(["sealed-left-history-v2", history, common])
    records = tuple(ArmLineage(arm, history, c) for arm, c in zip(ARMS, continuations))
    joint = _joint(expected_bank_sha256, history, records)
    return tuple(receipts), ReplayArms(expected_bank_sha256, history, records, joint)
