"""Manufactured causal readout calibration under a shared ANN-conditioned drive."""
from dataclasses import dataclass, asdict
import hashlib
import math
import struct
import torch
from evaluation.thalamic_replay_shadow import (
    ReplaySnapshot, _observation, _bytes, _sha, _hash, _precision_binding,
    _record, _frozen_ann, _lineage,
)
from evaluation.thalamic_sealed_left_replay import (
    ReplayArms, compare_sealed_left_arms, _joint, _verified_bank,
)

from perception.spiking_thalamic_gate import FixedSpikingThalamicGate

READOUTS = ('fixed', 'zero', 'aligned_teacher', 'permuted_teacher')
ROTATE = (1, 2, 0)
Z = (0.0, 0.0, 0.0)
ETA = 0.125
BOUND = 2.0
MIN_EVAL = 4
MIN_COVERAGE = 0.75
MARGIN = 0.0001
SOURCE = '629e087d5ba6d87e6612771cf54e0084a2c80bda'
ALGORITHM = ('readout-transfer-v1', SOURCE, READOUTS, ROTATE, ETA, BOUND,
             MIN_EVAL, MIN_COVERAGE, MARGIN)


def _encode(value):
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('nonfinite checkpoint value')
        return ['ieee64le', struct.pack('<d', value).hex()]
    if type(value) in (tuple, list):
        return [_encode(v) for v in value]
    if type(value) is dict:
        return {k: _encode(v) for k, v in value.items()}
    if value is None or type(value) in (str, int, bool):
        return value
    raise ValueError('unrecognized checkpoint value')


def _digest(value):
    return _hash(_encode(value))


def _context(thalamus, spec, bank, expected_bank_sha256, shadow_session_id, contract_sha256):
    _verified_bank(bank, spec, expected_bank_sha256)
    if (type(shadow_session_id) is not str or not shadow_session_id.startswith('shadow:')
            or not 7 < len(shadow_session_id) <= 128):
        raise ValueError('invalid shadow session')
    precision = _precision_binding()
    _, _, _, param_sha = _frozen_ann(thalamus)
    gate = FixedSpikingThalamicGate(
        spec.configuration, synthetic_source_sha256=_sha(spec.synthetic_source_sha256),
        window_steps=spec.window_steps, current_offset_pA=spec.current_offset_pA,
        current_gain_pA=spec.current_gain_pA)
    fresh = gate.initial_state(shadow_session_id)
    manifest, _ = _record(gate, fresh)
    if manifest['purpose'] != 'manufactured_input_fixed_gate':
        raise ValueError('manufactured fixed gate required')
    core = [shadow_session_id, _sha(contract_sha256), param_sha, manifest,
            fresh.binding_fingerprint, precision]
    bindings = tuple(_hash(core + [['sealed-left-replay-v1', expected_bank_sha256, arm,
                                    ROTATE if arm == 'permuted' else (0,1,2)]])
                     for arm in ('fixed','zero','aligned','permuted'))
    return gate, bindings, precision


def _checked_native(native, gate, bindings, bank, expected_bank_sha256, shadow_session_id):
    if (type(native) is not ReplayArms or native.bank_sha256 != expected_bank_sha256
            or _joint(native.bank_sha256,native.history_sha256,native.records) != native.joint_sha256):
        raise ValueError('invalid native joint')
    clocks = native.states[0].native.logical_steps
    for s, expected in zip(native.states, bindings):
        if (s.session_id != shadow_session_id or s.native.session_id != shadow_session_id
                or s.binding_sha256 != expected or s.native.logical_steps != clocks
                or any(type(t) is not int or t < 0 or t > bank.shape[0] for t in clocks)):
            raise ValueError('native binding or clock mismatch')
        _, actual = _record(gate,s.native)
        if actual != s.native_sha256 or s.lineage_sha256 != _lineage(expected,s.latest,actual):
            raise ValueError('actual native payload changed')
    return clocks


def _transfer_binding(spec, bank_sha, schedule_sha, sid, bindings, precision):
    return _digest([ALGORITHM,bank_sha,schedule_sha,_sha(spec.synthetic_source_sha256),sid,
                    bindings,precision])


def snapshot_seal(snapshot):
    if (type(snapshot) is not ReplaySnapshot or type(snapshot.embeddings) is not tuple
            or type(snapshot.observations) is not tuple
            or len(snapshot.embeddings) != 3 or len(snapshot.observations) != 3):
        raise ValueError('invalid snapshot')
    rows = []
    for emb, obs in zip(snapshot.embeddings, snapshot.observations):
        if emb is None and obs is None:
            rows.append(None)
            continue
        if (type(emb) is not torch.Tensor or emb.device.type != 'cpu'
                or emb.dtype not in (torch.float32, torch.float64)
                or emb.layout != torch.strided or emb.requires_grad
                or emb.ndim != 2 or emb.shape[0] != 1 or not 1 <= emb.shape[1] <= 64
                or not bool(torch.isfinite(emb).all())):
            raise ValueError('invalid snapshot tensor')
        rows.append((_observation(obs), str(emb.dtype), tuple(emb.shape),
                     hashlib.sha256(_bytes(emb)).hexdigest()))
    return _digest([_sha(snapshot.contract_sha256), rows])


def schedule_seal(schedule):
    if type(schedule) is not tuple or not 2 <= len(schedule) <= 64:
        raise ValueError('invalid bounded schedule')
    phases = []
    for row in schedule:
        if type(row) is not tuple or len(row) != 2 or row[0] not in ('TRAIN', 'EVAL'):
            raise ValueError('invalid schedule row')
        _sha(row[1]); phases.append(row[0])
    if phases[0] != 'TRAIN' or phases[-1] != 'EVAL' or phases != sorted(phases, reverse=True):
        raise ValueError('expected TRAIN prefix then EVAL suffix')
    return _digest([ALGORITHM, schedule])


def _triple(v, predicate):
    if type(v) is not tuple or len(v) != 3 or any(type(x) is not float or not math.isfinite(x) or not predicate(x) for x in v):
        raise ValueError('invalid numeric triple')
    return v


def _gains(b):
    return _triple(b, lambda x: -BOUND <= x <= BOUND)


def _support(r, valid):
    _triple(r, lambda x: x >= 0.0)
    if type(valid) is not tuple or len(valid) != 3 or any(type(v) is not bool for v in valid):
        raise ValueError('invalid validity mask')
    if any(not v and x != 0.0 for v, x in zip(valid, r)):
        raise ValueError('absent rate nonzero')
    return tuple(i for i in range(3) if valid[i] and r[i] > 0.0)


def predict(r, valid, b):
    """Return mathematical FP64 p and log-p, None for zero-rate lanes."""
    support = _support(r, valid)
    _gains(b)
    if not support:
        return None, (None, None, None)
    logits = {i: math.log(r[i]) + b[i] for i in support}
    m = max(logits.values())
    lse = m + math.log(math.fsum(math.exp(x-m) for x in logits.values()))
    lp = tuple(logits[i]-lse if i in logits else None for i in range(3))
    p = tuple(math.exp(x) if x is not None else 0.0 for x in lp)
    if any(not math.isfinite(p[i]) or p[i] <= 0.0 for i in support):
        raise ArithmeticError('positive-rate probability underflow/nonfinite')
    return p, lp


def _teacher(q, valid):
    if q is None:
        return None
    _triple(q, lambda x: 0.0 <= x <= 1.0)
    if any(not v and x != 0.0 for v, x in zip(valid, q)):
        raise ValueError('absent teacher mass')
    total = math.fsum(q)
    if total <= 0.0:
        raise ValueError('invalid teacher mass')
    return tuple(x/total for x in q)


def score_teacher(q, valid, logp):
    """Metric only; undefined if any positive teacher mass has no rate support."""
    target = _teacher(q, valid)
    if target is None or any(x > 0.0 and lp is None for x, lp in zip(target, logp)):
        return None
    return -math.fsum(x*lp for x, lp in zip(target, logp) if x > 0.0)


def train_update(r, valid, b, q, *, control):
    """Isolated projected soft-target CE gradient; never called on EVAL."""
    p, _ = predict(r, valid, b)
    if control not in READOUTS:
        raise ValueError('unknown readout control')
    target = _teacher(q, valid)
    if not all(valid) or any(x <= 0.0 for x in r) or target is None:
        return b, False
    if control in ('fixed', 'zero'):
        return b, False
    if control == 'permuted_teacher':
        target = tuple(target[i] for i in ROTATE)
    return tuple(max(-BOUND, min(BOUND, x + ETA*(t-y)))
                 for x, t, y in zip(b, target, p)), True


@dataclass(frozen=True)
class WindowReceipt:
    index: int
    phase: str
    snapshot_sha256: str
    native_receipts_sha256: str
    native_joint_sha256: str
    valid: tuple
    rates: tuple
    weights: tuple
    mathematical_weights: tuple
    gains_before: tuple
    gains_after: tuple
    updates: tuple
    teacher_ce: tuple


@dataclass(frozen=True, eq=False)
class TransferState:
    binding_sha256: str
    index: int
    native: ReplayArms
    gains: tuple
    rows: tuple
    state_sha256: str


def _state_seal(binding, index, native, gains, rows):
    if (type(native) is not ReplayArms or type(rows) is not tuple or len(rows) != index
            or type(gains) is not tuple or len(gains) != 4
            or _joint(native.bank_sha256, native.history_sha256, native.records) != native.joint_sha256):
        raise ValueError('invalid transfer state structure')
    for b in gains:
        _gains(b)
    if _digest(gains[:2]) != _digest((Z, Z)):
        raise ValueError('control gain drift')
    before = (Z,)*4
    for j, row in enumerate(rows):
        if (type(row) is not WindowReceipt or row.index != j
                or _digest(row.gains_before) != _digest(before)
                or _digest(row.gains_after[:2]) != _digest((Z,Z))):
            raise ValueError('readout history discontinuity')
        for b in row.gains_after:
            _gains(b)
        if row.phase == 'EVAL' and (any(row.updates) or _digest(row.gains_before) != _digest(row.gains_after)):
            raise ValueError('EVAL mutated readout')
        before = row.gains_after
    if not rows or _digest(before) != _digest(gains) or rows[-1].native_joint_sha256 != native.joint_sha256:
        raise ValueError('readout terminal state disagreement')
    return _digest([binding, index, native.joint_sha256, gains, [asdict(row) for row in rows]])


@torch.no_grad()
def step(snapshot, thalamus, spec, bank, *, expected_bank_sha256, schedule,
         expected_schedule_sha256, shadow_session_id, prior=None):
    """One Phase1 four-arm call per window; all readouts share aligned rates."""
    if schedule_seal(schedule) != _sha(expected_schedule_sha256):
        raise ValueError('schedule seal mismatch')
    gate, native_bindings, precision = _context(thalamus,spec,bank,expected_bank_sha256,
                                                 shadow_session_id,snapshot.contract_sha256)
    binding = _transfer_binding(spec,expected_bank_sha256,expected_schedule_sha256,
                                shadow_session_id,native_bindings,precision)
    if prior is None:
        j, gains, rows, native = 0, (Z,)*4, (), None
    else:
        if (type(prior) is not TransferState or prior.binding_sha256 != binding
                or type(prior.index) is not int or not 1 <= prior.index < len(schedule)
                or _state_seal(binding, prior.index, prior.native, prior.gains, prior.rows) != prior.state_sha256
                or any((row.phase,row.snapshot_sha256) != schedule[i] for i,row in enumerate(prior.rows))):
            raise ValueError('prior transfer binding mismatch')
        j, gains, rows, native = prior.index, prior.gains, prior.rows, prior.native
        _checked_native(native,gate,native_bindings,bank,expected_bank_sha256,shadow_session_id)
    phase, expected_snapshot = schedule[j]
    if snapshot_seal(snapshot) != expected_snapshot:
        raise ValueError('snapshot seal mismatch')
    receipts, next_native = compare_sealed_left_arms(
        snapshot, thalamus, spec, bank, expected_bank_sha256=expected_bank_sha256,
        shadow_session_id=shadow_session_id, prior=native)
    _checked_native(next_native,gate,native_bindings,bank,expected_bank_sha256,shadow_session_id)
    if _precision_binding() != precision:
        raise ArithmeticError('step precision drift')
    if tuple(a.arm for a in receipts) != ('fixed','zero','aligned','permuted'):
        raise ArithmeticError('wrong native arm roster')
    shared = receipts[2].replay
    valid, rates, q = shared.valid, shared.rates_hz, shared.fixed_internal_ann_weights
    predicted = tuple(predict(rates, valid, b) for b in gains)
    mathematical = tuple(p for p, _ in predicted)
    # Preserve exact Phase1 baseline tuple at byte-identical zero gain.
    weights = tuple(shared.snn_weights if _digest(b) == _digest(Z) else p
                    for b, p in zip(gains, mathematical))
    if _digest(weights[0]) != _digest(weights[1]):
        raise ArithmeticError('fixed/zero control mismatch')
    # q enters only the separate metrics on EVAL, never a learner call.
    ce = tuple(score_teacher(q, valid, lp) for _, lp in predicted)
    if any(x is None for x in ce) and not all(x is None for x in ce):
        raise ArithmeticError('unequal score support')
    changes = (tuple(train_update(rates, valid, b, q, control=c)
                     for b,c in zip(gains, READOUTS)) if phase == 'TRAIN'
               else tuple((b,False) for b in gains))
    after, updates = tuple(x[0] for x in changes), tuple(x[1] for x in changes)
    row = WindowReceipt(j, phase, expected_snapshot, _digest([asdict(a) for a in receipts]),
                        next_native.joint_sha256, valid, rates, weights, mathematical,
                        gains, after, updates, ce)
    rows = rows + (row,)
    return row, TransferState(binding, j+1, next_native, after, rows,
                              _state_seal(binding,j+1,next_native,after,rows))


def _decision(eval_ce, updates, distinct):
    if (type(eval_ce) is not tuple or not eval_ce or type(updates) is not int
            or updates < 0 or type(distinct) is not bool):
        raise ValueError('invalid decision accounting')
    for row in eval_ce:
        if (type(row) is not tuple or len(row) != 4
                or (any(x is None for x in row) and not all(x is None for x in row))):
            raise ValueError('unequal score support')
        if row[0] is not None and (any(type(x) is not float or not math.isfinite(x) or x < 0.0 for x in row)
                                   or _digest(row[0]) != _digest(row[1])):
            raise ValueError('invalid score/control accounting')
    scored = [r for r in eval_ce if r[0] is not None]
    n = len(scored)
    means = tuple(math.fsum(r[i] for r in scored)/n for i in range(4)) if n else None
    coverage = n/len(eval_ce)
    informative = n >= MIN_EVAL and coverage >= MIN_COVERAGE and updates >= 2 and distinct
    improves = bool(informative and means[2] + MARGIN < min(means[0],means[3]))
    status = 'MANUFACTURED_READOUT_WITNESS' if improves else 'INCONCLUSIVE'
    return {'status':status,'eval_windows':len(eval_ce),'scored':n,'coverage':coverage,
            'mean_ce':means,'train_updates':updates}


@torch.no_grad()
def summarize(state, schedule, *, expected_schedule_sha256, thalamus, spec, bank,
              expected_bank_sha256, shadow_session_id, contract_sha256):
    if schedule_seal(schedule) != _sha(expected_schedule_sha256):
        raise ValueError('summary schedule mismatch')
    gate, bindings, precision = _context(thalamus,spec,bank,expected_bank_sha256,
                                          shadow_session_id,contract_sha256)
    binding = _transfer_binding(spec,expected_bank_sha256,expected_schedule_sha256,
                                shadow_session_id,bindings,precision)
    if (type(state) is not TransferState or state.binding_sha256 != binding
            or type(state.index) is not int or state.index != len(schedule)
            or _state_seal(binding,state.index,state.native,state.gains,state.rows) != state.state_sha256
            or any((r.phase,r.snapshot_sha256) != schedule[i] for i,r in enumerate(state.rows))):
        raise ValueError('incomplete or invalid transfer evaluation')
    _checked_native(state.native,gate,bindings,bank,expected_bank_sha256,shadow_session_id)
    if _precision_binding() != precision:
        raise ArithmeticError('summary precision drift')
    updates = sum(int(r.updates[2]) for r in state.rows)
    distinct = _digest(state.gains[2]) != _digest(state.gains[3])
    return _decision(tuple(r.teacher_ce for r in state.rows if r.phase == 'EVAL'),updates,distinct)


@torch.no_grad()
def temporal_suffix_witness(snapshot,thalamus,spec,bank,*,expected_bank_sha256,
                            shadow_session_id,left_before,right_before):
    """Trusted serial fixture-only wrapper; no detached receipt input.

    Both native histories use implicit zero gains and are verified before either
    common suffix simulation. Divergence concerns native rates/weights only.
    """
    original = snapshot_seal(snapshot)
    gate, bindings, precision = _context(thalamus,spec,bank,expected_bank_sha256,
                                          shadow_session_id,snapshot.contract_sha256)
    lc = _checked_native(left_before,gate,bindings,bank,expected_bank_sha256,shadow_session_id)
    rc = _checked_native(right_before,gate,bindings,bank,expected_bank_sha256,shadow_session_id)
    if lc != rc:
        raise ValueError('suffix clocks differ')
    # Validate freshness in both histories before any simulation.
    for history in (left_before,right_before):
        for native in history.states:
            for old,new in zip(native.latest,snapshot.observations):
                if old is None or new is None:
                    continue
                old, new = _observation(old), _observation(new)
                if (old[0],old[3],old[4]) != (new[0],new[3],new[4]) or new[1] <= old[1] or new[2] <= old[2]:
                    raise ValueError('stale or mismatched suffix observation')
    actual_before = tuple(_record(gate,h.states[2].native)[1] for h in (left_before,right_before))
    if actual_before[0] == actual_before[1]:
        return 'INCONCLUSIVE'  # no actual before-state difference, no replay needed
    def run(prior):
        receipts, after = compare_sealed_left_arms(snapshot,thalamus,spec,bank,
            expected_bank_sha256=expected_bank_sha256,shadow_session_id=shadow_session_id,prior=prior)
        _checked_native(after,gate,bindings,bank,expected_bank_sha256,shadow_session_id)
        if snapshot_seal(snapshot) != original or _precision_binding() != precision:
            raise ArithmeticError('suffix input or precision drift')
        if tuple(a.arm for a in receipts) != ('fixed','zero','aligned','permuted'):
            raise ArithmeticError('wrong suffix native arm roster')
        return receipts[2]
    a,b = run(left_before),run(right_before)
    x,y = a.replay,b.replay
    fields = ('session_id','binding_sha256','contract_sha256','observation_sha256','valid',
              'dt_ms','substeps','window_steps','start_steps','end_steps','fixed_internal_ann_weights')
    if (_digest(tuple(getattr(x,k) for k in fields)) != _digest(tuple(getattr(y,k) for k in fields))
            or a.applied_sha256 != b.applied_sha256 or a.tape_sha256 != b.tape_sha256
            or x.start_steps != lc or y.start_steps != rc):
        raise ArithmeticError('suffix drive or clock differs')
    diverges = _digest((x.rates_hz,x.snn_weights)) != _digest((y.rates_hz,y.snn_weights))
    return 'MANUFACTURED_TEMPORAL_WITNESS' if diverges else 'INCONCLUSIVE'
