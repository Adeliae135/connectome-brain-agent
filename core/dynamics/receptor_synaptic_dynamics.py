"""Opt-in scalar synthetic receptor-response reference; no runtime integration.

Explicit analytical ligand-drive/response proxies, not empirical receptor
calibration or molecular occupancy. GABA-B is a separate metabotropic
signal-to-effector proxy; no presynaptic release modulation here.
No I/O, tensor/backend choice, default parameters, plasticity or model
mutation. Only explicitly authored synthetic parameter records accepted.
Units: ms, mV, nS, pA; positive current is inward/depolarizing.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import math


class Receptor(Enum):
    AMPA = 'AMPA'
    NMDA = 'NMDA'
    KAINATE = 'kainate'
    GABA_A = 'GABA-A'
    GABA_B = 'GABA-B'


_ORDER = tuple(Receptor)
_IONOTROPIC = _ORDER[:-1]


class EvidenceOrigin(Enum):
    SYNTHETIC_ENGINEERING = 'synthetic-engineering'
    # Explicitly ineligible for this reference (not alternative adapters).
    RECEPTOR_BINDING_DENSITY = 'receptor-binding-density'
    EMPIRICAL_PARAMETER_RECORD = 'empirical-parameter-record'


class ParameterGroup(Enum):
    IONOTROPIC_KINETICS = 'ionotropic-kinetics'
    METABOTROPIC_EFFECTOR_KINETICS = 'metabotropic-effector-kinetics'
    SYNAPTIC_COUPLING = 'synaptic-coupling'
    NMDA_VOLTAGE_BLOCK = 'nmda-voltage-block'


class NMDACoagonistAssumption(Enum):
    # Explicit synthetic conditional-ligand assumption, not a measurement.
    AVAILABLE_FOR_PROXY = 'coagonist-assumed-available-for-proxy'


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(value, label, *, positive=False, nonnegative=False):
    # Deliberate exact builtin finite floating-point contract. No bool,
    # implicit conversion, tensor, numpy object or silent precision coercion.
    _require(type(value) is float and math.isfinite(value), label)
    if positive:
        _require(value > 0.0, label)
    if nonnegative:
        _require(value >= 0.0, label)
    return value


def _identity(value):
    return (type(value) is str and 0 < len(value) <= 128 and value.isascii()
            and all(ch.isalnum() or ch in '-_.:/+' for ch in value))


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def _record_payload(record_id, receptor, group, fields):
    _require(_identity(record_id) and type(receptor) is Receptor
             and type(group) is ParameterGroup and type(fields) is dict,
             'exact synthetic parameter record identity')
    normalized = {}
    for key, value in fields.items():
        _require(_identity(key), 'exact synthetic parameter field identity')
        if type(value) is float:
            normalized[key] = {'float_hex': _number(value, key).hex()}
        else:
            _require(type(value) is str and _identity(value),
                     'exact synthetic parameter field value')
            normalized[key] = {'enum': value}
    return _json_bytes({'schema': 'synthetic-receptor-parameter-record-v1',
                        'origin': EvidenceOrigin.SYNTHETIC_ENGINEERING.value,
                        'record_id': record_id, 'receptor': receptor.value,
                        'group': group.value, 'fields': normalized})


@dataclass(frozen=True)
class ParameterRecord:
    """Exact caller-owned synthetic parameter record, NOT external authority.

    Record bytes must be the canonical synthetic parameter record for the
    actual fields. Hashing binds identity/values, but never establishes
    biological provenance, measurement, calibration or permission.
    """
    origin: EvidenceOrigin
    record_id: str
    payload: bytes
    sha256_hex: str

    def verify(self, receptor, group, fields):
        _require(type(self.origin) is EvidenceOrigin
                 and self.origin is EvidenceOrigin.SYNTHETIC_ENGINEERING,
                 'synthetic engineering parameter record required; no density or empirical admission')
        expected = _record_payload(self.record_id, receptor, group, fields)
        _require(type(self.payload) is bytes and self.payload == expected
                 and type(self.sha256_hex) is str
                 and self.sha256_hex == sha256(expected).hexdigest(),
                 'exact synthetic parameter record bytes/digest mismatch')


def build_synthetic_parameter_record(record_id, receptor, group, fields):
    """Explicitly author a synthetic engineering record, not source intake.

    Caller chooses every number and declares its artificial identity.
    Cannot authenticate any external record or turn empirical density into
    a physical parameter. This is the only supported origin in this module.
    """
    payload = _record_payload(record_id, receptor, group, fields)
    return ParameterRecord(EvidenceOrigin.SYNTHETIC_ENGINEERING, record_id,
                           payload, sha256(payload).hexdigest())


@dataclass(frozen=True)
class IonotropicKinetics:
    receptor: Receptor
    drive_decay_ms: float
    response_decay_ms: float
    record: ParameterRecord

    def verify(self):
        _require(type(self.receptor) is Receptor and self.receptor in _IONOTROPIC,
                 'ionotropic receptor kinetics required')
        _number(self.drive_decay_ms, 'finite positive drive decay ms', positive=True)
        _number(self.response_decay_ms, 'finite positive response decay ms', positive=True)
        _require(type(self.record) is ParameterRecord, 'kinetic parameter provenance required')
        self.record.verify(self.receptor, ParameterGroup.IONOTROPIC_KINETICS,
                           {'drive_decay_ms': self.drive_decay_ms,
                            'response_decay_ms': self.response_decay_ms})


@dataclass(frozen=True)
class GabaBEffectorKinetics:
    """Synthetic distinct metabotropic drive-to-effector proxy, not a pore."""
    signal_decay_ms: float
    effector_decay_ms: float
    record: ParameterRecord

    def verify(self):
        _number(self.signal_decay_ms, 'finite positive GABA-B signal decay ms', positive=True)
        _number(self.effector_decay_ms, 'finite positive GABA-B effector decay ms', positive=True)
        _require(type(self.record) is ParameterRecord, 'kinetic parameter provenance required')
        self.record.verify(Receptor.GABA_B, ParameterGroup.METABOTROPIC_EFFECTOR_KINETICS,
                           {'signal_decay_ms': self.signal_decay_ms,
                            'effector_decay_ms': self.effector_decay_ms})


@dataclass(frozen=True)
class SynapticCoupling:
    receptor: Receptor
    conductance_ns_per_release_unit: float
    reversal_mv: float
    record: ParameterRecord

    def verify(self):
        _require(type(self.receptor) is Receptor, 'exact coupling receptor')
        _number(self.conductance_ns_per_release_unit,
                'finite nonnegative conductance nS per release unit', nonnegative=True)
        _number(self.reversal_mv, 'finite explicit reversal mV')
        _require(type(self.record) is ParameterRecord, 'coupling parameter provenance required')
        self.record.verify(self.receptor, ParameterGroup.SYNAPTIC_COUPLING,
                           {'conductance_ns_per_release_unit': self.conductance_ns_per_release_unit,
                            'reversal_mv': self.reversal_mv})


@dataclass(frozen=True)
class NMDAVoltageBlock:
    """Explicit synthetic Mg-dependent block relation; no fitted constants.

    Block multiplier = 1/(1 + Mg_mM * scale_per_mM *
                                  exp(-slope_per_mV * (V_mV-reference_mV))).
    This is a chosen engineering form, not universal physiology.
    """
    magnesium_mm: float
    scale_per_mm: float
    slope_per_mv: float
    reference_mv: float
    coagonist_assumption: NMDACoagonistAssumption
    record: ParameterRecord

    def verify(self):
        _number(self.magnesium_mm, 'finite nonnegative Mg mM', nonnegative=True)
        _number(self.scale_per_mm, 'finite positive Mg block scale per mM', positive=True)
        _number(self.slope_per_mv, 'finite positive voltage slope per mV', positive=True)
        _number(self.reference_mv, 'finite explicit block reference mV')
        _require(self.coagonist_assumption is NMDACoagonistAssumption.AVAILABLE_FOR_PROXY,
                 'explicit NMDA coagonist availability assumption required')
        _require(type(self.record) is ParameterRecord, 'NMDA block parameter provenance required')
        self.record.verify(Receptor.NMDA, ParameterGroup.NMDA_VOLTAGE_BLOCK,
                           {'magnesium_mm': self.magnesium_mm, 'scale_per_mm': self.scale_per_mm,
                            'slope_per_mv': self.slope_per_mv, 'reference_mv': self.reference_mv,
                            'coagonist_assumption': self.coagonist_assumption.value})

    def multiplier(self, voltage_mv):
        self.verify()
        _number(voltage_mv, 'finite postsynaptic sample mV')
        if self.magnesium_mm == 0.0:
            return 1.0
        # Stable logistic evaluation; reject overflowed intermediate inputs
        # instead of silently choosing an extreme extrapolation.
        delta = _number(voltage_mv - self.reference_mv, 'finite NMDA voltage difference')
        exponent = _number(self.slope_per_mv * delta, 'finite NMDA exponent')
        log_odds = _number(math.log(self.magnesium_mm) + math.log(self.scale_per_mm) - exponent,
                           'finite NMDA log odds')
        if log_odds >= 0.0:
            small = math.exp(-log_odds)
            return small / (1.0 + small)
        return 1.0 / (1.0 + math.exp(log_odds))


@dataclass(frozen=True)
class ReceptorChannel:
    receptor: Receptor
    kinetics: IonotropicKinetics | GabaBEffectorKinetics
    coupling: SynapticCoupling
    voltage_block: NMDAVoltageBlock | None

    def verify(self):
        _require(type(self.receptor) is Receptor and type(self.coupling) is SynapticCoupling
                 and self.coupling.receptor is self.receptor,
                 'exact matched receptor coupling')
        if self.receptor is Receptor.GABA_B:
            _require(type(self.kinetics) is GabaBEffectorKinetics,
                     'GABA-B requires metabotropic effector kinetics')
        else:
            _require(type(self.kinetics) is IonotropicKinetics
                     and self.kinetics.receptor is self.receptor,
                     'exact matched ionotropic kinetics')
        self.kinetics.verify()
        self.coupling.verify()
        if self.receptor is Receptor.NMDA:
            _require(type(self.voltage_block) is NMDAVoltageBlock,
                     'explicit NMDA voltage block parameters required')
            self.voltage_block.verify()
        else:
            _require(self.voltage_block is None,
                     'no implicit or unsupported receptor voltage block')


@dataclass(frozen=True)
class ReceptorConfiguration:
    """Explicit subset of channels at one target, canonical order, no defaults."""
    channels: tuple[ReceptorChannel, ...]

    def verify(self):
        _require(type(self.channels) is tuple and 1 <= len(self.channels) <= len(_ORDER)
                 and all(type(x) is ReceptorChannel for x in self.channels),
                 'explicit bounded ordered receptor channels required')
        for channel in self.channels:
            channel.verify()
        ranks = tuple(_ORDER.index(x.receptor) for x in self.channels)
        _require(ranks == tuple(sorted(set(ranks))), 'unique canonical receptor channel order')

    @property
    def fingerprint(self):
        self.verify()
        rows = [{'receptor': c.receptor.value, 'kinetics': c.kinetics.record.sha256_hex,
                 'coupling': c.coupling.record.sha256_hex,
                 'voltage_block': None if c.voltage_block is None else c.voltage_block.record.sha256_hex}
                for c in self.channels]
        return sha256(_json_bytes({'schema': 'synthetic-receptor-configuration-v1',
                                   'channels': rows})).hexdigest()


@dataclass(frozen=True)
class ChannelState:
    receptor: Receptor
    drive: float
    response: float


@dataclass(frozen=True)
class ReceptorState:
    configuration_fingerprint: str
    step_index: int
    elapsed_ms: float
    channels: tuple[ChannelState, ...]

    def verify(self, config):
        _require(type(config) is ReceptorConfiguration
                 and type(self.configuration_fingerprint) is str
                 and self.configuration_fingerprint == config.fingerprint
                 and type(self.step_index) is int and self.step_index >= 0
                 and type(self.channels) is tuple and len(self.channels) == len(config.channels),
                 'exact caller-owned receptor state scope')
        _number(self.elapsed_ms, 'finite nonnegative receptor elapsed ms', nonnegative=True)
        _require((self.step_index == 0) == (self.elapsed_ms == 0.0),
                 'consistent receptor state step/time')
        for state, channel in zip(self.channels, config.channels):
            _require(type(state) is ChannelState and state.receptor is channel.receptor,
                     'exact receptor state channel identity')
            _number(state.drive, 'finite nonnegative receptor drive', nonnegative=True)
            _number(state.response, 'finite nonnegative receptor response', nonnegative=True)
            if self.step_index == 0:
                _require(state.drive == 0.0 and state.response == 0.0,
                         'explicit zero receptor genesis required')


@dataclass(frozen=True)
class ReceptorArrival:
    receptor: Receptor
    release_units: float


@dataclass(frozen=True)
class ReceptorCurrent:
    receptor: Receptor
    ungated_conductance_ns: float
    gate_multiplier: float
    effective_conductance_ns: float
    current_pa: float


@dataclass(frozen=True)
class ReceptorStep:
    state: ReceptorState
    sampled_voltage_mv: float
    currents: tuple[ReceptorCurrent, ...]
    total_current_pa: float


def initial_receptor_state(config):
    _require(type(config) is ReceptorConfiguration, 'explicit receptor configuration required')
    return ReceptorState(config.fingerprint, 0, 0.0,
                         tuple(ChannelState(c.receptor, 0.0, 0.0) for c in config.channels))


def _cascade(drive, response, arrival, dt, tau_drive, tau_response):
    """Exact linear two-stage proxy at end-of-step for arrival at start.

    dx/dt=-x/tau_drive, dy/dt=(x-y)/tau_response; x jumps at t=0.
    Stable coefficient incl. equal time constants; no Euler tuning.
    """
    x = _number(drive + arrival, 'finite receptor arrival accumulation', nonnegative=True)
    a = _number(dt / tau_drive, 'finite positive receptor drive interval', positive=True)
    b = _number(dt / tau_response, 'finite positive receptor response interval', positive=True)
    distance = abs(a - b)
    ratio = 1.0 if distance == 0.0 else -math.expm1(-distance) / distance
    coefficient = _number((b * ratio) * math.exp(-min(a, b)),
                          'finite nonnegative receptor cascade coefficient', nonnegative=True)
    next_drive = _number(x * math.exp(-a), 'finite nonnegative next receptor drive', nonnegative=True)
    next_response = _number(response * math.exp(-b) + x * coefficient,
                            'finite nonnegative next receptor response', nonnegative=True)
    return next_drive, next_response


def advance_receptors(config, state, arrivals, *, dt_ms, postsynaptic_mv):
    """Pure explicit scalar step; immutable caller-owned state in and out.

    Arrivals must include exactly one ordered entry per configured channel
    (explicit 0.0 means no arrival). The supplied voltage is a sampled
    postsynaptic voltage used only for end-of-step current readout; this
    reference does not integrate membrane or feed a solver. Positive inward
    current = effective nS * (reversal mV - sampled voltage mV), in pA.
    """
    _require(type(config) is ReceptorConfiguration and type(state) is ReceptorState,
             'explicit receptor configuration and state required')
    state.verify(config)
    _number(dt_ms, 'finite positive receptor dt ms', positive=True)
    _number(postsynaptic_mv, 'finite postsynaptic sample mV')
    elapsed = _number(state.elapsed_ms + dt_ms, 'finite receptor elapsed ms', nonnegative=True)
    _require(elapsed > state.elapsed_ms, 'strictly advancing receptor time')
    _require(type(arrivals) is tuple and len(arrivals) == len(config.channels),
             'exact explicit arrival roster per configured channel')
    for arrival, channel in zip(arrivals, config.channels):
        _require(type(arrival) is ReceptorArrival and arrival.receptor is channel.receptor,
                 'exact ordered receptor arrival identity')
        _number(arrival.release_units, 'finite nonnegative receptor release units', nonnegative=True)
    # Validate all inputs before computing immutable outputs. No state
    # modification even on a numerical or provenance failure.
    states = []
    readouts = []
    for channel, previous, arrival in zip(config.channels, state.channels, arrivals):
        kinetics = channel.kinetics
        if channel.receptor is Receptor.GABA_B:
            tau_drive, tau_response = kinetics.signal_decay_ms, kinetics.effector_decay_ms
        else:
            tau_drive, tau_response = kinetics.drive_decay_ms, kinetics.response_decay_ms
        drive, response = _cascade(previous.drive, previous.response, arrival.release_units,
                                   dt_ms, tau_drive, tau_response)
        ungated = _number(response * channel.coupling.conductance_ns_per_release_unit,
                          'finite nonnegative receptor conductance nS', nonnegative=True)
        gate = (channel.voltage_block.multiplier(postsynaptic_mv)
                if channel.voltage_block is not None else 1.0)
        effective = _number(ungated * gate, 'finite nonnegative effective receptor nS', nonnegative=True)
        difference = _number(channel.coupling.reversal_mv - postsynaptic_mv,
                             'finite receptor driving force mV')
        current = _number(effective * difference, 'finite receptor current pA')
        states.append(ChannelState(channel.receptor, drive, response))
        readouts.append(ReceptorCurrent(channel.receptor, ungated, gate, effective, current))
    try:
        total = math.fsum(row.current_pa for row in readouts)
    except OverflowError as exc:
        raise ValueError('finite total receptor current pA') from exc
    _number(total, 'finite total receptor current pA')
    new_state = ReceptorState(state.configuration_fingerprint, state.step_index + 1,
                              elapsed, tuple(states))
    new_state.verify(config)
    return ReceptorStep(new_state, postsynaptic_mv, tuple(readouts), total)
