"""Small observed-source circuit manifest; no anatomical dynamics promotion.

The anatomy-only manifest deliberately cannot carry physiological parameters.
Only an explicitly labelled FABRICATED fixture can construct a runtime.
"""
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
from itertools import permutations
import json
import math


class Origin(str, Enum):
    FABRICATED = "fabricated"
    OBSERVED_SOURCE = "observed_source"


class Direction(str, Enum):
    POSITIVE = "observed_positive_in_source"
    NO_POSITIVE = "qualified_query_no_positive_in_scope"
    UNKNOWN = "unqualified_or_unobserved"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _text(s):
    return type(s) is str and bool(s.strip())


def _sha(s):
    return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _count(v):
    return type(v) is int and v >= 0


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PairObservation:
    pre: int
    post: int
    state: Direction
    source_contacts: int | None
    receipt_ref: str

    def __post_init__(self):
        _require(_count(self.pre) and _count(self.post) and self.pre != self.post,
                 "expected distinct nonnegative slots")
        _require(type(self.state) is Direction and _text(self.receipt_ref),
                 "explicit directional state and receipt required")
        if self.state is Direction.POSITIVE:
            _require(_count(self.source_contacts) and self.source_contacts > 0,
                     "positive source multiplicity required")
        elif self.state is Direction.NO_POSITIVE:
            _require(_count(self.source_contacts) and self.source_contacts == 0,
                     "qualified no-positive count must be zero in source scope")
        else:
            _require(self.source_contacts is None,
                     "unqualified direction must retain unknown count")


@dataclass(frozen=True)
class BoundaryObservation:
    """Admitted observed-positive counts only, not all anatomical partners."""

    slot: int
    role: str
    receipt_ref: str
    outside_pairs: int | None
    outside_contacts: int | None
    admitted_total_pairs: int | None
    admitted_total_contacts: int | None

    def __post_init__(self):
        _require(_count(self.slot) and self.role in ("incoming", "outgoing")
                 and _text(self.receipt_ref), "invalid boundary slot, role or receipt")
        values = (self.outside_pairs, self.outside_contacts,
                  self.admitted_total_pairs, self.admitted_total_contacts)
        _require(all(v is None for v in values) or all(_count(v) for v in values),
                 "boundary counts must be all known or all unknown")
        if self.outside_pairs is not None:
            _require(self.outside_contacts >= self.outside_pairs
                     and self.admitted_total_contacts >= self.admitted_total_pairs
                     and (self.outside_pairs != 0 or self.outside_contacts == 0)
                     and (self.admitted_total_pairs != 0 or self.admitted_total_contacts == 0),
                     "boundary direction/record multiplicity mismatch")


@dataclass(frozen=True)
class ObservedMotif:
    origin: Origin
    species_label: str
    source_id: str
    source_version: str
    source_sha256: str
    selection_receipt_sha256: str
    admitted_source_scope: str
    n_slots: int
    pairs: tuple[PairObservation, ...]
    boundary: tuple[BoundaryObservation, ...]

    def __post_init__(self):
        _require(type(self.origin) is Origin and all(_text(x) for x in
                 (self.species_label, self.source_id, self.source_version,
                  self.admitted_source_scope)), "explicit origin and scope required")
        _require(_sha(self.source_sha256) and _sha(self.selection_receipt_sha256),
                 "exact source and selection receipt digests required")
        _require(type(self.n_slots) is int and 3 <= self.n_slots <= 8,
                 "only bounded three-to-eight-slot motifs supported")
        _require(type(self.pairs) is tuple and all(type(p) is PairObservation for p in self.pairs),
                 "explicit ordered observation tuple required")
        _require(type(self.boundary) is tuple and all(type(b) is BoundaryObservation for b in self.boundary),
                 "explicit boundary observation tuple required")
        required = set(permutations(range(self.n_slots), 2))
        keys = {(p.pre, p.post) for p in self.pairs}
        _require(keys == required and len(self.pairs) == len(keys),
                 "all nonself directions require one explicit observation")
        bkeys = {(b.slot, b.role) for b in self.boundary}
        required_boundary = {(i, role) for i in range(self.n_slots)
                             for role in ("incoming", "outgoing")}
        _require(bkeys == required_boundary and len(self.boundary) == len(bkeys),
                 "explicit incoming and outgoing boundary records required for every slot")
        positive = tuple(p for p in self.pairs if p.state is Direction.POSITIVE)
        for b in self.boundary:
            if b.outside_pairs is None:
                continue
            inside = [p for p in positive if
                      (p.pre if b.role == "outgoing" else p.post) == b.slot]
            _require(b.admitted_total_pairs == b.outside_pairs + len(inside)
                     and b.admitted_total_contacts == b.outside_contacts +
                     sum(p.source_contacts for p in inside),
                     "admitted positive boundary conservation failed")
        object.__setattr__(self, "pairs", tuple(sorted(self.pairs, key=lambda p: (p.pre, p.post))))
        object.__setattr__(self, "boundary", tuple(sorted(self.boundary, key=lambda b: (b.slot, b.role))))

    def to_dict(self):
        payload = asdict(self)
        payload["schema"] = "observed-motif-boundary-v1"
        payload["physiological_sign_weight_and_delay_qualified"] = False
        payload["scope_boundary"] = "admitted source positives only; outside anatomy unresolved"
        for p in payload["pairs"]:
            p.update(sign=None, weight_nS=None, delay_ms=None)
        return payload

    @property
    def fingerprint(self):
        return _digest(self.to_dict())

    @property
    def positive_pairs(self):
        return tuple((p.pre, p.post) for p in self.pairs if p.state is Direction.POSITIVE)


@dataclass(frozen=True)
class EdgeAssumption:
    pre: int
    post: int
    sign: int
    weight_nS: float
    delay_steps: int

    def __post_init__(self):
        _require(_count(self.pre) and _count(self.post) and self.pre != self.post,
                 "invalid explicit engineering pair")
        _require(type(self.sign) is int and self.sign in (-1, 1), "explicit +1/-1 assumption required")
        _require(type(self.weight_nS) in (int, float) and math.isfinite(self.weight_nS)
                 and self.weight_nS > 0, "finite positive engineering conductance required")
        _require(type(self.delay_steps) is int and self.delay_steps > 0,
                 "explicit positive integer delay steps required")


@dataclass(frozen=True)
class FabricatedScenario:
    """No defaults: requires an exact manifest binding and projection choice."""

    manifest_sha256: str
    basis: str
    boundary_policy: str
    edge_assumptions: tuple[EdgeAssumption, ...]

    def __post_init__(self):
        _require(_sha(self.manifest_sha256)
                 and self.basis == "fabricated_engineering_assumptions"
                 and self.boundary_policy == "closed_observed_positive_projection",
                 "explicit fabricated scenario and boundary omission acknowledgement required")
        _require(type(self.edge_assumptions) is tuple
                 and all(type(e) is EdgeAssumption for e in self.edge_assumptions),
                 "explicit per-positive-edge assumptions required")
        keys = {(e.pre, e.post) for e in self.edge_assumptions}
        _require(len(keys) == len(self.edge_assumptions), "duplicate engineering edge assumption")
        object.__setattr__(self, "edge_assumptions",
                           tuple(sorted(self.edge_assumptions, key=lambda e: (e.pre, e.post))))


def projection_plan(motif, scenario):
    """No physiology implied; all observed positives and only those positives."""

    _require(type(motif) is ObservedMotif and motif.origin is Origin.FABRICATED,
             "real observed-source dynamics are not enabled by this fixture")
    _require(type(scenario) is FabricatedScenario and
             scenario.manifest_sha256 == motif.fingerprint, "scenario/receipt mismatch")
    keys = tuple((e.pre, e.post) for e in scenario.edge_assumptions)
    _require(bool(keys) and keys == motif.positive_pairs,
             "assumptions must cover precisely every observed-positive internal direction")
    provenance = _digest({"schema": "fabricated-observed-positive-projection-v1",
                          "manifest": motif.fingerprint,
                          "scenario": asdict(scenario)})
    return {
        "n_slots": motif.n_slots, "pre": tuple(e.pre for e in scenario.edge_assumptions),
        "post": tuple(e.post for e in scenario.edge_assumptions),
        "weight_nS": tuple(e.weight_nS for e in scenario.edge_assumptions),
        "inhibitory": tuple(e.sign < 0 for e in scenario.edge_assumptions),
        "delay_steps": tuple(e.delay_steps for e in scenario.edge_assumptions),
        "provenance_fingerprint": provenance,
    }


def compile_fabricated_fixture(motif, scenario, *, neuron_parameters,
                               conductance, dt_ms, substeps, dtype):
    """Exact direct SNN graph; no probability sampler, no physiological defaults."""

    plan = projection_plan(motif, scenario)
    _require(type(neuron_parameters) is tuple and len(neuron_parameters) == plan["n_slots"],
             "explicit parameters required for every slot")
    _require(type(dt_ms) in (int, float) and math.isfinite(dt_ms) and dt_ms > 0
             and type(substeps) is int and substeps > 0,
             "explicit positive integration configuration required")
    import torch
    from core.connectivity.sparse_connectivity import SparseConnectivity
    from core.dynamics.adaptive_dynamics import AdExParameters, ConductanceSynapseParameters
    from core.dynamics.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.dynamics.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration

    _require(all(type(p) is AdExParameters for p in neuron_parameters),
             "explicit AdExParameters required")
    _require(type(conductance) is ConductanceSynapseParameters and
             dtype in (torch.float32, torch.float64), "explicit conductance and floating dtype required")
    n = plan["n_slots"]
    graph = SparseConnectivity(
        pre_indices=torch.tensor(plan["pre"], dtype=torch.int64, device="cpu"),
        post_indices=torch.tensor(plan["post"], dtype=torch.int64, device="cpu"),
        weights_nS=torch.tensor(plan["weight_nS"], dtype=dtype, device="cpu"),
        is_inhibitory=torch.tensor(plan["inhibitory"], dtype=torch.bool, device="cpu"),
        n_pre=n, n_post=n,
    )
    _require(bool(torch.all(graph.weights_nS > 0)), "engineering conductance underflow")
    neurons = HeterogeneousAdExConfiguration(tuple(f"fixture-{i}" for i in range(n)),
                                              neuron_parameters)
    return HeterogeneousCircuitConfiguration(
        neurons=neurons, connectivity=graph, delay_steps=plan["delay_steps"],
        dt_ms=dt_ms, substeps=substeps, conductance=conductance,
        provenance_fingerprint=plan["provenance_fingerprint"],
    )
