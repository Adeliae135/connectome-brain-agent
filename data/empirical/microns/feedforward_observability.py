"""Diagnostic only: evidence for an observed-source feed-forward motif.

The public MICrONS receipt does not contain an endpoint graph. An unknown
direction is neither a positive direction nor a qualified negative query.
No data acquisition, raw identity mapping, simulator or admission gate.
"""
from __future__ import annotations

import hashlib
from enum import Enum
from itertools import permutations
import json
from pathlib import Path


RECEIPT_PATH = "data/empirical/microns/six_roi_admissibility_receipt.json"
RECEIPT_SHA256 = "c1ac13f063c0623b515431b91b6b9e991c9b5788e0a8e8b36d40307d2d39834c"
RECEIPT_BLOB = "352d9179a0147088829408d1d5ace386a88b67f3"


class Direction(Enum):
    POSITIVE = "observed_positive_in_source"
    NO_POSITIVE = "qualified_query_no_positive_in_scope"
    UNKNOWN = "unqualified_or_unobserved"


def required_directions(vertex_count):
    """Small diagnostic only, at most the six declared MICrONS slots."""
    if type(vertex_count) is not int or not 3 <= vertex_count <= 6:
        raise ValueError("expected three to six distinct anonymous slots")
    return tuple(permutations(range(vertex_count), 2))


def summarize_templates(vertex_count, states):
    """Non-induced motif x->y, y->z, x->z.

    All three slots are distinct; other directions are irrelevant. A complete
    matrix of explicit Direction values is required, not a list of positives.
    The result counts ordered role assignments, not unordered neuron triples.
    This pure helper does not independently qualify input receipts.
    """
    pairs = required_directions(vertex_count)
    if type(states) is not dict:
        raise ValueError("expected explicit directional observations")
    for key, state in states.items():
        if (type(key) is not tuple or len(key) != 2
                or any(type(slot) is not int for slot in key)
                or type(state) is not Direction):
            raise ValueError("invalid slot pair or direction state")
    if set(states) != set(pairs):
        raise ValueError("missing, repeated scope or extraneous direction")
    confirmed = excluded = unresolved = 0
    for x, y, z in permutations(range(vertex_count), 3):
        triad = (states[x, y], states[y, z], states[x, z])
        if all(s is Direction.POSITIVE for s in triad):
            confirmed += 1
        elif any(s is Direction.NO_POSITIVE for s in triad):
            excluded += 1
        else:
            unresolved += 1
    return {
        "templates": confirmed + excluded + unresolved,
        "confirmed_by_available_receipts": confirmed,
        "ruled_out_by_qualified_queries": excluded,
        "unresolved": unresolved,
        "completion_count_interval": (confirmed, confirmed + unresolved),
    }


def audit_receipt(repo_root):
    """Read the exact current public aggregate; refuse changed source scope."""
    source = (Path(repo_root) / RECEIPT_PATH).read_bytes()
    git_blob = hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
    if hashlib.sha256(source).hexdigest() != RECEIPT_SHA256 or git_blob != RECEIPT_BLOB:
        raise ValueError("receipt pin mismatch; re-review the public evidence")
    receipt = json.loads(source)
    if (receipt["status"] != "documentary_admissibility_incomplete"
            or receipt["cohort"]["documented_candidate_rois"] != 6):
        raise ValueError("cohort scope changed")
    s = receipt["structural"]
    if (s["ordered_nonself_cohort_pairs"] != 30
            or s["directed_pairs_with_qualified_same_materialization_observation_receipt"] != 0
            or s["directed_pairs_without_qualified_observation_receipt"] != 30
            or s["positive_observed_edge_count"] is not None
            or s["observed_absent_edge_count"] is not None):
        raise ValueError("aggregate counts cannot be assigned to individual slots")
    for flag in ("independent_biological_identity_confirmation",
                 "source_circuit_ready", "physiological_parameterization_ready",
                 "functional_coupling_ready", "model_or_prediction_run",
                 "model_promotion"):
        if receipt["qualification"][flag] is not False:
            raise ValueError("qualification scope changed")

    # All directions are unqualified; this is the *only* state assignment
    # justified by the aggregate. It never instantiates a candidate graph.
    states = dict.fromkeys(required_directions(6), Direction.UNKNOWN)
    return {
        "status": "blocked_missing_endpoint_specific_observation_receipts",
        "source_receipt_sha256": RECEIPT_SHA256,
        "slots": 6,
        "qualified_direction_receipts": 0,
        "unqualified_direction_receipts": 30,
        "observed_positive_edge_count": None,
        "observed_absent_edge_count": None,
        "motif_observability": summarize_templates(6, states),
        "actual_biological_motif_count": None,
        "source_circuit_promoted": False,
    }


if __name__ == "__main__":
    print(json.dumps(audit_receipt(Path(__file__).resolve().parents[3]), indent=2))
