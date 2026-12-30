"""Bounded Hemibrain positive-direction convergence tally on caller-provided text.

This is the portable arithmetic of an earlier qualified structural screen,
not the original source-admission worker. It performs no file or network
access. Callers must establish source provenance, exact-byte identity, and
global pair uniqueness independently. Only aggregates are returned.
"""
import csv
import math
import time
from collections import Counter, defaultdict

PAM, PPL1, KC, MBON = "PAM", "PPL1", "KC", "MBON"
LABELS = (PAM, PPL1, KC, MBON)
EXCLUDED = (KC, MBON)
TARGET_KEYS = ("PAM_only", "PPL1_only", "both", "neither_positive_observed")
MAX_TARGETS = 20_000
MAX_ELIGIBLE_DIRECTIONS = 250_000
MAX_ROSTER_ROWS = 25_000
MAX_SOURCE_ROWS = 3_550_403
MAX_SOURCE_CONTACTS = 14_329_229
MAX_WALL_SECONDS = 120.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive_decimal(s):
    require(s.isascii() and s.isdigit() and not s.startswith("0"),
            "invalid positive decimal")
    return int(s)


def _deadline(seconds):
    require(type(seconds) in (int, float) and math.isfinite(seconds)
            and 0 < seconds <= MAX_WALL_SECONDS, "invalid wall-time cap")
    return time.monotonic() + seconds


def _check_wall(deadline):
    require(time.monotonic() < deadline, "wall-time cap exceeded")


def _typed_rows(stream, header, deadline):
    _check_wall(deadline)
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == list(header), "unexpected header")
    for i, row in enumerate(reader, 1):
        if i % 1000 == 0:
            _check_wall(deadline)
        require(len(row) == len(header), "bad row extent")
        yield row
    _check_wall(deadline)


def _roster(text, n, k, m, deadline):
    identifiers = {}
    counts = Counter()
    for body, typ, _instance in _typed_rows(text, ("bodyId", "type", "instance"), deadline):
        x = positive_decimal(body)
        require(x not in identifiers, "duplicate body")
        require(len(identifiers) < n, "roster row cap")
        label = next((p for p in LABELS if typ.startswith(p)), "other")
        identifiers[x] = label
        counts[label] += 1
    require(len(identifiers) == n and counts[KC] == k and counts[MBON] == m,
            "prior roster count mismatch")
    require(4 <= counts[PAM] <= 512 and 4 <= counts[PPL1] <= 512,
            "prespecified source cohort size gate")
    require(n - counts[KC] - counts[MBON] <= MAX_TARGETS, "eligible target cap")
    return identifiers, {
        "all_vertices": n,
        "PAM_prefix": counts[PAM],
        "PPL1_prefix": counts[PPL1],
        "excluded_KC_prefix": counts[KC],
        "excluded_MBON_prefix": counts[MBON],
        "eligible_non_KC_MBON_targets": n-counts[KC]-counts[MBON],
        "other_non_KC_MBON": counts["other"],
    }


def _graph(text, roster_map, expect_e, expect_w, deadline):
    counts = defaultdict(lambda: [0, 0])
    check = defaultdict(set)
    strata = {label: {"eligible_pairs": 0, "eligible_contacts": 0,
                      "excluded_KC_MBON_pairs": 0, "excluded_KC_MBON_contacts": 0}
              for label in (PAM, PPL1)}
    sources_used = {PAM: set(), PPL1: set()}
    nr = weight = eligible_count = 0
    for a,b,v in _typed_rows(text, ("bodyId_pre", "bodyId_post", "weight"), deadline):
        a,b,v = positive_decimal(a),positive_decimal(b),positive_decimal(v)
        require(a != b and a in roster_map and b in roster_map, "invalid endpoint")
        nr += 1
        weight += v
        require(nr <= expect_e and weight <= expect_w, "prior full-source denominators exceeded")
        source = roster_map[a]
        if source in strata:
            s = strata[source]
            if roster_map[b] in EXCLUDED:
                s["excluded_KC_MBON_pairs"] += 1
                s["excluded_KC_MBON_contacts"] += v
            else:
                eligible_count += 1
                require(eligible_count <= MAX_ELIGIBLE_DIRECTIONS, "eligible positive direction cap")
                require(a not in check[b], "duplicate eligible direction")
                check[b].add(a)
                counts[b][int(source == PPL1)] += 1
                s["eligible_pairs"] += 1
                s["eligible_contacts"] += v
                sources_used[source].add(a)
    require((nr,weight) == (expect_e,expect_w), "prior full-source denominators")
    targets = Counter()
    incidence = multi = 0
    independent_used = {PAM: set(), PPL1: set()}
    for i, (x,tag) in enumerate(roster_map.items()):
        if i % 1000 == 0:
            _check_wall(deadline)
        if tag in EXCLUDED:
            require(x not in check and x not in counts, "excluded target in test graph")
            continue
        a,b = counts.get(x,(0,0))
        set_a = {y for y in check.get(x,()) if roster_map[y] == PAM}
        set_b = {y for y in check.get(x,()) if roster_map[y] == PPL1}
        require((len(set_a),len(set_b)) == (a,b)
                and len(set_a)+len(set_b) == len(check.get(x,())), "independent target-source set count mismatch")
        independent_used[PAM].update(set_a)
        independent_used[PPL1].update(set_b)
        kind = ("both" if a and b else "PAM_only" if a else "PPL1_only" if b
                else "neither_positive_observed")
        targets[kind] += 1
        incidence += a*b
        multi += int(a >= 2 and b >= 2)
    require(sources_used == independent_used, "independent used source mismatch")
    require(sum(sum(v) for v in counts.values()) == eligible_count
            == sum(s["eligible_pairs"] for s in strata.values()), "positive direction accounting")
    require(sum(targets.values()) == sum(x not in EXCLUDED for x in roster_map.values()),
            "target scope conservation")
    for label in (PAM, PPL1):
        strata[label]["distinct_source_vertices_with_eligible_support"] = len(sources_used[label])
    _check_wall(deadline)
    return {
        "source_direction_rows": nr,
        "source_contacts": weight,
        "eligible_positive_directions": eligible_count,
        "strata": strata,
        "non_KC_MBON_targets": {k: targets[k] for k in TARGET_KEYS},
        "cross_class_source_pair_target_incidences": incidence,
        "common_targets_with_at_least_two_each": multi,
        "independent_target_count_set_comparisons": sum(targets.values()),
        "qualified_structural_evidence_scope":
            "exact observed positive traced-adjacency rows only; no physiological or complete anatomical inference",
        "biological_validation": False,
        "model_promotion": False,
    }


def convergence(roster_text, directions_text, *, expected_vertices, expected_kc,
                expected_mbon, expected_directions, expected_contacts, wall_seconds=120.0):
    """Analyze two caller-owned CSV iterators once; fail closed on invalid inputs.

    Corpus-specific denominators are mandatory. The wall deadline is cooperative
    across both streams and the aggregation loop; it cannot interrupt a
    blocking caller-provided iterator. The caller is responsible for bounded,
    verified input bytes, global pair uniqueness and any process-level limits.
    A result is an arithmetic diagnostic, not source qualification.
    """
    vals = (expected_vertices, expected_kc, expected_mbon, expected_directions, expected_contacts)
    require(all(type(x) is int and x >= 0 for x in vals), "invalid expected denominators")
    require(0 < expected_vertices <= MAX_ROSTER_ROWS
            and expected_kc+expected_mbon <= expected_vertices, "roster cap")
    require(expected_vertices-expected_kc-expected_mbon <= MAX_TARGETS, "eligible target cap")
    require(expected_directions <= MAX_SOURCE_ROWS
            and expected_directions <= expected_contacts <= MAX_SOURCE_CONTACTS, "direction/contact cap")
    deadline = _deadline(wall_seconds)
    roster_map, summary = _roster(roster_text, expected_vertices, expected_kc, expected_mbon, deadline)
    result = _graph(directions_text, roster_map, expected_directions, expected_contacts, deadline)
    result["roster"] = summary
    result["graph_parse_passes"] = 1
    result["source_provenance_verified"] = False
    result["physiological_sign_or_weight_qualified"] = False
    result["actual_biological_convergence_function_qualified"] = False
    return result
