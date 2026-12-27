"""Cross-source bilateral AAL label/profile alignment (normalized-only).

The label counterpart is a lexical atlas mapping, not proven anatomical
homology. No count files, raw-matrix export, physiological weights, fitting,
or model mutation. All cosine comparisons use exact rational arithmetic.
"""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import re

from scripts import osf_aal_rank_affinity_holdout as prior

BASE = "af92402934592ad0995d7656acdf199f09664594"
PRIOR_BLOB = "3a795ddb396a19c1396c5107d74243c6dfbddde7"
PRIOR_SHA = "eb1046b9cd3576276adf6f256096d33a9140bc65f233940936e2c465d6117f91"
SLOTS = (1, 2, 3, 4, 5)
N = 90
EXPECTED_PAIRS = 45
MAX_SLOTS = 5
NORM_KEYS = ("source", "correct_mirrored", "wrong_mirrored", "correct_unmirrored")
METRICS = ("correct_mirrored", "wrong_mirrored", "correct_unmirrored")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bilateral_mapping(labels, *, expected_pairs=EXPECTED_PAIRS):
    """Exact source-order prefix mapping, no case-fold, trim or index guess."""
    n = len(labels)
    require(type(expected_pairs) is int and 3 <= expected_pairs <= EXPECTED_PAIRS
            and n == 2 * expected_pairs, "bilateral label cardinality")
    by_base = {}
    for i, item in enumerate(labels):
        require(type(item) in (tuple, list) and len(item) == 2
                and item[0] == str(i + 1) and type(item[1]) is str,
                "noncanonical atlas sequence")
        m = re.fullmatch(r"([LR]) ([A-Za-z][A-Za-z0-9.()_-]*(?: [A-Za-z0-9.()_-]+)*)", item[1], re.ASCII)
        require(m is not None, "missing exact bilateral label prefix")
        side, base = m.groups()
        row = by_base.setdefault(base, {})
        require(side not in row, "duplicate atlas base/side")
        row[side] = i
    require(len(by_base) == expected_pairs
            and all(set(v) == {"L", "R"} for v in by_base.values()),
            "unpaired or ambiguous atlas labels")
    names = sorted(by_base)
    mirror = [-1] * n
    decoy = [-1] * n
    for k, base in enumerate(names):
        sides, next_sides = by_base[base], by_base[names[(k + 1) % len(names)]]
        for side, opposite in (("L", "R"), ("R", "L")):
            i = sides[side]
            mirror[i] = sides[opposite]
            decoy[i] = next_sides[opposite]
    require(sorted(mirror) == list(range(n)) and sorted(decoy) == list(range(n)),
            "atlas transformations are not bijections")
    require(all(mirror[mirror[i]] == i and mirror[i] != i and decoy[i] != i
                and decoy[i] != mirror[i] for i in range(n)),
            "non-involutive mirror or fixed-point decoy")
    return tuple(mirror), tuple(decoy)


def exact_matrix(matrix, n):
    prior.validate_matrix(matrix, n)
    return tuple(tuple(Fraction(value) for value in row) for row in matrix)


def norm2(row):
    return sum((x*x for x in row), Fraction(0))


def cosine2(x, y, nx, ny):
    """Cosine squared for nonnegative vectors, exact rational comparison."""
    if not nx or not ny:
        return None
    d = sum((a*b for a, b in zip(x, y)), Fraction(0))
    value = d*d / (nx*ny)
    require(0 <= value <= 1, "cosine squared outside exact range")
    return value


def compare_one(a, b, seed, mirror, decoy):
    n = len(mirror)
    correct = mirror[seed]
    wrong = decoy[seed]
    excluded = {seed, correct, wrong, mirror[wrong]}
    require(len(excluded) == 4 and {mirror[j] for j in excluded} == excluded,
            "mask is not two distinct complete bilateral pairs")
    columns = tuple(j for j in range(n) if j not in excluded)
    require(len(columns) == n-4, "mask extent")
    x = tuple(a[seed][j] for j in columns)
    y = tuple(b[correct][mirror[j]] for j in columns)
    z = tuple(b[wrong][mirror[j]] for j in columns)
    w = tuple(b[correct][j] for j in columns)
    norms = dict(zip(NORM_KEYS, map(norm2, (x, y, z, w))))
    zero_keys = tuple(k for k in NORM_KEYS if not norms[k])
    if zero_keys:
        return None, zero_keys
    values = {
        "correct_mirrored": cosine2(x, y, norms["source"], norms["correct_mirrored"]),
        "wrong_mirrored": cosine2(x, z, norms["source"], norms["wrong_mirrored"]),
        "correct_unmirrored": cosine2(x, w, norms["source"], norms["correct_unmirrored"]),
    }
    return values, ()


def median_exact(values):
    if not values:
        return None
    xs = sorted(values)
    n = len(xs)
    return xs[n//2] if n % 2 else (xs[n//2-1] + xs[n//2]) / 2


def display(value):
    # Exact rational comparisons and medians are already decided. Binary64
    # is only a compact presentation of the final aggregate scalar.
    return None if value is None else float(value)


def summarize(records, planned, *, group_number=None):
    require(len(records) == planned, "planned seed comparison coverage mismatch")
    zeros = Counter(k for values, reasons in records for k in reasons)
    patterns = Counter("+".join(reasons) for values, reasons in records if reasons)
    elig = [values for values, reasons in records if not reasons]
    require(all(values is not None and set(values) == set(METRICS) for values in elig),
            "eligible record schema")
    c = {
        "planned_comparisons": planned,
        "eligible_complete_comparisons": len(elig),
        "ineligible_zero_norm_comparisons": planned - len(elig),
        "zero_norm_by_profile": {k: zeros[k] for k in NORM_KEYS},
        "zero_norm_reason_patterns": dict(sorted(patterns.items())),
        "median_cosine_squared": {k: display(median_exact([v[k] for v in elig]))
                                  for k in METRICS},
    }
    require(sum(patterns.values()) == c["ineligible_zero_norm_comparisons"],
            "zero norm accounting invariant")
    for baseline in ("wrong_mirrored", "correct_unmirrored"):
        differences = [v["correct_mirrored"] - v[baseline] for v in elig]
        wins = sum(d > 0 for d in differences)
        ties = sum(d == 0 for d in differences)
        losses = sum(d < 0 for d in differences)
        require(wins + ties + losses == len(elig), "comparison accounting invariant")
        c["versus_" + baseline] = {
            "wins": wins, "ties": ties, "losses": losses,
            "median_paired_cosine_squared_difference": display(median_exact(differences)),
            "strict_majority_win": None if not elig else 2*wins > len(elig),
        }
    if group_number is not None:
        c["source_pair_group_number"] = group_number
    return c


def analyze(labels, matrices, *, expected_pairs=EXPECTED_PAIRS):
    mirror, decoy = bilateral_mapping(labels, expected_pairs=expected_pairs)
    n = len(mirror)
    require(2 <= len(matrices) <= MAX_SLOTS, "bounded source count")
    exact = tuple(exact_matrix(m, n) for m in matrices)
    records = []
    groups = []
    for group, (a, b) in enumerate(combinations(exact, 2), 1):
        # Each source row once in the earlier-slot matrix: both L->R and
        # R->L named counterpart directions, not transposed subject inputs.
        local = [compare_one(a, b, i, mirror, decoy) for i in range(n)]
        groups.append(summarize(local, n, group_number=group))
        records.extend(local)
    total = n * (len(exact) * (len(exact) - 1) // 2)
    return {
        "atlas": {"source_labels": n, "bilateral_named_pairs": expected_pairs,
                  "mirror_involution": True, "decoy_is_fixed_point_free": True,
                  "excluded_columns_each_comparison": 4, "compared_columns_each_comparison": n-4},
        "source_matrix_count": len(exact),
        "unordered_source_pair_group_count": len(groups),
        "all": summarize(records, total),
        "source_pair_groups": groups,
    }


def run(root, manifest_path, report_path):
    prior.verify_exact(Path(prior.__file__).read_bytes(), PRIOR_BLOB, PRIOR_SHA)
    prior.validate_source()
    manifest = prior.read_metadata(manifest_path, prior.MANIFEST_BLOB, prior.MANIFEST_SHA256)
    pinned = prior.normalized_pins(manifest)
    expected = prior.load_prior_report(report_path)
    label_key = ("atlas_labels", "AAL_regions.csv")
    # Validate the exact atlas counterpart map before opening matrix files.
    labels = prior.qc.labels(prior.read_one(root, pinned, label_key), n=N)
    bilateral_mapping(labels)
    matrices = []
    for i in SLOTS:
        key = ("normalized", f"S{i:03d}")
        m = prior.qc.matrix(prior.read_one(root, pinned, key), n=N, counts=False)
        prior.validate_matrix(m, N)
        prior.verify_prior_descriptive(m, expected[i-1])
        matrices.append(m)
    result = analyze(labels, matrices)
    require(result["all"]["planned_comparisons"] == 900
            and result["unordered_source_pair_group_count"] == 10,
            "frozen 900 comparison design changed")
    return {
        "schema_version": 1,
        "status": "normalized_only_bilateral_profile_alignment_completed",
        "base_commit": BASE,
        "source_provenance": {
            "source_doi": "10.17605/OSF.IO/YW5VF",
            "publication_doi": "10.1038/s41597-022-01596-9",
            "license": "CC BY 4.0",
            "manifest_git_blob": prior.MANIFEST_BLOB,
            "manifest_sha256": prior.MANIFEST_SHA256,
            "acquisition_report_git_blob": prior.REPORT_BLOB,
            "acquisition_report_sha256": prior.REPORT_SHA256,
            "qc_helper_git_blob": prior.QC_BLOB,
            "qc_helper_sha256": prior.QC_SHA256,
            "allowlist_helper_git_blob": PRIOR_BLOB,
            "allowlist_helper_sha256": PRIOR_SHA,
            "verified_selected_data_files": len(pinned),
            "verified_selected_data_bytes": sum(v["size"] for v in pinned.values()),
        },
        "scope": "Same five convenience-cohort normalized seed-to-visited proportions; cross-source named atlas profile correspondence, not anatomical homology, population or axonal direction.",
        "metric": "Exact squared cosine; only aggregate display values converted to binary64. No source matrix renormalization, fitting or export.",
        "control_limit": "Fixed wrong-base counterpart and unmirrored target order are descriptive decoys, not statistical nulls or known biological negatives.",
        "raw_count_files_opened": 0,
        "raw_count_equivalence_established": False,
        "biological_validation_established": False,
        "functional_integration_ready": False,
        "runtime_changed": False,
        **result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="private normalized/label source root")
    p.add_argument("--manifest", type=Path, default=prior.DEFAULT_MANIFEST)
    p.add_argument("--acquisition-report", type=Path, default=prior.DEFAULT_REPORT)
    a = p.parse_args()
    try:
        r = run(a.root, a.manifest, a.acquisition_report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(2, "AAL bilateral profile alignment refused: " + str(exc) + "\n")
    print(json.dumps(r, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
