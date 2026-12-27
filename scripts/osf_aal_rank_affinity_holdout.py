"""Held-out normalized-only human AAL regional rank-affinity diagnostic.

Uses only five already verified normalized matrices and the ordered atlas
label file. Never opens raw count, MRI, clinical or demographic files.
Probabilistic tractography seed-to-visited proportions are not axonal
direction, synaptic weights or biological pathways.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

from scripts import osf_aal_qc_actual as qc

BASE = "b20c9e3d1e28b6145e0bda395a5dcc54a616acf9"
N = 90
K = 5
TRAIN = (1, 2, 3)
HELDOUT = (4, 5)
MANIFEST_BLOB = "5c29104e43b05d7566d4b17de5b1d28e1af66f47"
MANIFEST_SHA256 = "eba194c35af0c72194357c670c8d4364e38caab9c5aa44a2d6b8fa720d83f43b"
QC_BLOB = "277266219ca1a34b5f84d1a76e8256336aed5f0b"
QC_SHA256 = "91524ecdae75df3fb988b442078f89c3efcffc2f92f97cd054b4fe58e0928dbe"
REPORT_BLOB = "c642afa5b20cf2f4a1db92a1e5468a6def0a525f"
REPORT_SHA256 = "e35ffee07a1bbc314040307a879260964a2d7960c3d1a940fe0bffe751080432"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = DEFAULT_ROOT / "data/empirical/osf_human_aal/frozen_manifest.json"
DEFAULT_REPORT = DEFAULT_ROOT / "data/empirical/osf_human_aal/actual_acquisition_qc_report.json"
MAX_METADATA = 64 * 1024
ALLOWED = (("atlas_labels", "AAL_regions.csv"),) + tuple(
    ("normalized", f"S{i:03d}") for i in TRAIN+HELDOUT)
STATUSES = ("eligible", "insufficient_positive", "boundary_tie")


@dataclass(frozen=True)
class Selection:
    status: str
    targets: tuple[int, ...] = ()


@dataclass(frozen=True)
class Template:
    n: int
    k: int
    consensus: tuple[Selection, ...]
    popular: tuple[Selection, ...]
    popularity_counts: tuple[int, ...]
    individual_train_statuses: tuple[tuple[int, int, int], ...]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def verify_exact(raw, blob, sha256):
    require(git_blob(raw) == blob and hashlib.sha256(raw).hexdigest() == sha256,
            "exact metadata/parser pin mismatch")


def read_metadata(path, blob, sha256):
    with path.open("rb") as f:
        raw = f.read(MAX_METADATA + 1)
    require(len(raw) <= MAX_METADATA, "metadata byte limit")
    verify_exact(raw, blob, sha256)
    return json.loads(raw)


def validate_source():
    verify_exact(Path(qc.__file__).read_bytes(), QC_BLOB, QC_SHA256)


def normalized_pins(manifest):
    # Existing checker validates all manifest identities as metadata only.
    # Do NOT call qc.read_verified(): that routine opens count files.
    checked = qc.checked_manifest(manifest)
    selected = {key: checked[key] for key in ALLOWED}
    require(len(selected) == 6 and all(key[0] in ("normalized", "atlas_labels")
                                     for key in selected), "normalized-only input set")
    return selected


def read_one(root, pins, key):
    # The allowlist is checked before constructing/opening any path. No
    # raw-count path even for integrity diagnostics, nor symlink alternate.
    require(key in ALLOWED and key in pins, "unapproved input key")
    p = pins[key]
    group, stem = key
    if group == "normalized":
        expected_path = f"/structural_connectivity_matrices/{stem}.csv"
    else:
        expected_path = "/AAL_regions.csv"
    require(p["group"] == group and p["path"] == expected_path,
            "normalized-only path contract")
    root = Path(root).resolve()
    path = root / expected_path.lstrip("/")
    resolved = path.resolve(strict=True)
    require(resolved == path and root in resolved.parents, "symlink or path escape refused")
    with path.open("rb") as f:
        raw = f.read(p["size"] + 1)
    return qc.verify_bytes(raw, p)


def load_prior_report(path):
    d = read_metadata(path, REPORT_BLOB, REPORT_SHA256)
    require(d["source_doi"] == "10.17605/OSF.IO/YW5VF"
            and d["paper_doi"] == "10.1038/s41597-022-01596-9"
            and d["license"] == "CC BY 4.0"
            and d["manifest_sha256"] == MANIFEST_SHA256,
            "prior source provenance changed")
    require(d["actual_source_integrity_pass"] is True and d["atlas_order_verified"] is True
            and d["frozen_semantic_qc_pass"] is False
            and d["raw_count_equivalence_established"] is False
            and d["biological_validation_established"] is False,
            "prior QC scope/failed raw-count gate changed")
    descriptive = d["normalized_only_descriptive"]
    require(descriptive["all_diagonals_zero"] is True and descriptive["raw_count_gate_pass"] is False,
            "normalized-only QC scope changed")
    rows = descriptive["normalized_matrices"]
    require(len(rows) == 5, "prior normalized matrix count")
    return rows


def validate_matrix(matrix, n):
    require(type(n) is int and 2 <= n <= N and len(matrix) == n
            and all(len(row) == n for row in matrix), "matrix extent")
    for i, row in enumerate(matrix):
        for v in row:
            require(type(v) is Decimal and v.is_finite() and Decimal(0) <= v <= Decimal(1),
                    "not exact normalized Decimal proportion")
        require(row[i] == 0, "nonzero source diagonal; no silent removal")


def descriptive_stats(matrix):
    n = len(matrix)
    return {"dimension": n, "positions": n*n,
            "nonzero": sum(v != 0 for row in matrix for v in row),
            "diagonal_nonzero": sum(matrix[i][i] != 0 for i in range(n)),
            "min": str(min(v for row in matrix for v in row)),
            "max": str(max(v for row in matrix for v in row)),
            "asymmetry": qc.asym(matrix),
            "row_sum_min": str(min(sum(row) for row in matrix)),
            "row_sum_max": str(max(sum(row) for row in matrix))}


def verify_prior_descriptive(matrix, expected):
    actual = descriptive_stats(matrix)
    require(set(actual) == set(expected), "prior normalized descriptive schema")
    for key in actual:
        if key == "asymmetry" and actual[key] is not None and expected[key] is not None:
            # Source matrix bytes are exact; this floating descriptive
            # diagnostic is allowed machine-roundoff only.
            require(math.isclose(actual[key], expected[key], rel_tol=1e-12, abs_tol=1e-15),
                    "normalized asymmetry differs")
        else:
            require(actual[key] == expected[key], "normalized descriptive QC differs")


def top_positive(row, seed, k):
    """Positive nonself targets; boundary ties are ineligible, never broken."""
    n = len(row)
    require(type(seed) is int and 0 <= seed < n and type(k) is int and 1 <= k < n,
            "ranking bounds")
    # Exact sorting uses the stored Decimal (or integer popularity count)
    # directly; never unary minus or float conversion of probabilities.
    positive = [(j, v) for j, v in enumerate(row) if j != seed and v > 0]
    if len(positive) < k:
        return Selection("insufficient_positive")
    ordered = sorted(positive, key=lambda item: item[1], reverse=True)
    if len(ordered) > k and ordered[k-1][1] == ordered[k][1]:
        return Selection("boundary_tie")
    chosen = tuple(sorted(j for j, _ in ordered[:k]))
    require(len(chosen) == k and seed not in chosen, "invalid top target assignment")
    return Selection("eligible", chosen)


def status_counts(selections):
    counts = Counter(s.status for s in selections)
    require(set(counts) <= set(STATUSES), "unknown row selection status")
    return {s: counts[s] for s in STATUSES}


def fit_template(train_matrices, *, k=K):
    """Train on exactly three positions; no heldout input is accepted."""
    require(len(train_matrices) == len(TRAIN), "exactly three template matrices")
    n = len(train_matrices[0])
    require(type(k) is int and 1 <= k < n, "top-k extent")
    for matrix in train_matrices:
        validate_matrix(matrix, n)
    consensus = []
    for seed in range(n):
        # Odd sample median by exact comparison; never transform or average
        # the five source matrices, and never mix a held-out measurement.
        row = tuple(sorted(matrix[seed][j] for matrix in train_matrices)[1]
                    for j in range(n))
        consensus.append(top_positive(row, seed, k))
    popularity = [0]*n
    individual_statuses = []
    for matrix in train_matrices:
        selections = tuple(top_positive(row, seed, k) for seed, row in enumerate(matrix))
        counts = status_counts(selections)
        individual_statuses.append(tuple(counts[s] for s in STATUSES))
        for selection in selections:
            if selection.status == "eligible":
                for target in selection.targets:
                    popularity[target] += 1
    require(sum(popularity) == k*sum(x[0] for x in individual_statuses),
            "training-only popularity accounting")
    # Fixed training-only global target popularity; self exclusion and
    # ambiguous kth boundary use the same refusal contract as the template.
    baseline = tuple(top_positive(popularity, seed, k) for seed in range(n))
    return Template(n, k, tuple(consensus), baseline, tuple(popularity),
                    tuple(individual_statuses))


def template_digest(template):
    # Do not export any per-region rankings or popularity counts.
    data = {"n": template.n, "k": template.k,
            "consensus": [(s.status, s.targets) for s in template.consensus],
            "popularity_baseline": [(s.status, s.targets) for s in template.popular],
            "training_popularity": template.popularity_counts,
            "train_statuses": template.individual_train_statuses}
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ratio(value):
    q = Fraction(value)
    return {"numerator": q.numerator, "denominator": q.denominator,
            "decimal_approximation": float(q)}


def evaluate(template, heldout):
    n, k = template.n, template.k
    validate_matrix(heldout, n)
    truth = tuple(top_positive(row, seed, k) for seed, row in enumerate(heldout))
    patterns = Counter()
    c_hist = Counter({i: 0 for i in range(k+1)})
    p_hist = Counter({i: 0 for i in range(k+1)})
    paired = Counter({"consensus_more": 0, "equal": 0, "popularity_more": 0})
    cons_rows = popular_rows = common = 0
    c_shared = p_shared = 0
    c_jaccard = Fraction(0)
    p_jaccard = Fraction(0)
    for seed, (c, p, h) in enumerate(zip(template.consensus, template.popular, truth, strict=True)):
        patterns[f"consensus:{c.status}|popularity:{p.status}|heldout:{h.status}"] += 1
        cons_rows += c.status == h.status == "eligible"
        popular_rows += p.status == h.status == "eligible"
        if not c.status == p.status == h.status == "eligible":
            continue
        for selection in (c, p, h):
            require(len(selection.targets) == k and seed not in selection.targets,
                    "inadmissible row comparison")
        common += 1
        c_overlap = len(set(c.targets) & set(h.targets))
        p_overlap = len(set(p.targets) & set(h.targets))
        c_shared += c_overlap
        p_shared += p_overlap
        c_hist[c_overlap] += 1
        p_hist[p_overlap] += 1
        c_jaccard += Fraction(c_overlap, 2*k-c_overlap)
        p_jaccard += Fraction(p_overlap, 2*k-p_overlap)
        paired["consensus_more" if c_overlap > p_overlap else
               "popularity_more" if p_overlap > c_overlap else "equal"] += 1
    require(sum(patterns.values()) == n and sum(c_hist.values()) == sum(p_hist.values())
            == sum(paired.values()) == common, "eligibility/paired accounting")
    # Uniform nonself k-subset chance is an analytic weak reference,
    # not a degree-preserving biological null or a fitted predictor.
    expected_per_row = Fraction(k*k, n-1)
    result = {"source_rows": n,
              "heldout_row_statuses": status_counts(truth),
              "selection_status_patterns": dict(patterns),
              "consensus_and_heldout_eligible_rows": cons_rows,
              "popularity_and_heldout_eligible_rows": popular_rows,
              "common_three_way_eligible_rows": common,
              "excluded_from_common_comparison_rows": n-common,
              "uniform_nonself_chance_shared_targets_per_row": ratio(expected_per_row),
              "uniform_nonself_chance_hit_fraction": ratio(Fraction(k, n-1)),
              "chance_interpretation": "analytic uniform nonself target subset; not degree-matched biological null"}
    if not common:
        result.update({"metrics": None, "directional_descriptive_advantage": None,
                       "reason": "no common eligible rows; neither advantage nor reversal established"})
        return result
    result["metrics"] = {
        "consensus_shared_targets": c_shared,
        "popularity_shared_targets": p_shared,
        "consensus_mean_shared_targets": ratio(Fraction(c_shared, common)),
        "popularity_mean_shared_targets": ratio(Fraction(p_shared, common)),
        "consensus_hit_fraction": ratio(Fraction(c_shared, common*k)),
        "popularity_hit_fraction": ratio(Fraction(p_shared, common*k)),
        "consensus_mean_jaccard": ratio(c_jaccard/common),
        "popularity_mean_jaccard": ratio(p_jaccard/common),
        "consensus_overlap_histogram": {str(i): c_hist[i] for i in range(k+1)},
        "popularity_overlap_histogram": {str(i): p_hist[i] for i in range(k+1)},
        "paired_row_comparison": dict(paired),
        "uniform_chance_expected_shared_targets_total": ratio(common*expected_per_row)}
    result["directional_descriptive_advantage"] = {
        "consensus_more_overlap_than_popularity": c_shared > p_shared,
        "consensus_more_overlap_than_uniform_chance": c_shared > common*expected_per_row,
        "not_inferential_significance_or_model_promotion": True}
    return result


def evaluate_pilot(matrix_loader, *, k=K):
    # The callback is called for S001-S003 before fit_template, and only
    # afterward for S004/S005. Retain immutable membership/digest, not
    # heldout scores, in the template. No validation-set retuning.
    train_matrices = tuple(matrix_loader(slot) for slot in TRAIN)
    template = fit_template(train_matrices, k=k)
    del train_matrices
    frozen = template_digest(template)
    results = []
    for slot in HELDOUT:
        heldout = matrix_loader(slot)
        out = evaluate(template, heldout)
        del heldout
        require(template_digest(template) == frozen, "template changed after heldout access")
        results.append({"heldout_manifest_slot": slot, **out})
    comparable_both = all(x["directional_descriptive_advantage"] is not None for x in results)
    both = (all(x["directional_descriptive_advantage"]["consensus_more_overlap_than_popularity"]
                and x["directional_descriptive_advantage"]["consensus_more_overlap_than_uniform_chance"]
                for x in results) if comparable_both else None)
    return {"template_frozen_before_heldout_access": True,
            "private_template_membership_sha256": frozen,
            "train_manifest_slots": list(TRAIN),
            "heldout_manifest_slots": list(HELDOUT),
            "top_positive_nonself_targets": k, "source_rows": template.n,
            "individual_training_row_statuses": [
                dict(zip(STATUSES, values, strict=True)) for values in template.individual_train_statuses],
            "consensus_training_row_statuses": status_counts(template.consensus),
            "global_popularity_training_baseline_row_statuses": status_counts(template.popular),
            "heldout_results": results,
            "both_heldouts_common_comparisons_available": comparable_both,
            "both_heldouts_directionally_better_than_both_controls": both,
            "empty_comparison_is_not_a_negative_result": True,
            "no_population_or_biological_generalization_claim": True}


def run(root, manifest_path, prior_report_path):
    validate_source()
    manifest = read_metadata(manifest_path, MANIFEST_BLOB, MANIFEST_SHA256)
    pins = normalized_pins(manifest)
    expected = load_prior_report(prior_report_path)
    labels = qc.labels(read_one(root, pins, ALLOWED[0]))
    require(len(labels) == N, "atlas source order")
    calls = []
    def load_matrix(slot):
        require(slot in TRAIN+HELDOUT and slot not in calls, "unapproved matrix slot")
        calls.append(slot)
        raw = read_one(root, pins, ("normalized", f"S{slot:03d}"))
        matrix = qc.matrix(raw, n=N, counts=False)
        validate_matrix(matrix, N)
        verify_prior_descriptive(matrix, expected[slot-1])
        return matrix
    result = evaluate_pilot(load_matrix)
    require(calls == list(TRAIN+HELDOUT), "matrix split/access order")
    return {"kind": "osf_human_aal_normalized_rank_affinity_holdout_v1",
            "base_commit": BASE, "source_doi": "10.17605/OSF.IO/YW5VF",
            "paper_doi": "10.1038/s41597-022-01596-9", "license": "CC BY 4.0",
            "manifest_blob": MANIFEST_BLOB, "manifest_sha256": MANIFEST_SHA256,
            "source_parser_blob": QC_BLOB, "source_parser_sha256": QC_SHA256,
            "prior_qc_report_blob": REPORT_BLOB, "prior_qc_report_sha256": REPORT_SHA256,
            "verified_normalized_matrices": 5, "verified_atlas_records_in_source_order": N,
            "verified_normalized_descriptive_qc_unchanged": True,
            "raw_count_files_opened": 0, "clinical_demographic_or_mri_files_opened": 0,
            "raw_count_semantic_qc_pass": False, "raw_count_equivalence_established": False,
            "source_matrices_renormalized_or_symmetrized": False,
            "source_meaning": "row seed-to-visited target tractography proportion rank; not axonal direction",
            "sample_scope": "first five manifest positions from one cohort, not external replication",
            "synaptic_weights_or_physiological_sign_inferred": False,
            "whole_human_brain_or_microconnectome_claim": False,
            "biological_validation_established": False, "model_promotion": False,
            **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--qc-report", type=Path, default=DEFAULT_REPORT)
    args = p.parse_args()
    try:
        result = run(args.root, args.manifest, args.qc_report)
    except Exception as exc:
        print(json.dumps({"status": "refused", "reason_type": type(exc).__name__}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
