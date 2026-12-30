"""Combinatorial bounds, not estimated human neuronal reciprocity.

Inputs are counts of distinct non-self directions, never annotation records.
No edge identities are reconstructed. Run with python -m to print both folds.
"""
from __future__ import annotations

from pathlib import Path


# This exact report has no self-pair in either fold. Its participants are the
# endpoints of the within-fold edges, not all somas or cross-fold endpoints.
_LAYER_PIN = (
    "data/empirical/h01/h01_disjoint_soma_layer_summary.json",
    "5d1dcc13e5a7cf2f7da05485766662bb9503e5d5",
    "6591fd38b9816df2612539adb3d366af3d914642be2fa090500c1677e0ec20ae",
)


def _count(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer count")
    return x


def matrix_bounds(segments, directions):
    """Bounds for unordered, reciprocated dyads using layer-bin counts alone.

    Assumes a simple, loop-free directed graph. Bounds are sharp if bin counts
    and per-layer capacities are the *only* constraints. Segment degree,
    actual endpoint identity and tissue sampling are not inferred.
    """
    n = tuple(_count(v) for v in segments)
    m = tuple(tuple(_count(v) for v in row) for row in directions)
    if not n or len(m) != len(n) or any(len(row) != len(n) for row in m):
        raise ValueError("expected one square matrix matching the segment axis")
    lower = upper = 0
    for i, count in enumerate(n):
        for j in range(i, len(n)):
            if i == j:
                capacity = count * (count - 1) // 2
                d = m[i][i]
                if d > 2 * capacity:
                    raise ValueError("too many within-layer non-self directions")
                lower += max(0, d - capacity)
                upper += d // 2
            else:
                capacity = count * n[j]
                a, b = m[i][j], m[j][i]
                if max(a, b) > capacity:
                    raise ValueError("too many cross-layer distinct directions")
                lower += max(0, a + b - capacity)
                upper += min(a, b)
    return lower, upper


def endpoint_caps(known, unknown, both, pre_only, post_only, neither):
    """Upper bounds for reciprocated observed dyads (all, both-labelled).

    Every counted participant must occur in a counted within-fold direction.
    All counts are numbers of participants or of distinct directions.
    """
    known, unknown, both, pre_only, post_only, neither = map(
        _count, (known, unknown, both, pre_only, post_only, neither)
    )
    single = pre_only + post_only
    total = both + single + neither
    if (both > known * (known - 1) or neither > unknown * (unknown - 1)
            or max(pre_only, post_only) > known * unknown):
        raise ValueError("edge count exceeds possible distinct directions")
    if known > 2 * both + single or unknown > 2 * neither + single:
        raise ValueError("more incident vertices than endpoint positions")
    all_cap = min(total // 2, total - (known + unknown + 1) // 2)
    need = max(0, known - single)
    both_cap = min(both // 2, both - (need + 1) // 2, all_cap)
    return all_cap, both_cap


def audit(repo_root):
    """Read the existing hash-verified quotient; never acquire raw data."""
    from data.microconnectome import h01_laminar_quotient as q

    if _LAYER_PIN not in q.PINS:
        raise ValueError("recheck self-pair and participating-vertex semantics")
    folds, _ = q.build_verified(Path(repo_root))
    result = {}
    for f in folds:
        cov = {label: dirs for label, dirs, _ in f.layer_coverage}
        both = cov["both_known"]
        fine = matrix_bounds(f.fine_segments, f.fine_directions)
        coarse = matrix_bounds(f.coarse_segments, f.coarse_directions)
        if not coarse[0] <= fine[0] <= fine[1] <= coarse[1]:
            raise ValueError("a coarser axis cannot tighten matrix-only bounds")
        all_cap, both_cap = endpoint_caps(
            sum(f.fine_segments), f.unassigned_layer_segments, both,
            cov["pre_only_known"], cov["post_only_known"], cov["neither_known"],
        )
        upper = min(fine[1], both_cap)
        if fine[0] > upper:
            raise ValueError("endpoint and matrix constraints are incompatible")
        result[f.fold] = {
            "both_layer_known_directions": both,
            "other_layer_coverage_directions": f.total_directions - both,
            "matrix_only_fine": fine,
            "matrix_only_coarse": coarse,
            "all_observed_dyads_reciprocated_at_most": all_cap,
            "both_layer_known_reciprocated_dyads": (fine[0], upper),
        }
    return result


if __name__ == "__main__":
    import json
    print(json.dumps(audit(Path(__file__).resolve().parents[2]), indent=2))
