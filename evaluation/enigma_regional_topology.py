"""Descriptive topology of a bounded, bilateral regional support graph.

This module takes binary support, not connection strengths. It neither fetches
data nor calibrates a threshold. Public entry point: summarize_support.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from statistics import median


_BLOCKS = ("LC", "RC", "LS", "RS")


def _partitions(labels, c, s):
    n = 2 * (c + s)
    if type(labels) not in (tuple, list) or len(labels) != n:
        raise ValueError("expected one ordered label per region")
    if any(type(x) is not str or not 1 <= len(x) <= 128 for x in labels):
        raise ValueError("invalid label")
    if len(set(labels)) != n:
        raise ValueError("duplicate label")
    groups = (range(c), range(c, 2*c), range(2*c, 2*c+s), range(2*c+s, n))
    for left, right, prefix in ((groups[0], groups[1], "_"), (groups[2], groups[3], "")):
        for i, j in zip(left, right):
            a, b = labels[i], labels[j]
            if not (a.startswith("L"+prefix) and b.startswith("R"+prefix)
                    and a[1:] == b[1:] and a[1+len(prefix):]):
                raise ValueError("misordered or mismatched homolog labels")
            if not prefix and a.startswith("L_"):
                raise ValueError("unexpected cortical label in subcortical block")
    return groups


def _summary(v):
    return {"vertices": len(v), "sum": sum(v), "min": min(v), "max": max(v),
            "mean": sum(v)/len(v), "median": median(v),
            "histogram": {str(k): x for k, x in sorted(Counter(v).items())}}


def _structure(graph, groups, pairs):
    n = len(graph)
    block = {i: k for k, vertices in enumerate(groups) for i in vertices}
    counts = Counter()
    hemisphere = {"within": 0, "between": 0}
    tissue = {"cortex_cortex": 0, "cortex_subcortex": 0, "subcortex_subcortex": 0}
    for i, j in pairs:
        if graph[i][j]:
            a, b = block[i], block[j]  # Groups are ordered as disjoint slices.
            counts[a, b] += 1
            hemisphere["within" if a % 2 == b % 2 else "between"] += 1
            key = "cortex_cortex" if b < 2 else "subcortex_subcortex" if a >= 2 else "cortex_subcortex"
            tissue[key] += 1
    table = []
    for a, b in combinations_with_replacement(range(4), 2):
        na, nb = len(groups[a]), len(groups[b])
        capacity = na*(na-1)//2 if a == b else na*nb
        if counts[a, b] > capacity:
            raise ArithmeticError("block exceeds capacity")
        table.append({"blocks": [_BLOCKS[a], _BLOCKS[b]], "positive_pairs": counts[a, b],
                      "possible_pairs": capacity})
    degree = [sum(row) for row in graph]
    unseen = set(range(n))
    sizes = []
    while unseen:
        work = [unseen.pop()]
        size = 0
        while work:
            i = work.pop()
            size += 1
            new = [j for j in unseen if graph[i][j]]
            unseen.difference_update(new)
            work.extend(new)
        sizes.append(size)
    e = sum(counts.values())
    if not (sum(degree) == 2*e and sum(hemisphere.values()) == sum(tissue.values()) == e
            and sum(t["possible_pairs"] for t in table) == len(pairs)
            and sum(sizes) == n and sizes.count(1) == degree.count(0)):
        raise ArithmeticError("graph totals do not conserve")
    return {"vertices": n, "undirected_positive_pairs": e, "possible_nonself_pairs": len(pairs),
            "block_edges": table, "hemisphere_edges": hemisphere, "tissue_edges": tissue,
            "components": {"count": len(sizes), "sizes": sorted(sizes, reverse=True),
                           "isolated_vertices": sizes.count(1)},
            "degree_all": _summary(degree),
            "degree_by_partition": {
                name: _summary([degree[i] for i in group]) for name, group in zip(_BLOCKS, groups)
            }}


def _orbits(graph, groups, pairs, edge_count, cs, ss):
    n = len(graph)
    partner = [None] * n
    for left, right, shift in ((groups[0], groups[1], cs), (groups[2], groups[3], ss)):
        for k, i in enumerate(left):
            j = right[(k + shift) % len(right)]
            partner[i], partner[j] = j, i
    if not all(j != i and partner[j] == i for i, j in enumerate(partner)):
        raise ArithmeticError("not a fixed-vertex-free involution")
    positive = zero = discord = fixed = fixed_positive = 0
    for i, j in pairs:
        mi, mj = sorted((partner[i], partner[j]))
        if (i, j) == (mi, mj):
            fixed += 1
            fixed_positive += graph[i][j]
        elif (i, j) < (mi, mj):
            a, b = graph[i][j], graph[mi][mj]
            if a and b:
                positive += 1
            elif not a and not b:
                zero += 1
            else:
                discord += 1
    total = positive + zero + discord
    if not (fixed == n//2 and 2*total + fixed == len(pairs)
            and 2*positive + discord + fixed_positive == edge_count):
        raise ArithmeticError("mirror orbit totals do not conserve")
    union = positive + discord
    return {"nontrivial_orbits": total, "both_positive": positive, "both_zero": zero,
            "discordant": discord, "fixed_mirrored_pairs_excluded": fixed,
            "excluded_fixed_positive_pairs": fixed_positive,
            "support_jaccard_fraction": [positive, union] if union else None,
            "support_jaccard": positive/union if union else None,
            "agreement_fraction": [positive+zero, total], "agreement": (positive+zero)/total}


def _compare(observed, controls, key):
    def value(record):
        x = record[key]
        return Fraction(*x) if key.endswith("_fraction") and x is not None else x

    ref = value(observed)
    vals = [x for r in controls if (x := value(r)) is not None]
    comparable = ref is not None and bool(vals)
    return {"defined": len(vals), "undefined": len(controls)-len(vals),
            "min": float(min(vals)) if vals else None, "max": float(max(vals)) if vals else None,
            "median": float(median(vals)) if vals else None,
            "strictly_below_observed": sum(x < ref for x in vals) if comparable else None,
            "equal_observed": sum(x == ref for x in vals) if comparable else None,
            "strictly_above_observed": sum(x > ref for x in vals) if comparable else None}


def summarize_support(graph, labels, cortical_pairs, subcortical_pairs):
    """Count support and compare contralateral pairing with all cyclic controls.

    Input order is left cortex, right cortex, left subcortex, right subcortex.
    Corresponding L_/R_ cortical and L/R subcortical suffixes must match exactly.
    The graph is a square list/tuple of boolean rows, symmetric with no loops.
    Both pair counts must be positive integers (bounded by 34 and 7).
    No individual labels, pair indices or edge values are returned.
    """
    c, s = cortical_pairs, subcortical_pairs
    if type(c) is not int or type(s) is not int or not (1 <= c <= 34 and 1 <= s <= 7):
        raise ValueError("pair counts outside supported range")
    n = 2 * (c + s)
    groups = _partitions(labels, c, s)
    if (type(graph) not in (list, tuple) or len(graph) != n
            or any(type(r) not in (list, tuple) or len(r) != n for r in graph)):
        raise ValueError("support must be a square matrix of the expected size")
    if any(type(x) is not bool for r in graph for x in r):
        raise ValueError("support must contain booleans, not transformed strengths")
    pairs = tuple(combinations(range(n), 2))
    if any(graph[i][i] for i in range(n)) or any(graph[i][j] != graph[j][i] for i, j in pairs):
        raise ValueError("support must be symmetric and loop-free")
    structure = _structure(graph, groups, pairs)
    edges = structure["undirected_positive_pairs"]
    observed = _orbits(graph, groups, pairs, edges, 0, 0)
    controls = [_orbits(graph, groups, pairs, edges, cs, ss)
                for cs, ss in product(range(c), range(s)) if (cs, ss) != (0, 0)]
    if len(controls) != c*s-1:
        raise ArithmeticError("missing controls")
    keys = ("both_positive", "both_zero", "discordant", "excluded_fixed_positive_pairs",
            "support_jaccard_fraction", "agreement_fraction")
    comparison = ("All nonidentity cortical/subcortical cyclic shifts; preserved hemisphere and broad "
                  "tissue partition, no statistical independence or inferential p-value. Each alternative "
                  f"has its own {c+s} fixed-pair exclusions.")
    return {"structural": structure, "exact_label_mirror": observed,
            "cyclic_shift_controls": {"enumerated": len(controls), "comparison": comparison,
                                      "summaries": {k: _compare(observed, controls, k) for k in keys}},
            "pairing_metadata": {"left_cortex_to_right_cortex": c,
                                 "left_subcortex_to_right_subcortex": s, "homolog_suffixes_exact": True}}
