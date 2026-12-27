"""Fish1 TEN same-archive structural pair-list/size-row cross-check.

No online service, archive extraction, notebook execution, mapping join or
physiology claim. Positive observations and row-multiplicity only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

if __package__ in (None, ""):
    import fish1_static_qc as qc
else:
    from . import fish1_static_qc as qc

BASE_COMMIT = "db4d135bd84abddfa68185472618a34664239cf5"
QC_SOURCE_SHA256 = "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421"
QC_SOURCE_BLOB = "ff36f144397c5ea3ae4878fd1d4b25e945af3a68"
DOC_PINS = {
    "TEN_analysis/README.txt": (522, "f3a33500569aed5bdf8236ca291eb2750b4c81ef3cb5808f904c8197576c5043"),
    "TEN_analysis/TENanalysisScript_colab.ipynb": (
        53561, "1a3dfae41ea0344e16aabf9b4df4966405a47d3f5a17dfaa4f1605d8ee3351dd"),
}
OUT = "TEN_analysis/outgoing_synapses.csv"
SIZE = "TEN_analysis/synapse_sizes.csv"
MAX_TOTAL_LIST_ENTRIES = 1_000_000


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _keys(counts, names):
    for name in names.split():
        counts.setdefault(name, 0)
    return dict(counts)


def outgoing_pairs(rows):
    """Only complete, subset-consistent rows; no duplicate-query merging."""
    c = Counter()
    seen, eligible = set(), set()
    pairs = Counter()
    for row in rows:
        c["rows"] += 1
        try:
            query = qc.exact_id(row["query_neuron"])
        except qc.Refusal:
            c["invalid_query_rows"] += 1
            continue
        if query in seen:
            raise qc.Refusal("duplicate outgoing query identity; no implicit merge")
        seen.add(query)
        syn = qc.numpy_int_sequence(row["outgoing_synapses"])
        soma = qc.numpy_int_sequence(row["outgoing_with_soma"])
        if "truncated" in (syn.status, soma.status):
            c["truncated_rows"] += 1
            continue
        if "malformed" in (syn.status, soma.status):
            c["malformed_rows"] += 1
            continue
        if syn.status == "complete":
            c["complete_synapse_list_entries"] += len(syn.values)
        if soma.status == "complete":
            c["complete_soma_list_entries"] += len(soma.values)
        if c["complete_synapse_list_entries"] + c["complete_soma_list_entries"] > MAX_TOTAL_LIST_ENTRIES:
            raise qc.Refusal("TEN total list entry cap")
        if "missing" in (syn.status, soma.status):
            c["missing_rows"] += 1
            continue
        if Counter(soma.values) - Counter(syn.values):
            c["non_subset_rows"] += 1
            continue
        eligible.add(query)
        c["eligible_rows"] += 1
        c["eligible_explicit_empty_soma_rows"] += not soma.values
        c["eligible_soma_entries"] += len(soma.values)
        pairs.update((query, post) for post in soma.values)
    c["unique_valid_queries"] = len(seen)
    c["positive_pairs"] = len(pairs)
    c["self_pairs"] = sum(i == j for i, j in pairs)
    c["self_entries"] = sum(n for (i, j), n in pairs.items() if i == j)
    c["positive_sources"] = len({i for i, _ in pairs})
    c["positive_targets"] = len({j for _, j in pairs})
    c = _keys(c, "invalid_query_rows truncated_rows malformed_rows missing_rows non_subset_rows "
                "eligible_rows eligible_explicit_empty_soma_rows eligible_soma_entries "
                "complete_synapse_list_entries complete_soma_list_entries")
    if c["rows"] != sum(c[k] for k in ("invalid_query_rows", "truncated_rows",
            "malformed_rows", "missing_rows", "non_subset_rows", "eligible_rows")):
        raise qc.Refusal("outgoing row accounting invariant")
    if c["eligible_soma_entries"] != sum(pairs.values()):
        raise qc.Refusal("outgoing multiplicity accounting invariant")
    return pairs, eligible, c


def _identity(value):
    try:
        return qc.exact_id(value)
    except qc.Refusal:
        return None


def size_pairs(rows):
    """Keep row multiplicity, not a fabricated unique contact identity."""
    c = Counter()
    pairs = Counter()
    for row in rows:
        c["rows"] += 1
        i, j = _identity(row["pre_neuron_id"]), _identity(row["post_id"])
        valid_dim = True
        try:
            dims = [float(row[k]) for k in ("bbx", "bby", "bbz")]
            valid_dim = all(math.isfinite(x) and x >= 0 for x in dims)
        except (ValueError, OverflowError):
            valid_dim = False
        c["invalid_dimension_rows"] += not valid_dim
        c["invalid_pre_rows"] += i is None
        c["invalid_post_rows"] += j is None
        c["invalid_endpoint_rows"] += i is None or j is None
        c["invalid_both_endpoint_rows"] += i is None and j is None
        if i is None or j is None or not valid_dim:
            c["excluded_rows"] += 1
            continue
        c["valid_rows"] += 1
        pairs[i, j] += 1
    c = _keys(c, "invalid_dimension_rows invalid_pre_rows invalid_post_rows "
                "invalid_endpoint_rows invalid_both_endpoint_rows excluded_rows valid_rows")
    c["positive_pairs"] = len(pairs)
    c["self_pairs"] = sum(i == j for i, j in pairs)
    c["self_rows"] = sum(n for (i, j), n in pairs.items() if i == j)
    c["positive_sources"] = len({i for i, _ in pairs})
    c["positive_targets"] = len({j for _, j in pairs})
    if c["rows"] != c["excluded_rows"] + c["valid_rows"] or c["valid_rows"] != sum(pairs.values()):
        raise qc.Refusal("size row accounting invariant")
    return pairs, c


def compare_positive(out, sizes):
    both = out.keys() & sizes.keys()
    out_only = out.keys() - sizes.keys()
    size_only = sizes.keys() - out.keys()
    eq = sum(out[p] == sizes[p] for p in both)
    more_out = sum(out[p] > sizes[p] for p in both)
    more_size = sum(out[p] < sizes[p] for p in both)
    result = {
        "outgoing_positive_pairs": len(out),
        "size_positive_pairs": len(sizes),
        "both_positive_pairs": len(both),
        "outgoing_only_positive_pairs": len(out_only),
        "size_only_positive_pairs": len(size_only),
        "both_positive_equal_multiplicity_pairs": eq,
        "both_positive_larger_outgoing_multiplicity_pairs": more_out,
        "both_positive_larger_size_multiplicity_pairs": more_size,
        "outgoing_entries_both_positive": sum(out[p] for p in both),
        "size_rows_both_positive": sum(sizes[p] for p in both),
        "outgoing_only_entries": sum(out[p] for p in out_only),
        "size_only_rows": sum(sizes[p] for p in size_only),
        "outgoing_total_entries": sum(out.values()),
        "size_total_rows": sum(sizes.values()),
        "outgoing_all_positive_pairs_size_supported": None if not out else len(both) == len(out),
        "outgoing_all_positive_pairs_equal_row_multiplicity": None if not out else eq == len(out),
    }
    if (eq + more_out + more_size != len(both)
        or len(both) + len(out_only) != len(out)
        or len(both) + len(size_only) != len(sizes)
        or result["outgoing_entries_both_positive"] + result["outgoing_only_entries"] != sum(out.values())
        or result["size_rows_both_positive"] + result["size_only_rows"] != sum(sizes.values())):
        raise qc.Refusal("pair comparison invariant")
    return result


def controls(out, sized, eligible, targets):
    # Transposition is NOT a known absent anatomical edge. Restrict direction
    # comparison to nonself edges where either origin is in the eligible query
    # set, and count real bidirectional observations explicitly.
    comparable = {p for p in out if p[0] != p[1] and p[1] in eligible}
    direct = {p for p in comparable if p in sized}
    reverse = {p for p in comparable if (p[1], p[0]) in sized}
    direction = {
        "comparable_nonself_outgoing_pairs": len(comparable),
        "direct_size_supported_pairs": len(direct),
        "reversed_size_supported_pairs": len(reverse),
        "both_directions_size_supported_pairs": len(direct & reverse),
        "direct_only_supported_pairs": len(direct - reverse),
        "reversed_only_supported_pairs": len(reverse - direct),
        "neither_supported_pairs": len(comparable - direct - reverse),
    }

    # Fixed cyclic relabeling over sorted observed target IDs. This is a
    # deterministic decoy, not a statistical null or an anatomical absence.
    ordered = sorted(targets)
    if len(ordered) < 2:
        return {
            "reversal": direction,
            "cyclic_target_decoy": {"status": "insufficient_observed_targets"},
        }
    remap = dict(zip(ordered, ordered[1:] + ordered[:1]))
    decoy = Counter({(i, remap[j]): n for (i, j), n in out.items()})
    if (len(decoy) != len(out) or sum(decoy.values()) != sum(out.values())
        or any(k == v for k, v in remap.items())):
        raise qc.Refusal("cyclic target decoy conservation invariant")
    return {
        "reversal": direction,
        "cyclic_target_decoy": {
            "status": "computed",
            "observed_target_ids": len(ordered),
            "fixed_points": 0,
            "original_supported_pairs": len(out.keys() & sized.keys()),
            "decoy_supported_pairs": len(decoy.keys() & sized.keys()),
            "same_pair_cardinality": len(decoy) == len(out),
            "same_row_multiplicity_total": sum(decoy.values()) == sum(out.values()),
            "original_self_pairs": sum(i == j for i, j in out),
            "decoy_self_pairs": sum(i == j for i, j in decoy),
        },
    }


def analyze(out_rows, size_rows):
    out, eligible, oc = outgoing_pairs(out_rows)
    sizes, sc = size_pairs(size_rows)
    scoped = Counter({p: n for p, n in sizes.items() if p[0] in eligible})
    targets = {j for _, j in out}
    narrow = Counter({p: n for p, n in scoped.items() if p[1] in targets})
    return {
        "outgoing": oc,
        "sizes": sc,
        "eligible_query_source_scope": compare_positive(out, scoped),
        "eligible_query_and_observed_target_scope": compare_positive(out, narrow),
        "size_rows_excluded_source_not_eligible": sum(sizes.values()) - sum(scoped.values()),
        "eligible_source_size_rows_excluded_target_not_observed": sum(scoped.values()) - sum(narrow.values()),
        "controls": controls(out, scoped, eligible, targets),
    }


def run(archive: Path):
    helper = Path(qc.__file__).read_bytes()
    if sha(helper) != QC_SOURCE_SHA256:
        raise qc.Refusal("TEN QC helper source pin mismatch")
    raw = qc.read_pinned(archive, "TEN")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = qc.safe_zip(zf)
        docs = {}
        for name, (length, digest) in DOC_PINS.items():
            data = zf.read(qc.resolve_member(members, name))
            if len(data) != length or sha(data) != digest:
                raise qc.Refusal("author documentation member pin mismatch")
            docs[name] = {"size": length, "sha256": digest}
        o = qc.resolve_member(members, OUT)
        s = qc.resolve_member(members, SIZE)
        # Bind exact member bytes as well as the verified outer archive.
        csv_hashes = {n: {"size": zf.getinfo(n).file_size, "sha256": sha(zf.read(n))}
                      for n in (o, s)}
        result = analyze(
            qc.csv_rows(zf, o, ("query_neuron", "outgoing_synapses", "outgoing_with_soma")),
            qc.csv_rows(zf, s, ("pre_neuron_id", "post_id", "bbx", "bby", "bbz")))
    return {
        "schema_version": 1,
        "status": "same_archive_positive_pair_crosscheck_completed",
        "base_commit": BASE_COMMIT,
        "qc_source": {"git_blob": QC_SOURCE_BLOB, "sha256": QC_SOURCE_SHA256},
        "archive": qc.PINS["TEN"],
        "archive_members": csv_hashes,
        "author_documentation_members": docs,
        "source": qc.SOURCE,
        "policy": qc.POLICY,
        "paper": qc.PAPER,
        "scope": "Same TEN archive; exact directed ID pairs and row multiplicities only. Not independent replications or unique identified synapses.",
        "negative_control_limit": "Reversal may be observed and cyclic relabeling is a deterministic decoy, not proof of absent anatomy or a statistical null.",
        "observability_limit": "Unmatched pairs, missing rows and unobserved targets are not anatomical negatives. No common materialization version established.",
        "functional_integration_ready": False,
        "biological_validation": "not_established",
        "model_promotion": False,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ten", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.ten)
    except (qc.Refusal, OSError, zipfile.BadZipFile) as exc:
        parser.exit(2, "Fish1 TEN cross-check refused: " + str(exc) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
