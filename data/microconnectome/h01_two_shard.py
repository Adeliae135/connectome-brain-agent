"""Conservative two-shard H01 structural union; no physiological sign.

Only source-pinned Avro and soma table records are used. Source site-pair
identities must be unique within and between shards before concatenation;
missing segregation endpoints remain missing. Never publish raw identities.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from data.microconnectome.h01_unsigned_proof import graph, SOURCE_SHA, SIZE, RECORDS, GENERATION, SOURCE_URL
from data.microconnectome.h01_soma_link_proof import load_somas, SOMA_SHA

SECOND_SHA = "76c9edfbd4e34ed6fad206173ee2238586ebc404fedea68a5967b30ed44d716d"
SECOND_SIZE = 197434059
SECOND_RECORDS = 998694
SECOND_GENERATION = "1691593311327289"
SECOND_URL = "https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/exported/export000000000001?generation=" + SECOND_GENERATION
PINS = (
    dict(sha256=SOURCE_SHA, size=SIZE, records=RECORDS, generation=GENERATION, url=SOURCE_URL),
    dict(sha256=SECOND_SHA, size=SECOND_SIZE, records=SECOND_RECORDS, generation=SECOND_GENERATION, url=SECOND_URL),
)


def read_sites(path, pin):
    from fastavro import reader
    if path.stat().st_size != pin["size"]:
        raise ValueError("source size mismatch")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError("source hash mismatch")
    a = np.empty((pin["records"], 4), dtype=np.int64)
    n = pre_missing = post_missing = both_missing = 0
    with path.open("rb") as f:
        for record in reader(f):
            if n >= len(a):
                raise ValueError("source extent exceeded")
            pre = record.get("pre_synaptic_site") or {}
            post = record.get("post_synaptic_partner") or {}
            site = (pre.get("id"), post.get("id"))
            if any(type(x) is not int or not 0 < x < 2**63 for x in site):
                raise ValueError("invalid or missing synaptic site ID")
            endpoints = (pre.get("neuron_id"), post.get("neuron_id"))
            if any(x is not None and (type(x) is not int or not 0 < x < 2**63) for x in endpoints):
                raise ValueError("invalid segmentation endpoint")
            pre_missing += endpoints[0] is None
            post_missing += endpoints[1] is None
            both_missing += endpoints[0] is None and endpoints[1] is None
            a[n] = (*site, *(x if x is not None else 0 for x in endpoints))
            n += 1
    if n != len(a):
        raise ValueError("source extent mismatch")
    return a, dict(records=n, missing_pre=pre_missing, missing_post=post_missing, both_missing=both_missing)


def unique_sites(a):
    if not isinstance(a, np.ndarray) or a.dtype != np.int64 or a.ndim != 2 or a.shape[1] != 4 or not len(a):
        raise ValueError("invalid site array")
    if np.any(a[:, :2] <= 0) or np.any(a[:, 2:] < 0):
        raise ValueError("invalid site or endpoint")
    pairs = np.ascontiguousarray(a[:, :2]).view(np.dtype([("pre", "<i8"), ("post", "<i8")])).ravel()
    unique = np.unique(pairs)
    if len(unique) != len(pairs):
        raise ValueError("duplicate synaptic site pair within shard")
    return unique


def summary(a, matched):
    valid = (a[:, 2] > 0) & (a[:, 3] > 0)
    ids, mat = graph(a[valid, 2], a[valid, 3])
    named = np.array([int(i) in matched and matched[int(i)][1] in {"PYRAMIDAL", "INTERNEURON"} for i in ids])
    sub = mat[named, :][:, named].tocsr()
    chosen = ids[named]
    participating = (np.diff(sub.indptr) + np.diff(sub.tocsc().indptr)) > 0
    sub = sub[participating, :][:, participating].tocsr()
    chosen = chosen[participating]
    if len(chosen):
        w, wl = connected_components(sub, directed=True, connection="weak")
        s, sl = connected_components(sub, directed=True, connection="strong")
        largest_weak = int(np.bincount(wl).max())
        largest_strong = int(np.bincount(sl).max())
        max_out = int(np.diff(sub.indptr).max())
    else:
        w = s = largest_weak = largest_strong = max_out = 0
    return dict(
        segment_vertices=len(ids), directed_pairs=int(mat.nnz), synapse_multiplicity=int(mat.sum()),
        valid_endpoint_annotations=int(valid.sum()), named_linked=int(named.sum()),
        named_participating=len(chosen), named_directed_pairs=int(sub.nnz),
        named_multiplicity=int(sub.sum()),
        named_source_types=dict(Counter(matched[int(i)][1] for i in chosen)),
        named_weak_components=int(w), named_largest_weak=largest_weak,
        named_strong_components=int(s), named_largest_strong=largest_strong,
        named_reciprocal_directed_pairs=int(sub.sign().multiply(sub.T.sign()).nnz),
        named_max_outdegree=max_out,
    )


def analyze(a, b, matched):
    x, y = unique_sites(a), unique_sites(b)
    overlap = np.intersect1d(x, y, assume_unique=True)
    if len(overlap):
        raise ValueError("cross-shard synaptic site-pair overlap: no union")
    first, second = summary(a, matched), summary(b, matched)
    merged = summary(np.concatenate((a, b)), matched)
    if merged["valid_endpoint_annotations"] != first["valid_endpoint_annotations"] + second["valid_endpoint_annotations"]:
        raise ValueError("union endpoint count mismatch")
    return dict(first=first, second=second, union=merged, site_pair_overlap=0,
                unique_site_pairs=int(len(x) + len(y)),
                overlapping_directed_segment_pairs=(first["directed_pairs"] + second["directed_pairs"] - merged["directed_pairs"]),
                overlapping_named_directed_pairs=(first["named_directed_pairs"] + second["named_directed_pairs"] - merged["named_directed_pairs"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--somas", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("refuse overwrite")
    a, ma = read_sites(args.first, PINS[0])
    b, mb = read_sites(args.second, PINS[1])
    matched, _ = load_somas(args.somas)
    result = dict(kind="h01_two_shard_structure_v1", source_pins=PINS, soma_sha256=SOMA_SHA,
                  annotations=[ma, mb], evidence=analyze(a, b, matched),
                  physiological_sign_qualified=False, complete_connectome=False)
    with args.output.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
