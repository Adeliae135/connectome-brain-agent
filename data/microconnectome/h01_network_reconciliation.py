"""Offline proof of a bounded, partially available H01 selected component.

Do not acquire data, infer missing edges, or equate anatomical annotations
with physiological sign. The raw sources and relationship caches stay local.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.sparse.csgraph import connected_components

from data.microconnectome.h01_unsigned_proof import graph
from data.microconnectome.h01_soma_link_proof import load_somas
from data.microconnectome.h01_two_shard import PINS, read_sites, unique_sites
from data.microconnectome.h01_relationship_probe import (
    Reader, load_info, decode_multi, choose_pair, shard_location, locate, MAX_DECODED, MAX_CHUNK,
)
from data.microconnectome.h01_annotation_identity import decompress, decode_annotation
from data.microconnectome.h01_annotation_type_crosscheck import geometry

KEYS = ("pre_synaptic_cell", "post_synaptic_cell")
MAX_VERTICES = 32


def select_component(a, b, matched):
    if len(np.intersect1d(unique_sites(a), unique_sites(b), assume_unique=True)):
        raise ValueError("cross-shard duplicate sites")
    u = np.concatenate((a, b))
    valid = (u[:, 2] > 0) & (u[:, 3] > 0)
    ids, mat = graph(u[valid, 2], u[valid, 3])
    named = np.array([int(i) in matched and matched[int(i)][1] in {"PYRAMIDAL", "INTERNEURON"} for i in ids])
    m = mat[named, :][:, named].tocsr()
    sel = ids[named]
    part = (np.diff(m.indptr) + np.diff(m.tocsc().indptr)) > 0
    m = m[part, :][:, part].tocsr()
    sel = sel[part]
    if not len(sel):
        raise ValueError("no named connected participants")
    _, labels = connected_components(m, directed=True, connection="weak")
    chosen = np.flatnonzero(labels == int(np.argmax(np.bincount(labels))))
    if not 2 <= len(chosen) <= MAX_VERTICES:
        raise ValueError("selected component extent")
    co = m[chosen, :][:, chosen].tocoo()
    prior = {(int(i), int(j)): int(w) for i, j, w in zip(co.row, co.col, co.data, strict=True)}
    return [int(v) for v in sel[chosen]], prior


def absent_receipt(folder, key, target, configs):
    meta_path = folder / "absent-local.json"
    if meta_path.stat().st_size > 16384:
        raise ValueError("absent metadata extent")
    meta = json.loads(meta_path.read_text())
    if meta.get("key") != key or meta.get("target") != target or not isinstance(meta.get("generation"), str) or not meta["generation"].isdecimal():
        raise ValueError("absent identity/generation")
    if (folder / "index").stat().st_size != 16 or (folder / "minishard").stat().st_size > MAX_CHUNK:
        raise ValueError("absent cached extent")
    d, z = [(folder / n).read_bytes() for n in ("index", "minishard")]
    start, stop = struct.unpack("<QQ", d)
    if stop < start or stop - start != len(z):
        raise ValueError("absent minishard extent")
    _, _, end = shard_location(key, target, configs)
    if z:
        try:
            locate(decompress(z, MAX_DECODED), target, end)
        except KeyError:
            pass
        else:
            raise ValueError("index entry present despite absence claim")
    return dict(generation=meta["generation"], sizes=[len(d), len(z)], sha256=[hashlib.sha256(x).hexdigest() for x in (d, z)])


def read_relationships(vertices, pair, configs, local, previous):
    readers = Reader(local, configs, True), Reader(previous, configs, True)
    chunks, receipts, status = {}, {}, {}
    for i, target in enumerate(vertices):
        for key in KEYS:
            k = i, key
            tag = f"v{i:02d}_{key}"
            folder = local / tag
            if target in pair:
                role = "A" if target == pair[0] else "B"
                data, receipt = readers[1].get(key, target, role + "_" + key)
                chunks[k], status[k], receipts[k] = decode_multi(data), "present", receipt
            elif (folder / "meta-local.json").exists():
                if (folder / "absent-local.json").exists():
                    raise ValueError("ambiguous cache claim")
                data, receipt = readers[0].get(key, target, tag)
                chunks[k], status[k], receipts[k] = decode_multi(data), "present", receipt
            elif (folder / "absent-local.json").exists():
                chunks[k], status[k], receipts[k] = {}, "index_entry_absent", absent_receipt(folder, key, target, configs)
            else:
                # An unavailable list never becomes empty by assumption.
                status[k] = "unavailable"
    return chunks, status, receipts, readers


def compare_relationships(vertices, prior, chunks, status):
    known, unknown, seen = {}, set(), set()
    for i in range(len(vertices)):
        for j in range(len(vertices)):
            k = i, j
            if (i, KEYS[0]) not in chunks or (j, KEYS[1]) not in chunks:
                unknown.add(k)
                continue
            left, right = chunks[i, KEYS[0]], chunks[j, KEYS[1]]
            common = left.keys() & right.keys()
            for aid in common:
                if left[aid] != right[aid] or aid in seen:
                    raise ValueError("inconsistent/ambiguous annotation identity")
                seen.add(aid)
            if common:
                known[k] = len(common)
    result = dict(selected_segments=len(vertices), relationship_coverage=dict(Counter(status.values())),
                  observable_ordered_pairs=len(vertices)**2-len(unknown), unavailable_ordered_pairs=len(unknown),
                  observed_positive_directed_pairs=len(known), observed_annotation_ids=len(seen), prior_directed_pairs=len(prior),
                  prior_pairs_recovered=sum(k in known for k in prior), prior_pairs_unavailable=sum(k in unknown for k in prior),
                  prior_pairs_not_recovered_despite_available_index=sum(k not in known and k not in unknown for k in prior),
                  self_pairs=sum(i == j for i,j in known))
    return known, unknown, result


def compare_geometry(rows, prior, chunks, known, unknown):
    if Counter((i, j) for i, j, _, _ in rows) != Counter(prior):
        raise ValueError("selected raw rows disagree with prior graph")
    reverse = defaultdict(list)
    for key, chunk in chunks.items():
        for aid, (geo, code) in chunk.items():
            reverse[geo].append((key, aid, code))
    classes, missing, types = Counter(), Counter(), Counter()
    unique = Counter(g for i,j,g,c in rows)
    for i,j,g,c in rows:
        k = i,j
        matches = reverse.get(g, [])
        pre = {aid: code for (node, key), aid, code in matches if node == i and key == KEYS[0]}
        post = {aid: code for (node, key), aid, code in matches if node == j and key == KEYS[1]}
        shared = pre.keys() & post.keys()
        if g is None: category = "raw_geometry_missing"
        elif unique[g] > 1: category = "raw_geometry_ambiguous"
        elif len(shared) == 1:
            category = "both_expected_indexes_exact_unique"
            aid = next(iter(shared))
            if pre[aid] != post[aid]: raise ValueError("geometry code conflict")
            types[f"{c}->{pre[aid]}"] += 1
        elif len(shared) > 1: category = "both_expected_indexes_ambiguous"
        elif k in unknown: category = "expected_index_unavailable"
        elif pre and post: category = "geometry_both_expected_different_ids"
        elif pre: category = "geometry_only_expected_pre"
        elif post: category = "geometry_only_expected_post"
        elif matches: category = "geometry_other_selected_relationship_only"
        else: category = "geometry_not_in_available_selected_indexes"
        classes[category] += 1
        if k not in known and k not in unknown:
            missing[category] += 1
    return dict(raw_rows=len(rows), raw_directed_pairs=len(prior), all_raw_geometry_results=dict(classes),
                unrecovered_observable_pair_raw_rows=dict(missing), unique_exact_code_comparisons=dict(types))


def extract_rows(paths, vertices):
    from fastavro import reader
    slots = {v:i for i,v in enumerate(vertices)}
    rows = []
    for path, pin in zip(paths, PINS, strict=True):
        if path.stat().st_size != pin["size"]:
            raise ValueError("raw extent")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]:
                raise ValueError("raw hash")
        n = 0
        with path.open("rb") as f:
            for row in reader(f):
                n += 1
                pre, post = row.get("pre_synaptic_site") or {}, row.get("post_synaptic_partner") or {}
                i,j = slots.get(pre.get("neuron_id")), slots.get(post.get("neuron_id"))
                if i is not None and j is not None:
                    rows.append((i,j,geometry(row),row.get("type")))
        if n != pin["records"]:
            raise ValueError("raw rows")
    return rows


def run(paths, somas, info, local, previous):
    a,_ = read_sites(paths[0], PINS[0]); b,_ = read_sites(paths[1], PINS[1])
    matched,_ = load_somas(somas)
    vertices,prior = select_component(a,b,matched)
    pair,_,size,_ = choose_pair(a,b,matched)
    if size != len(vertices) or not set(pair) <= set(vertices):
        raise ValueError("pair component mismatch")
    configs = load_info(info)
    chunks,status,receipts,readers = read_relationships(vertices,pair,configs,local,previous)
    known,unknown,counts = compare_relationships(vertices,prior,chunks,status)
    geometry_counts = compare_geometry(extract_rows(paths,vertices),prior,chunks,known,unknown)
    # The previously independently verified pair is rechecked, not generalized to other pairs.
    i,j = map(vertices.index,pair)
    common = sorted(chunks[i,KEYS[0]].keys() & chunks[j,KEYS[1]].keys())
    checks = []
    for index,aid in enumerate(common):
        payload,receipt = readers[1].get("by_id",aid,f"byid_A_B_{index}")
        geo,code,relations = decode_annotation(payload)
        if (geo,code) != chunks[i,KEYS[0]][aid] or relations != [(pair[0],),(pair[1],)]:
            raise ValueError("independent pair identity")
        checks.append(receipt)
    validated = [dict(vertex_slot=i,relationship=key,status=status[i,key],source=receipts.get((i,key))) for i,key in sorted(status)]
    return dict(kind="h01_partial_network_reconciliation_v1", source_pins=PINS, relationship=counts,
                geometry=geometry_counts, relation_receipts=validated, independent_pair_by_id_receipts=checks,
                independent_pair_by_id_count=len(checks), complete_network=False, physiological_sign_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","somas","info","local","previous","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError("refuse overwrite")
    result=run((a.first,a.second),a.somas,a.info,a.local,a.previous)
    with a.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2); f.write("\n")

if __name__ == "__main__": main()
