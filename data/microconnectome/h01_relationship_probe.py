"""Source-pinned H01 targeted relationship-list and by-ID identity proof.

Select a directed pair from the two pinned public Avro shards, retrieve only
four bounded relation chunks and up to six by-ID annotations, or replay their
cached bytes offline. The represented segment IDs are not complete cells.
No raw annotations or segment IDs appear in public aggregate output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.sparse.csgraph import connected_components

from data.microconnectome.h01_unsigned_proof import graph
from data.microconnectome.h01_soma_link_proof import load_somas
from data.microconnectome.h01_two_shard import PINS, read_sites, unique_sites
from data.microconnectome.h01_annotation_identity import fetch_range, decompress, decode_annotation

BASE = "https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/precomputed/"
INFO_SHA = "3b81ffe96235db87df8c906cce615a386342fa28a8bc4d9b8ab18068d30cdd35"
TRANSFER_LIMIT = 8 * 1024**2
MAX_CHUNK = 1024**2
MAX_DECODED = 4 * 1024**2
RANGE_LIMIT = 65536
KEYS = ("pre_synaptic_cell", "post_synaptic_cell", "by_id")


def choose_pair(a, b, matched):
    if len(np.intersect1d(unique_sites(a), unique_sites(b), assume_unique=True)):
        raise ValueError("overlapping site-pair source shards")
    u = np.concatenate((a, b))
    valid = (u[:, 2] > 0) & (u[:, 3] > 0)
    ids, mat = graph(u[valid, 2], u[valid, 3])
    named = np.array([int(i) in matched and matched[int(i)][1] in {"PYRAMIDAL", "INTERNEURON"} for i in ids])
    m = mat[named, :][:, named].tocsr()
    sel = ids[named]
    part = (np.diff(m.indptr) + np.diff(m.tocsc().indptr)) > 0
    m = m[part, :][:, part].tocsr()
    sel = sel[part]
    if len(sel) < 2:
        raise ValueError("insufficient named vertices")
    _, labels = connected_components(m, directed=True, connection="weak")
    largest = int(np.argmax(np.bincount(labels)))
    deg = np.diff(m.indptr) + np.diff(m.tocsc().indptr)
    co = m.tocoo()
    # Selection depends only on already observed topology, not retrieved results.
    candidates = [(int(deg[i] + deg[j]), int(c), int(i), int(j))
                  for i, j, c in zip(co.row, co.col, co.data, strict=True)
                  if i != j and labels[i] == largest and labels[j] == largest]
    if not candidates:
        raise ValueError("no eligible directed pair")
    _, observed, i, j = sorted(candidates, key=lambda x: (-x[0], -x[1], x[2], x[3]))[0]
    pair = (int(sel[i]), int(sel[j]))
    return pair, observed, int(np.bincount(labels)[largest]), [matched[k][1] for k in pair]


def load_info(path):
    if path.stat().st_size > 1_000_000:
        raise ValueError("info extent")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INFO_SHA:
        raise ValueError("info hash")
    info = json.loads(raw)
    if info["annotation_type"] != "LINE":
        raise ValueError("annotation type")
    configs = {x["key"]: x["sharding"] for x in info["relationships"]}
    configs["by_id"] = info["by_id"]["sharding"]
    if set(configs) != set(KEYS):
        raise ValueError("relationship metadata")
    return configs


def shard_location(key, target, configs):
    import mmh3
    if key not in KEYS or type(target) is not int or not 0 < target < 2**64:
        raise ValueError("invalid key or target")
    c = configs[key]
    if c["hash"] != "murmurhash3_x86_128" or c["data_encoding"] != "gzip" or c["minishard_index_encoding"] != "gzip":
        raise ValueError("unsupported shard metadata")
    bits, sb, shift = c["minishard_bits"], c["shard_bits"], c["preshift_bits"]
    if bits not in (12, 13, 14) or sb != 4 or shift != 10:
        raise ValueError("unexpected H01 sharding")
    h = int.from_bytes(mmh3.hash_bytes(struct.pack("<Q", target >> shift), seed=0, x64arch=False)[:8], "little")
    shard = (h >> bits) & ((1 << sb) - 1)
    mini = h & ((1 << bits) - 1)
    return BASE + key + "/" + f"{shard:x}.shard", mini, (1 << bits) * 16


def locate(decoded, target, index_end):
    if not decoded or len(decoded) > MAX_DECODED or len(decoded) % 24:
        raise ValueError("minishard extent")
    arr = np.frombuffer(decoded, dtype="<u8").reshape(3, -1)
    k = 0
    offset = index_end
    prev = -1
    for delta, gap, size in zip(*arr, strict=True):
        k += int(delta)
        offset += int(gap)
        if k <= prev or not 0 < int(size) <= MAX_CHUNK or offset + int(size) >= 2**63:
            raise ValueError("invalid minishard row")
        if k == target:
            return offset, int(size)
        offset += int(size)
        prev = k
    raise KeyError("target missing")


def decode_multi(payload):
    if len(payload) < 8:
        raise ValueError("short chunk")
    n = struct.unpack_from("<Q", payload)[0]
    if n > 100000 or len(payload) != 8 + 36*n:
        raise ValueError("multi extent")
    dt = np.dtype([("xyz", "<f4", (6,)), ("type", "<u4")])
    records = np.frombuffer(payload, dt, count=n, offset=8)
    ids = np.frombuffer(payload, "<u8", count=n, offset=8+28*n)
    if len(np.unique(ids)) != n or not np.isfinite(records["xyz"]).all() or not np.isin(records["type"], [1, 2]).all():
        raise ValueError("multi record QC")
    return {int(i): (tuple(x["xyz"].tolist()), int(x["type"])) for i,x in zip(ids,records,strict=True)}


class Reader:
    def __init__(self, cache, configs, offline=False):
        self.cache, self.configs, self.offline = cache, configs, offline
        self.used = self.requests = 0

    def account(self, size):
        if not 0 < size <= MAX_CHUNK or self.used + size > TRANSFER_LIMIT:
            raise ValueError("transfer bound")
        self.used += size
        self.requests += (size + RANGE_LIMIT - 1) // RANGE_LIMIT

    def ranged(self, url, off, n, generation=None):
        self.account(n)
        out = []
        for start in range(0,n,RANGE_LIMIT):
            size = min(n-start,RANGE_LIMIT)
            part, generation = fetch_range(url,off+start,size,generation)
            out.append(part)
        return b"".join(out), generation

    def get(self, key, target, tag):
        url, mini, index_end = shard_location(key,target,self.configs)
        directory = self.cache/tag
        if self.offline:
            meta_path = directory/"meta-local.json"
            if meta_path.stat().st_size > 16384:
                raise ValueError("cache metadata extent")
            meta = json.loads(meta_path.read_text())
            if meta["key"] != key or meta["target"] != target:
                raise ValueError("cache target mismatch")
            generation = meta["generation"]
            if not isinstance(generation,str) or not generation.isdecimal():
                raise ValueError("cache generation")
            data = []
            for name in ("index","minishard","payload"):
                path = directory/name
                self.account(path.stat().st_size)
                data.append(path.read_bytes())
            d,z,blob = data
        else:
            directory.mkdir()
            d,generation = self.ranged(url,mini*16,16)
            start,stop = struct.unpack("<QQ",d)
            if not 0 < stop-start <= MAX_CHUNK:
                raise ValueError("minishard index bound")
            z,_ = self.ranged(url,index_end+start,stop-start,generation)
            off,size = locate(decompress(z,MAX_DECODED),target,index_end)
            blob,_ = self.ranged(url,off,size,generation)
            for name,data in (("index",d),("minishard",z),("payload",blob)):
                (directory/name).write_bytes(data)
            (directory/"meta-local.json").write_text(json.dumps(dict(key=key,target=target,generation=generation,offset=off,size=size))+"\n")
        if len(d) != 16:
            raise ValueError("cached index extent")
        start,stop = struct.unpack("<QQ",d)
        if stop-start != len(z):
            raise ValueError("cached minishard extent")
        off,size = locate(decompress(z,MAX_DECODED),target,index_end)
        if len(blob) != size or (self.offline and (meta["offset"],meta["size"]) != (off,size)):
            raise ValueError("cached payload extent")
        return decompress(blob,MAX_DECODED), dict(generation=generation,sizes=[len(d),len(z),len(blob)],
             sha256=[hashlib.sha256(x).hexdigest() for x in (d,z,blob)])


def run(pair, observed, prior_size, types, reader):
    chunks, results = {}, {}
    for role,target in zip(("A","B"),pair,strict=True):
        for key in KEYS[:2]:
            tag = role+"_"+key
            data,meta = reader.get(key,target,tag)
            chunks[tag] = decode_multi(data)
            results[tag] = dict(annotations=len(chunks[tag]),source=meta)
    edges, checks = {}, []
    for src,dst in (("A","B"),("B","A")):
        a=chunks[src+"_pre_synaptic_cell"];b=chunks[dst+"_post_synaptic_cell"]
        common=sorted(a.keys()&b.keys())
        edges[src+"→"+dst]=len(common)
        for aid in common:
            if a[aid]!=b[aid]:
                raise ValueError("cross-index geometry/code disagreement")
        for i,aid in enumerate(common[:3]):
            payload,meta=reader.get("by_id",aid,f"byid_{src}_{dst}_{i}")
            geo,code,related=decode_annotation(payload)
            ok=(geo==a[aid][0] and code==a[aid][1] and related[0]==(pair[0 if src=="A" else 1],)
                and related[1]==(pair[1 if dst=="B" else 0],))
            if not ok:
                raise ValueError("annotation identity mismatch")
            checks.append(dict(direction=src+"→"+dst,geometry_code_and_endpoints_exact=True,source=meta))
    return dict(kind="h01_targeted_relationship_pilot_v1",source_info_sha256=INFO_SHA,
                prior_selected_component_size=prior_size,prior_A_to_B_multiplicity=observed,
                source_cell_types=types,relationship_lists=results,intersection_counts=edges,
                byid_sample_checks=checks,bytes_transferred=reader.used,range_requests=reader.requests,
                physiological_sign_qualified=False,full_network_claim=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("first","second","somas","info","cache","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--offline",action="store_true")
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError("refuse overwrite")
    if args.offline:
        if not args.cache.is_dir():
            raise FileNotFoundError("offline cache")
    else:
        args.cache.mkdir()
    a,_=read_sites(args.first,PINS[0]);b,_=read_sites(args.second,PINS[1]);matched,_=load_somas(args.somas)
    pair,n,size,types=choose_pair(a,b,matched)
    result=run(pair,n,size,types,Reader(args.cache,load_info(args.info),args.offline))
    with args.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
