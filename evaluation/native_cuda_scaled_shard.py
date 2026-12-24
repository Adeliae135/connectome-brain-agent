"""Dependency-free shard planning and atomic benchmark evidence writing."""
from __future__ import annotations

import json

PLAN=((65536,1024,(512,1024)),(131072,512,(256,512)),(262144,512,(256,512)))


def select_plan(sizes,regimes,chunk_filter):
    if not sizes or len(set(sizes))!=len(sizes) or any(n not in (65536,131072,262144) for n in sizes):
        raise ValueError("unsupported sizes")
    if not regimes or len(set(regimes))!=len(regimes) or any(r not in ("sparse","stress") for r in regimes):
        raise ValueError("invalid regimes")
    if chunk_filter is not None and any(chunk_filter not in cs for n,_,cs in PLAN if n in sizes):
        raise ValueError("invalid chunk for selected sizes")
    return [(n,steps,c,r) for n,steps,cs in PLAN if n in sizes
            for r in regimes for c in cs if chunk_filter is None or c==chunk_filter]


def write_report(path,report):
    """Publish atomically; partial reports are never marked complete."""
    raw=json.dumps(report,indent=2,allow_nan=False)+"\n"
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(raw,encoding="utf-8")
    temporary.replace(path)


