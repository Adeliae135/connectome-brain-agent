"""Experimental exact versioned graph-generator candidate; no runtime integration."""
from hashlib import sha1,sha256
from pathlib import Path

import numpy as np

from scripts import procedural_checkpoint_bridge as bridge
from scripts import procedural_connectivity_proof as proof

ROOT=Path(__file__).resolve().parents[1]
SOURCE_BLOBS={
    "scripts/procedural_connectivity_proof.py":"4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "scripts/procedural_checkpoint_bridge.py":"3955750cd641716b5d35617e313f338b4ab270a8",
}
UNIVERSE=1<<256
COUNTER_TAILS=tuple(b","+str(i).encode("ascii")+b"]" for i in range(64))


def verify_sources(root=ROOT):
    for path,expected in SOURCE_BLOBS.items():
        data=(root/path).read_bytes()
        if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=expected:
            raise RuntimeError("canonical generation source drift: "+path)


def _domain_prefixes(fingerprint):
    if type(fingerprint) is not str or len(fingerprint)!=64 or any(c not in "0123456789abcdef" for c in fingerprint):
        raise ValueError("expected canonical SHA256 hexadecimal fingerprint")
    prefix=b'["'+fingerprint.encode("ascii")+b'","'
    return tuple(prefix+d+b'",' for d in (b"target",b"delay",b"base"))


def _draw_prefix(prefix,bound,hash_factory=sha256):
    # Same 256-bit rejection, counter sequence and exhaustion behavior as
    # proof._draw. Never replace with a reduced integer PRNG or biased modulo.
    limit=UNIVERSE-UNIVERSE%bound
    for tail in COUNTER_TAILS:
        x=int.from_bytes(hash_factory(prefix+tail).digest(),"big")
        if x<limit:
            return x%bound
    raise RuntimeError("counter exhausted")


def generated_arrays_exact(spec):
    """Return the same five ordered raw arrays as the pinned bridge.

    Exact Spec only: arbitrary subclasses and runtime-modified generation
    semantics are not admitted by this experimental path. Never called
    implicitly by the original bridge.
    """
    verify_sources()
    if type(spec) is not proof.Spec:
        raise ValueError("expected exact frozen Spec")
    # Keep the original range checks; reject forged invalid dataclass values.
    proof.Spec.__post_init__(spec)
    n,fanout=spec.n,spec.fanout
    count=bridge._int(n*fanout,1,bridge.MAX_ELEMENTS)
    # 29 bytes/edge in final graph arrays; one small uint8 conductance
    # scratch plus O(n+fanout) integers/partial row swap map.
    domains=_domain_prefixes(spec.fingerprint)
    tokens=tuple(str(i).encode("ascii") for i in range(n))
    pre=np.repeat(np.arange(n,dtype=np.int64),fanout)
    post=np.empty(count,dtype=np.int64)
    inhibitory=pre>=spec.n_exc
    delay=np.empty(count,dtype=np.int64)
    weights=np.empty(count,dtype=np.uint8)
    for p in range(n):
        row=tuple(d+tokens[p]+b"," for d in domains)
        swaps={}
        base_slot=p*fanout
        for slot in range(fanout):
            token=tokens[slot]
            j=slot+_draw_prefix(row[0]+token,n-1-slot)
            target=swaps.get(j,j)
            swaps[j]=swaps.get(slot,slot)
            swaps.pop(slot,None)
            i=base_slot+slot
            post[i]=target+(target>=p)
            delay[i]=1+_draw_prefix(row[1]+token,proof.MAX_DELAY)
            weights[i]=4+_draw_prefix(row[2]+token,9)
    return pre,post,inhibitory,delay,weights.astype(np.float32)*bridge.BASE_SCALE
