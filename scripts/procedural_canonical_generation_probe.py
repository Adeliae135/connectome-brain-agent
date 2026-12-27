"""Bounded synthetic CPU proof for an exact generator-only source variant.

No engine/default changes. For end-to-end codec comparison, evaluate a
separate test-local module from the SHA-pinned bridge with only the
generated_arrays body replaced; all existing validation and v1 wire
code execute verbatim. The live original module is never modified.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
from hashlib import sha1,sha256
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import tracemalloc
import types
import unittest

import numpy as np

from scripts import procedural_canonical_generation as fast
from scripts import procedural_checkpoint_bridge as bridge
from scripts import procedural_connectivity_proof as proof

ROOT=Path(__file__).resolve().parents[1]


def load_isolated_codec():
    fast.verify_sources(ROOT)
    path=ROOT/"scripts/procedural_checkpoint_bridge.py"
    raw=path.read_bytes()
    old=ast.parse(raw)
    idx=[i for i,node in enumerate(old.body) if isinstance(node,ast.FunctionDef) and node.name=="generated_arrays"]
    if len(idx)!=1:raise RuntimeError("expected exactly one generator function")
    original=old.body[idx[0]]
    lines=raw.splitlines(keepends=True)
    replace=(b"def generated_arrays(spec):\n"
             b"    from scripts.procedural_canonical_generation import generated_arrays_exact\n"
             b"    return generated_arrays_exact(spec)\n")
    variant=b"".join(lines[:original.lineno-1])+replace+b"".join(lines[original.end_lineno:])
    new=ast.parse(variant)
    if len(new.body)!=len(old.body) or any(ast.dump(a)!=ast.dump(b) for i,(a,b) in enumerate(zip(old.body,new.body)) if i!=idx[0]):
        raise RuntimeError("source replacement changed other codec definitions")
    expected=ast.parse(replace).body[0]
    if ast.dump(new.body[idx[0]])!=ast.dump(expected):
        raise RuntimeError("generator-only source isolation failed")
    name="_adelie_procedural_generator_proof_codec_"+sha256(variant).hexdigest()
    if name in sys.modules:
        return sys.modules[name],sha256(variant).hexdigest()
    isolated=types.ModuleType(name)
    isolated.__file__=str(path)
    # A module registration is needed for dataclass type resolution, but
    # neither scripts.procedural_checkpoint_bridge nor its globals change.
    isolated.__package__="scripts"
    sys.modules[name]=isolated
    try:exec(compile(variant,str(path),"exec"),isolated.__dict__)
    except Exception:
        del sys.modules[name]
        raise
    if isolated.generated_arrays is bridge.generated_arrays:
        raise RuntimeError("expected independent generator-only test codec")
    return isolated,sha256(variant).hexdigest()


def check_arrays(a,b):
    if len(a)!=5 or len(b)!=5:raise AssertionError("graph fields missing")
    for x,y in zip(a,b):bridge.assert_tree_exact(x,y)
    if bridge._graph_digest(a)!=bridge._graph_digest(b):
        raise AssertionError("ordered graph digest differs")


def setup_sections(spec,arrays,batch,fraction,step,three):
    b=bridge.verify_binding(spec,"a"*64,batch,arrays)
    weights=np.broadcast_to(arrays[4],b.shape).copy()
    allowed=np.flatnonzero(~np.broadcast_to(arrays[2],b.shape).ravel())
    count=int(weights.size*fraction)
    if count>allowed.size:raise ValueError("invalid synthetic occupancy")
    # Absolute signed zero, not arithmetic deltas. Spread across the whole
    # excitatory eligible domain; include positive zero and subnormal.
    ids=allowed[np.linspace(0,allowed.size-1,count,dtype=np.int64)] if count else allowed[:0]
    weights.ravel()[ids]=-0.0
    if count>1:weights.ravel()[ids[1]]=0.0
    if count>2:weights.ravel()[ids[2]]=np.nextafter(np.float32(0),np.float32(1))
    return b,bridge.fixture_sections(b,weights,step=step,three=three),count


def full_boundary(codec,spec,arrays,batch,sections,step):
    # Every timed call admits from actual inputs; no stale verified binding,
    # no hidden generation or weakened base digest in codec.
    b=codec.verify_binding(spec,"a"*64,batch,arrays)
    packed=codec.pack_sections(sections,b,step)
    decoded=codec.unpack_sections(packed,b,step)
    return b,packed,decoded


class CanonicalGenerationTests(unittest.TestCase):
    def test_canonical_messages_and_draws(self):
        rng=random.Random(92401)
        for _ in range(300):
            spec=proof.Spec(rng.randint(2,4096),1,1,rng.randrange(2**64))
            fp=spec.fingerprint;pre=rng.randrange(spec.n);slot=rng.randrange(spec.n-1)
            di=rng.randrange(3);domain=("target","delay","base")[di]
            prefix=fast._domain_prefixes(fp)[di]+str(pre).encode()+b","+str(slot).encode()
            counter=rng.randrange(64)
            self.assertEqual(prefix+fast.COUNTER_TAILS[counter],proof._canonical([fp,domain,pre,slot,counter]).encode())
            bound=rng.randint(1,4096)
            self.assertEqual(fast._draw_prefix(prefix,bound),proof._draw(fp,domain,pre,slot,bound))

    def test_rejection_counter_and_exhaustion(self):
        fp=proof.Spec(5,3,2,0).fingerprint
        prefix=fast._domain_prefixes(fp)[0]+b"0,0"
        seen=[]
        class FakeDigest:
            def __init__(self,x):self.x=x
            def digest(self):return self.x.to_bytes(32,"big")
        # For bound 3, 2**256-1 is the unique rejected value.
        def second(message):
            seen.append(message)
            return FakeDigest(fast.UNIVERSE-1 if len(seen)==1 else 2)
        self.assertEqual(fast._draw_prefix(prefix,3,second),2)
        self.assertEqual(seen,[prefix+b",0]",prefix+b",1]"])
        seen=[]
        def reject(message):
            seen.append(message);return FakeDigest(fast.UNIVERSE-1)
        with self.assertRaisesRegex(RuntimeError,"counter exhausted"):
            fast._draw_prefix(prefix,3,reject)
        self.assertEqual(seen,[prefix+b","+str(i).encode()+b"]" for i in range(64)])

    def test_graphs_full_oracle_static_identity_and_caps(self):
        rng=random.Random(92402)
        specs=[proof.Spec(2,1,1,0),proof.Spec(9,8,8,2**64-1),
               proof.Spec(17,1,16,3),proof.Spec(128,117,1,11)]
        for _ in range(60):
            n=rng.randint(2,55)
            specs.append(proof.Spec(n,rng.randrange(1,n),rng.randrange(1,n),rng.randrange(2**64)))
        for s in specs:
            a=bridge.generated_arrays(s)
            b=fast.generated_arrays_exact(s)
            check_arrays(a,b)
            oracle=tuple(e for row in proof.materialize_reference(s) for e in row)
            for i,e in enumerate(oracle):
                self.assertEqual(e.key,divmod(i,s.fanout))
                self.assertEqual((e.pre,e.post,e.inhibitory,e.delay,e.base_weight*float(bridge.BASE_SCALE)),
                                 tuple(x[i].item() for x in b))
            self.assertTrue(np.all(b[0]!=b[1]))
            self.assertTrue(all(len(set(b[1][p*s.fanout:(p+1)*s.fanout]))==s.fanout for p in range(s.n)))
        with self.assertRaises(ValueError):fast.generated_arrays_exact(proof.Spec(4096,4000,257,1))
        with self.assertRaises(ValueError):fast.generated_arrays_exact("not a spec")
        class SubSpec(proof.Spec):pass
        with self.assertRaises(ValueError):fast.generated_arrays_exact(SubSpec(2,1,1,0))
        self.assertIsNot(fast.generated_arrays_exact(specs[0])[4],fast.generated_arrays_exact(specs[0])[4])

    def test_full_source_isolated_pair_and_threefactor_raw_restore(self):
        variant,_=load_isolated_codec()
        self.assertIsNot(variant,bridge)
        original_fn=bridge.generated_arrays
        s=proof.Spec(13,12,5,0x7ace)
        arrays=bridge.generated_arrays(s)
        for three in (False,True):
            for step,fraction in ((0,0.),(1,.01),(4,.49),(8,.5),(9,.8)):
                b,sections,count=setup_sections(s,arrays,2,fraction,step,three)
                b1,p,d=full_boundary(bridge,s,arrays,2,sections,step)
                b2,q,e=full_boundary(variant,s,arrays,2,sections,step)
                self.assertEqual(asdict(b1),asdict(b2))
                bridge.assert_tree_exact(p,q)
                bridge.assert_tree_exact(sections,d)
                bridge.assert_tree_exact(d,e)
                bridge.assert_tree_exact(sections,bridge.unpack_sections(q,b1,step))
                bridge.assert_tree_exact(sections,variant.unpack_sections(p,b2,step))
                record=q[bridge.CIRCUIT]["plasticity"][bridge.KEY]
                self.assertEqual(record["changed_count"],count)
                self.assertEqual(record["mode"],"sparse_absolute_bits" if 8*count<4*2*s.n*s.fanout else "dense_absolute_bits")
                # No output alias. The next decode must be bit exact.
                e[bridge.CIRCUIT]["plasticity"]["weights_nS"][0,0]=1.75
                bridge.assert_tree_exact(sections,variant.unpack_sections(q,b2,step))
        self.assertIs(bridge.generated_arrays,original_fn)

    def test_exact_integrity_refusals_unchanged(self):
        variant,_=load_isolated_codec()
        s=proof.Spec(7,5,3,7)
        arrays=bridge.generated_arrays(s)
        for codec in (bridge,variant):
            b=codec.verify_binding(s,"a"*64,2,arrays)
            for i in range(5):
                bad=[a.copy() for a in arrays]
                bad[i][0]=(not bad[i][0]) if i==2 else bad[i][0]+1
                with self.assertRaisesRegex(ValueError,"canonical generated graph"):codec.verify_binding(s,"a"*64,2,bad)
            with self.assertRaises(ValueError):codec.verify_binding(s,"a"*64,2,tuple(a[::-1].copy() for a in arrays))
            with self.assertRaises(ValueError):codec.verify_binding(s,"a"*64,bridge.MAX_ELEMENTS,arrays)
            weight=np.broadcast_to(arrays[4],b.shape).copy()
            for i,value in ((0,np.nan),(0,np.inf),(0,-.1),(0,2.1),(15,.999)):
                w=weight.copy();w.ravel()[i]=value
                with self.assertRaises(ValueError):codec.encode_weights(w,b,1)
            weight.ravel()[0]=-0.
            record=codec.encode_weights(weight,b,5)
            for step in (4,6):
                with self.assertRaises(ValueError):codec.decode_weights(record,b,step)
            bad=dict(record,payload=record["payload"].copy())
            bad["payload"][0]^=1
            with self.assertRaisesRegex(ValueError,"checksum"):codec.decode_weights(bad,b,5)
            bad_binding=codec.Binding(s,"a"*64,"0"*64,2)
            with self.assertRaisesRegex(ValueError,"static graph digest"):codec.encode_weights(weight,bad_binding,5)
            # Resigning malformed IDs cannot bypass semantic verification.
            bad=dict(record,payload=record["payload"].copy())
            bad["payload"].view("<u4")[0]=weight.size
            meta={k:v for k,v in bad.items() if k not in ("payload","payload_sha256")}
            bad["payload_sha256"]=codec._payload_hash(meta,bad["payload"])
            with self.assertRaisesRegex(ValueError,"out-of-range"):codec.decode_weights(bad,b,5)


def timed(fn):
    t=time.perf_counter_ns();value=fn();return value,(time.perf_counter_ns()-t)/1e6


def paired(a,b,check,repeats=5):
    rows=[]
    for i in range(repeats):
        order="AB" if i%2==0 else "BA"
        if order=="AB":x,ta=timed(a);y,tb=timed(b)
        else:y,tb=timed(b);x,ta=timed(a)
        check(x,y)
        rows.append({"order":order,"original_ms":ta,"candidate_ms":tb,"speedup":ta/tb})
    original=statistics.median(r["original_ms"] for r in rows)
    candidate=statistics.median(r["candidate_ms"] for r in rows)
    ratio=original/candidate
    median_paired=statistics.median(r["speedup"] for r in rows)
    wins=sum(r["speedup"]>1 for r in rows)
    return {"original_median_ms":original,"candidate_median_ms":candidate,
            "ratio":ratio,"paired_median_ratio":median_paired,"wins":wins,
            "qualified":ratio>=1.05 and median_paired>=1.05 and wins>=4,"raw_pairs":rows}


def peak_tracemalloc(fn):
    # Separate from latency measurements. Python allocator tracked peak only,
    # not process resident RAM, device memory or a production admission cap.
    tracemalloc.start()
    try:
        result=fn();_,peak=tracemalloc.get_traced_memory()
        return result,peak
    finally:tracemalloc.stop()


def benchmark():
    fast.verify_sources(ROOT)
    variant,variant_sha=load_isolated_codec()
    report={"scope":"bounded synthetic CPU canonical generation and full v1 section boundary; not production engine/biological/GPU/SSD",
            "source_blobs":fast.SOURCE_BLOBS,"test_only_generator_variant_sha256":variant_sha,
            "python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),
            "repeats":5,"threshold":{"ratio":1.05,"paired_median_ratio":1.05,"wins":4},"cases":[]}
    for n,fanout in ((1024,4),(2048,8),(4096,16)):
        spec=proof.Spec(n,n*9//10,fanout,0x20261227)
        a=bridge.generated_arrays(spec);b=fast.generated_arrays_exact(spec)
        check_arrays(a,b)
        case={"spec":asdict(spec),"slots":n*fanout,"final_graph_array_nbytes":sum(x.nbytes for x in a)}
        case["generation"]=paired(lambda:bridge.generated_arrays(spec),lambda:fast.generated_arrays_exact(spec),check_arrays)
        # Both paths traced at the same count, isolated from speed measurement.
        x,ma=peak_tracemalloc(lambda:bridge.generated_arrays(spec));y,mb=peak_tracemalloc(lambda:fast.generated_arrays_exact(spec))
        check_arrays(x,y)
        case["generator_tracemalloc_peak_bytes"]={"original":ma,"candidate":mb,"scope":"single traced call; no process RSS/VRAM claim"}
        del x,y
        case["boundaries"]=[]
        for frac in (.01,.8):
            binding,sections,count=setup_sections(spec,a,1,frac,7,True)
            def check(x,y):
                if asdict(x[0])!=asdict(y[0]):raise AssertionError("binding differs")
                bridge.assert_tree_exact(sections,x[2]);bridge.assert_tree_exact(x[2],y[2]);bridge.assert_tree_exact(x[1],y[1])
            baseline=lambda:full_boundary(bridge,spec,a,1,sections,7)
            candidate=lambda:full_boundary(variant,spec,a,1,sections,7)
            x=baseline();y=candidate();check(x,y);del x,y
            # Fresh bind + pack + unpack; no graph generation hidden other
            # than already resident actual arrays shared by both inputs.
            result=paired(baseline,candidate,check)
            result["changed_count"]=count;result["fraction"]=count/(n*fanout)
            result["mode"]="sparse_absolute_bits" if 8*count<4*n*fanout else "dense_absolute_bits"
            # Repeated same binding with new full checkpoint pack/unpack,
            # retains the original fresh _base and ordered digest checks.
            new_binding=variant.verify_binding(spec,binding.engine_fingerprint,1,a)
            def reused(codec,bb):
                packed=codec.pack_sections(sections,bb,7)
                return bb,packed,codec.unpack_sections(packed,bb,7)
            x=reused(bridge,binding);y=reused(variant,new_binding);check(x,y);del x,y
            result["existing_binding_full_pack_unpack"]=paired(lambda:reused(bridge,binding),lambda:reused(variant,new_binding),check)
            case["boundaries"].append(result)
        report["cases"].append(case)
        print("measured",n*fanout,"slots",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CanonicalGenerationTests))
    if not result.wasSuccessful():raise SystemExit(1)
    if args.output is not None:
        report=benchmark()
        report["correctness_tests_passed"]=result.testsRun
        args.output.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")

if __name__=="__main__":main()
