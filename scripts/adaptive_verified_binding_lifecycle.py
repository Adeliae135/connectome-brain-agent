"""Opt-in verified immutable binding owner for CPU checkpoint proof.

Retains the original codec's full encode validation at both canonical
origin and output. Avoids only separately regenerating the same immutable
base for intermediate packed-field construction/reconstruction. No
production runtime or checkpoint schema/default change.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass,replace
from hashlib import sha1,sha256
import json
from pathlib import Path
import platform
import statistics
import time
import unittest

import numpy as np
from scripts import procedural_checkpoint_bridge as bridge
from scripts import adaptive_checkpoint_boundary_probe as boundary
from scripts import adaptive_weight_materialize_vectorized as vector
from scripts.procedural_connectivity_proof import Spec
from evaluation import adaptive_exact_field_storage as adaptive

ROOT=Path(__file__).resolve().parents[1]
VECTOR_BLOB="c9883f52c7a265ad39274f614abc4504ea0485a3"


def verify_sources(root=ROOT):
    vector.verify_source_blobs(root)
    path=root/"scripts/adaptive_weight_materialize_vectorized.py"
    raw=path.read_bytes()
    if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=VECTOR_BLOB:
        raise RuntimeError("verified-binding vector source drift")


@dataclass(frozen=True)
class EpochLease:
    # Instance identity token is deliberately not a serializable checkpoint
    # identity. Binding namespace still uses the original verified digests.
    generation:int
    step:int
    canonical_weight_sha256:bytes


@dataclass(frozen=True)
class BoundEpochFrame:
    lease:EpochLease
    frame:vector.FrozenWeightFrame
    @property
    def payload(self):return self.frame.payload


class VerifiedBindingOwner:
    """Narrow CPU proof owner, no global cache or implicit lifetime.

    Caller must extract *actual* live graph arrays/fingerprint at the
    checkpoint barrier; never pass stale or untrusted copies as authority.
    Admission invokes original verify_binding (full ordered generated
    graph and bytes). Every use checks actual graph dtype/shape/digest,
    config/topology/namespace and source pins. Only immutable base bytes
    are retained, not a duplicate graph layout. This is a test prototype,
    not an authentication or concurrent engine mutation boundary.
    """
    def __init__(self,spec,engine_fingerprint,batch,arrays):
        verify_sources()
        binding=bridge.verify_binding(spec,engine_fingerprint,batch,arrays)
        if binding.batch*binding.edge_count>adaptive.MAX_CODEC_SLOTS:
            raise ValueError("bounded adaptive owner slot limit")
        base=np.broadcast_to(bridge._le32(arrays[4]),binding.shape).ravel().astype("<u4",copy=True).tobytes()
        self._binding=binding
        self._base=base
        self._base_digest=sha256(base).digest()
        self._namespace=boundary.namespace(binding)
        self._active=True
        self._lease=None
        self._last_step=None
        self._generation=0

    @property
    def binding(self):return self._binding
    @property
    def retained_base_bytes(self):return len(self._base) if self._active else 0
    @property
    def active(self):return self._active

    def invalidate(self):
        self._active=False
        self._lease=None
        self._base=b""

    def _require_active(self):
        if not self._active:raise ValueError("verified binding owner closed; re-admit from actual graph")

    def verify_live(self,spec,engine_fingerprint,batch,arrays):
        self._require_active()
        try:
            verify_sources()
            b=self._binding
            if (type(spec) is not Spec or spec.fingerprint!=b.spec.fingerprint
                    or engine_fingerprint!=b.engine_fingerprint
                    or type(batch) is not int or batch!=b.batch):
                raise ValueError("live topology, configuration or batch changed")
            expected=(np.dtype(np.int64),np.dtype(np.int64),np.dtype(np.bool_),
                      np.dtype(np.int64),np.dtype(np.float32))
            if len(arrays)!=5 or any(type(x) is not np.ndarray or x.shape!=(b.edge_count,)
                                    or x.dtype!=dt for x,dt in zip(arrays,expected)):
                raise ValueError("live graph array dtype/shape changed")
            # Same ordered graph digest used by the original generated-graph
            # validator; exact initial byte equality was checked at admission.
            if bridge._graph_digest(arrays)!=b.graph_digest:
                raise ValueError("live ordered graph/base bytes changed")
            if sha256(self._base).digest()!=self._base_digest:
                raise ValueError("owned immutable base integrity mismatch")
        except Exception:
            self.invalidate()  # no reuse after detected source/topology drift
            raise

    def _raw_weight(self,weight):
        if (type(weight) is not np.ndarray or weight.shape!=self._binding.shape
                or weight.dtype!=np.float32):
            raise ValueError("invalid canonical weight shape/dtype")
        return bridge._le32(weight).ravel().tobytes()

    def open_epoch(self,step,weight,spec,engine_fingerprint,batch,arrays):
        self.verify_live(spec,engine_fingerprint,batch,arrays)
        # Every explicit opening invalidates the preceding token, including
        # a same-step replacement. No frame can cross a state epoch/generation.
        self._lease=None
        if type(step) is not int or not 0<=step<=2**63-1:
            raise ValueError("invalid state epoch")
        if self._last_step is not None and step<self._last_step:
            self.invalidate()
            raise ValueError("state epoch regressed; rollback requires fresh owner")
        digest=sha256(self._raw_weight(weight)).digest()
        self._last_step=step
        self._generation+=1
        self._lease=EpochLease(self._generation,step,digest)
        return self._lease

    def _check_lease(self,lease):
        self._require_active()
        if type(lease) is not EpochLease or lease is not self._lease:
            raise ValueError("stale or foreign state epoch lease")

    def prepare(self,lease,weight,mode,spec,engine_fingerprint,batch,arrays,page_neurons=256):
        self._check_lease(lease)
        self.verify_live(spec,engine_fingerprint,batch,arrays)
        raw=self._raw_weight(weight)
        if sha256(raw).digest()!=lease.canonical_weight_sha256:
            raise ValueError("canonical state changed after epoch lease opened")
        # The actual original v1 domain/count validation STILL executes.
        validated=bridge.encode_weights(weight,self._binding,lease.step)
        l=adaptive.Layout(self._binding.spec.n,self._binding.spec.fanout,
                          self._binding.batch,page_neurons)
        base=self._base
        field=adaptive.PackedField.from_values(l,4,lambda i:base[4*i:4*(i+1)],
              (raw[4*i:4*(i+1)] for i in range(l.slots)),mode)
        if field.count!=validated["changed_count"]:
            raise AssertionError("original changed-count validation differs")
        f=vector.FrozenWeightFrame(l,field.mode,field.count,field.payload,
             self._namespace,self._base_digest,lease.canonical_weight_sha256,lease.step)
        f=replace(f,seal=vector.seal(f))
        if vector.vectorized_words(f,base).tobytes()!=raw:
            raise AssertionError("exact canonical-origin packet proof failed")
        return BoundEpochFrame(lease,f)

    def materialize(self,lease,packet,spec,engine_fingerprint,batch,arrays,packed_limit_bytes=None):
        self._check_lease(lease)
        self.verify_live(spec,engine_fingerprint,batch,arrays)
        if (type(packet) is not BoundEpochFrame or packet.lease is not lease
                or type(packet.frame) is not vector.FrozenWeightFrame):
            raise ValueError("frame belongs to a stale or foreign epoch generation")
        frame=packet.frame
        b=self._binding;l=frame.layout
        if (type(l) is not adaptive.Layout or (l.neurons,l.fanout,l.batches)!=(b.spec.n,b.spec.fanout,b.batch)
                or frame.state_epoch!=lease.step or frame.graph_namespace!=self._namespace
                or frame.immutable_base_sha256!=self._base_digest
                or frame.canonical_sha256!=lease.canonical_weight_sha256):
            raise ValueError("frame topology, base or state epoch/digest mismatch")
        required=vector.frame_required(frame,packed_limit_bytes)
        # No redundant immutable_base regeneration here. All packed
        # structure and byte proof, and original codec validation remain.
        bits=vector.vectorized_words(frame,self._base,packed_limit_bytes)
        weight=bridge._array_from_bits(bits,b.shape)
        validated=bridge.encode_weights(weight,b,lease.step)
        if validated["changed_count"]!=frame.count:
            raise ValueError("original v1 changed count differs")
        if sha256(bridge._le32(weight).ravel().tobytes()).digest()!=lease.canonical_weight_sha256:
            raise ValueError("materialized raw state digest differs")
        return weight,required


def proof_fixture():
    b,arrays=bridge.fixture_binding()
    args=(b.spec,b.engine_fingerprint,b.batch,arrays)
    weight=np.broadcast_to(arrays[4],b.shape).copy()
    return args,b,weight


class VerifiedOwnerFixtures(unittest.TestCase):
    def test_source_and_full_pair_three_factor_section_restore(self):
        verify_sources()
        args,b,weight=proof_fixture()
        owner=VerifiedBindingOwner(*args)
        self.assertEqual(owner.retained_base_bytes,weight.nbytes)
        eligible=np.flatnonzero(~np.broadcast_to(args[3][2],b.shape).ravel())
        for step,count in ((5,0),(6,20),(7,30)):
            weight=np.broadcast_to(args[3][4],b.shape).copy()
            weight.reshape(-1)[eligible[:count]]=np.float32(-0.0)
            lease=owner.open_epoch(step,weight,*args)
            for mode in (adaptive.SPARSE,adaptive.DENSE):
                f=owner.prepare(lease,weight,mode,*args,page_neurons=4)
                need=len(f.payload)+weight.nbytes;before=f.payload
                with self.assertRaises(MemoryError):
                    owner.materialize(lease,f,*args,packed_limit_bytes=need-1)
                self.assertEqual(f.payload,before)
                result,n=owner.materialize(lease,f,*args,packed_limit_bytes=need)
                self.assertEqual(n,need)
                bridge.assert_tree_exact(weight,result)
                for three in (False,True):
                    original=bridge.fixture_sections(b,weight,step=step,three=three)
                    circuit,plastic=bridge._section_parts(original,b,step)
                    canonical=bridge._replace_only(original,circuit,plastic,"weights_nS","weights_nS",result.copy())
                    bridge.assert_tree_exact(original,canonical)
                    v1=bridge.pack_sections(canonical,b,step)
                    bridge.assert_tree_exact(bridge.pack_sections(original,b,step),v1)
                    restored=bridge.unpack_sections(v1,b,step)
                    bridge.assert_tree_exact(original,restored)
                result.reshape(-1)[0]=np.float32(1)
                again,_=owner.materialize(lease,f,*args)
                bridge.assert_tree_exact(weight,again)
        owner.invalidate()
        self.assertEqual(owner.retained_base_bytes,0)

    def test_epoch_generation_and_rollback_invalidation(self):
        args,b,w=proof_fixture();owner=VerifiedBindingOwner(*args)
        old=owner.open_epoch(3,w,*args);old_frame=owner.prepare(old,w,adaptive.SPARSE,*args)
        changed=w.copy();ids=np.flatnonzero(~np.broadcast_to(args[3][2],b.shape).ravel());changed.reshape(-1)[ids[0]]=-0.0
        new=owner.open_epoch(4,changed,*args)
        with self.assertRaisesRegex(ValueError,"stale"):owner.materialize(old,old_frame,*args)
        with self.assertRaisesRegex(ValueError,"stale or foreign epoch generation"):owner.materialize(new,old_frame,*args)
        new_frame=owner.prepare(new,changed,adaptive.DENSE,*args)
        same=owner.open_epoch(4,changed,*args)
        with self.assertRaisesRegex(ValueError,"stale"):owner.materialize(new,new_frame,*args)
        with self.assertRaisesRegex(ValueError,"stale or foreign epoch generation"):
            owner.materialize(same,new_frame,*args)
        with self.assertRaisesRegex(ValueError,"regressed"):owner.open_epoch(3,w,*args)
        self.assertFalse(owner.active)
        with self.assertRaisesRegex(ValueError,"closed"):owner.materialize(same,new_frame,*args)

    def test_live_topology_base_config_shape_and_source_invalidates_owner(self):
        args,b,w=proof_fixture();spec,fp,batch,arrays=args
        for kind in ("ordered","base","fingerprint","shape","dtype","topology"):
            with self.subTest(kind=kind):
                owner=VerifiedBindingOwner(*args);lease=owner.open_epoch(2,w,*args)
                frame=owner.prepare(lease,w,adaptive.SPARSE,*args)
                a=list(x.copy() for x in arrays);s=spec;f=fp
                if kind=="ordered":a[0][0]=a[0][-1]
                elif kind=="base":a[4][0]=np.float32(1.25)
                elif kind=="fingerprint":f="b"*64
                elif kind=="shape":a[1]=a[1].reshape(1,-1)
                elif kind=="dtype":a[3]=a[3].astype(np.int32)
                elif kind=="topology":s=Spec(spec.n,spec.n_exc,spec.fanout,spec.seed+1)
                with self.assertRaises(ValueError):owner.materialize(lease,frame,s,f,batch,tuple(a))
                self.assertFalse(owner.active)
                self.assertEqual(owner.retained_base_bytes,0)
                with self.assertRaisesRegex(ValueError,"closed"):owner.materialize(lease,frame,*args)

    def test_original_invalid_domain_still_rejected_after_raw_materialization(self):
        args,b,w=proof_fixture()
        owner=VerifiedBindingOwner(*args)
        # Raw storage itself can preserve these words; original codec must
        # remain the admission authority even after an internally valid
        # sealed packet is deliberately forged for a test.
        eligible=int(np.flatnonzero(~np.broadcast_to(args[3][2],b.shape).ravel())[0])
        bad=w.copy();raw=bridge._le32(bad).ravel().copy();raw[eligible]=0x7fc0abcd
        invalid=bridge._array_from_bits(raw,b.shape)
        lease=owner.open_epoch(1,invalid,*args)
        with self.assertRaises(ValueError):owner.prepare(lease,invalid,adaptive.DENSE,*args)
        base=owner._base;l=adaptive.Layout(b.spec.n,b.spec.fanout,b.batch,4)
        packed=adaptive.PackedField.from_values(l,4,lambda i:base[4*i:4*(i+1)],
                   (raw[i:i+1].astype("<u4").tobytes() for i in range(l.slots)),adaptive.DENSE)
        f=vector.FrozenWeightFrame(l,packed.mode,packed.count,packed.payload,
               boundary.namespace(b),sha256(base).digest(),lease.canonical_weight_sha256,1)
        f=replace(f,seal=vector.seal(f))
        with self.assertRaisesRegex(ValueError,"invalid finite nonnegative weight range"):
            owner.materialize(lease,BoundEpochFrame(lease,f),*args)

    def test_cross_owner_token_rejected_and_bound_base_immutable(self):
        args,b,w=proof_fixture()
        x=VerifiedBindingOwner(*args);y=VerifiedBindingOwner(*args)
        lx=x.open_epoch(1,w,*args);ly=y.open_epoch(1,w,*args)
        f=x.prepare(lx,w,adaptive.DENSE,*args)
        with self.assertRaisesRegex(ValueError,"stale or foreign"):y.materialize(lx,f,*args)
        self.assertIsInstance(x._base,bytes)
        with self.assertRaisesRegex(ValueError,"stale or foreign epoch generation"):
            y.materialize(ly,f,*args)
        own=y.prepare(ly,w,adaptive.DENSE,*args)
        z,_=y.materialize(ly,own,*args)
        bridge.assert_tree_exact(z,w)


def inputs(n,k,ratio):
    spec=Spec(n,7*n//8,k,7301)
    arrays=bridge.generated_arrays(spec);fp="a"*64
    binding=bridge.verify_binding(spec,fp,1,arrays)
    args=(spec,fp,1,arrays)
    base=np.broadcast_to(bridge._le32(arrays[4]),binding.shape).ravel().copy()
    eligible=np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())
    count=int(n*k*ratio);mode=adaptive.SPARSE if ratio<.5 else adaptive.DENSE
    def weight_at(seed):
        ids=np.random.default_rng(seed).choice(eligible,size=count,replace=False)
        raw=base.copy();raw[ids]=0x80000000
        return bridge._array_from_bits(raw,binding.shape)
    return args,binding,mode,count,weight_at


def paired_epochs(base_fn,candidate_fn,weights,start_step=10):
    # 1 warm +5 paired distinct checkpoint epochs.
    if len(weights)!=6:raise ValueError("six states required")
    times={"base":[],"candidate":[]};orders=[]
    for i,w in enumerate(weights):
        step=start_step+i
        order=("base","candidate") if i%2==1 else ("candidate","base")
        if i:orders.append(list(order))
        for tag in order:
            fn=base_fn if tag=="base" else candidate_fn
            t=time.perf_counter_ns();x=fn(w,step);elapsed=time.perf_counter_ns()-t
            if x.tobytes()!=w.tobytes() or elapsed<=0:raise AssertionError("epoch timed parity/clock failure")
            if i:times[tag].append(elapsed)
    ratios=[a/b for a,b in zip(times["base"],times["candidate"],strict=True)]
    med=statistics.median(times["base"])/statistics.median(times["candidate"])
    paired=statistics.median(ratios);wins=sum(x>1 for x in ratios)
    return dict(times_ns=times,sample_order=orders,median_time_ratio=med,
                median_paired_ratio=paired,paired_time_ratios=ratios,faster_pairs=wins,
                qualified=med>=1.05 and paired>=1.05 and wins>=4,exact_bytes_verified=True)


def measure(n,k,ratio):
    if n*k not in (4096,8192):raise ValueError("bounded benchmark slots")
    args,b,mode,count,weight_at=inputs(n,k,ratio);w=weight_at(31)
    start=time.perf_counter_ns()
    # Original checked binding b already exists; report owner admission separately.
    owner=VerifiedBindingOwner(*args)
    admission_ns=time.perf_counter_ns()-start
    lease=owner.open_epoch(7,w,*args)
    frame=owner.prepare(lease,w,mode,*args)
    context,_=boundary.fixture_field(w,b,7,mode,page_neurons=256)
    need=len(frame.payload)+w.nbytes
    if context.field.payload!=frame.payload:
        raise AssertionError("repeat benchmark subjects not same packed payload")
    with_refused=False
    try:owner.materialize(lease,frame,*args,packed_limit_bytes=need-1)
    except MemoryError:with_refused=True
    if not with_refused:raise AssertionError("owner cap refusal failed")
    repeat=vector.paired_measure(lambda:boundary.materialize_canonical(context,b,7,need)[0],
                 lambda:owner.materialize(lease,frame,*args,packed_limit_bytes=need)[0],w.tobytes())
    retained=owner.retained_base_bytes
    owner.invalidate()
    # Same topology, different synthetic state epochs. Candidate must open
    # a new weight digest lease each time and cannot reuse prior state frame.
    rolling=VerifiedBindingOwner(*args)
    def base_epoch(weight,step):
        ctx,_=boundary.fixture_field(weight,b,step,mode,page_neurons=256)
        return boundary.materialize_canonical(ctx,b,step)[0]
    def owner_epoch(weight,step):
        tok=rolling.open_epoch(step,weight,*args)
        pkt=rolling.prepare(tok,weight,mode,*args)
        return rolling.materialize(tok,pkt,*args)[0]
    amortized=paired_epochs(base_epoch,owner_epoch,[weight_at(100+i) for i in range(6)])
    rolling.invalidate()
    # Fresh binding admission on both sides, identical canonical input.
    def original_once():
        binding=bridge.verify_binding(*args)
        ctx,_=boundary.fixture_field(w,binding,7,mode,page_neurons=256)
        return boundary.materialize_canonical(ctx,binding,7)[0]
    def owner_once():
        fresh=VerifiedBindingOwner(*args)
        try:
            tok=fresh.open_epoch(7,w,*args)
            pkt=fresh.prepare(tok,w,mode,*args)
            return fresh.materialize(tok,pkt,*args)[0]
        finally:fresh.invalidate()
    one=vector.paired_measure(original_once,owner_once,w.tobytes())
    return dict(neurons=n,fanout=k,slots=n*k,changed_count=count,changed_ratio=count/(n*k),
                mode="sparse" if mode==adaptive.SPARSE else "dense",
                retained_immutable_base_bytes=retained,packed_coexistence_lower_bound_bytes=need,
                owner_admission_ns_separate=admission_ns,cap_refusal_verified=True,
                repeated_materialization=repeat,amortized_new_state_epochs=amortized,
                fresh_binding_one_shot=one)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    ns=p.parse_args();verify_sources()
    if ns.output.exists():raise FileExistsError("refuse evidence overwrite")
    ns.output.parent.mkdir(parents=True,exist_ok=True);cases=[]
    for n,k in ((1024,4),(1024,8)):
        for ratio in (.01,.8):
            r=measure(n,k,ratio);cases.append(r)
            print(r["slots"],ratio,*(r[x]["median_time_ratio"] for x in
                  ("repeated_materialization","amortized_new_state_epochs","fresh_binding_one_shot")),flush=True)
    report=dict(kind="adaptive_verified_binding_lifecycle_cpu_v1",
                environment=dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__),
                scope="bounded exact checkpoint-boundary synthetic CPU; repeated, new epoch amortized, fresh owner one-shot",
                actual_engine=False,actual_gpu=False,default_change=False,
                original_bridge_encode_validation_retained=True,source_pins_checked_each_use=True,
                cases=cases)
    ns.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
