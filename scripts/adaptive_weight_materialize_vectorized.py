"""Opt-in vectorized canonical weight materialization benchmark.

Only immutable snapshots frozen from checked canonical-origin FP32 arrays
are accepted. No runtime, default, bridge v1 wire format or learning change.
The free CPU benchmark distinguishes packed field reconstruction from the
unchanged full validation boundary; not a full engine/GPU performance test.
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
from evaluation import adaptive_exact_field_storage as adaptive
from scripts import procedural_checkpoint_bridge as bridge
from scripts import adaptive_checkpoint_boundary_probe as boundary
from scripts.procedural_connectivity_proof import Spec

ROOT=Path(__file__).resolve().parents[1]
SOURCE_BLOBS={
    "evaluation/adaptive_exact_field_storage.py":"52a5506477135a568e10d0d209d66cee5c010555",
    "scripts/procedural_checkpoint_bridge.py":"3955750cd641716b5d35617e313f338b4ab270a8",
    "scripts/procedural_connectivity_proof.py":"4ed87c7163a0d342b087e2f433b02b7ce8269646",
    "scripts/adaptive_checkpoint_boundary_probe.py":"2c7ff4eb4e589cffd3243fc71b1a27cb44c0bf98",
}
BENCH_SLOTS=(4096,16384)
MAX_BENCH_SLOTS=16384


def verify_source_blobs(root=ROOT):
    for path,expected in SOURCE_BLOBS.items():
        b=(root/path).read_bytes()
        if sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()!=expected:
            raise RuntimeError("vectorized source pin mismatch: "+path)


@dataclass(frozen=True)
class FrozenWeightFrame:
    layout:adaptive.Layout
    mode:int
    count:int
    payload:bytes
    graph_namespace:bytes
    immutable_base_sha256:bytes
    canonical_sha256:bytes
    state_epoch:int
    seal:bytes=b""


def seal(frame):
    # Integrity check is not authentication. The frame is created only
    # from an original canonical validated tensor, never arbitrary live
    # mutable PackedField.default behavior or an untrusted checkpoint.
    l=frame.layout
    meta=json.dumps({"n":l.neurons,"k":l.fanout,"batch":l.batches,"page":l.page_neurons,
                     "mode":frame.mode,"count":frame.count,"step":frame.state_epoch},
                    sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    h=sha256(b"adaptive-vectorized-weight-frame-v1\0"+meta+b"\0")
    for x in (frame.graph_namespace,frame.immutable_base_sha256,frame.canonical_sha256,frame.payload):
        h.update(len(x).to_bytes(8,"little"));h.update(x)
    return h.digest()


def frame_required(frame,packed_limit_bytes=None):
    if type(frame) is not FrozenWeightFrame or type(frame.layout) is not adaptive.Layout:
        raise ValueError("expected exact frozen weight frame")
    l=frame.layout
    if (l.slots>adaptive.MAX_CODEC_SLOTS or type(frame.mode) is not int
            or frame.mode not in (adaptive.SPARSE,adaptive.DENSE)
            or type(frame.count) is not int or not 0<=frame.count<=l.slots
            or type(frame.state_epoch) is not int or not 0<=frame.state_epoch<=2**63-1
            or type(frame.payload) is not bytes):
        raise ValueError("invalid frozen field metadata")
    if any(type(x) is not bytes or len(x)!=32 for x in
           (frame.graph_namespace,frame.immutable_base_sha256,frame.canonical_sha256,frame.seal)):
        raise ValueError("invalid frozen field digests")
    expected=(adaptive.sparse_cost(l,frame.count,4) if frame.mode==adaptive.SPARSE
              else adaptive.dense_cost(l,4))
    if len(frame.payload)!=expected:
        raise ValueError("invalid packed field payload size")
    required=expected+4*l.slots
    # Preserve original packed coexistence lower bound and refuse
    # before reading dense base arrays or allocating a dense result.
    # This is NOT a process/allocator memory cap.
    if packed_limit_bytes is not None:
        if type(packed_limit_bytes) is not int or packed_limit_bytes<0:
            raise ValueError("invalid packed coexistence bound")
        if packed_limit_bytes<required:
            raise MemoryError("insufficient packed weight materialization coexistence lower bound")
    if seal(frame)!=frame.seal:
        raise ValueError("frozen field integrity seal mismatch")
    return required


def vectorized_words(frame,base_bytes,packed_limit_bytes=None):
    """Materialize independent little-endian uint32 words, no float arithmetic."""
    frame_required(frame,packed_limit_bytes)
    l=frame.layout
    if (type(base_bytes) is not bytes or len(base_bytes)!=4*l.slots
            or sha256(base_bytes).digest()!=frame.immutable_base_sha256):
        raise ValueError("immutable FP32 base mismatch")
    base=np.frombuffer(base_bytes,dtype="<u4")
    if frame.mode==adaptive.DENSE:
        words=np.frombuffer(frame.payload,dtype="<u4").copy()
    else:
        # Parse exact packed directory and row widths from stable bounds,
        # never use an unchecked stored shape as an array index.
        dw=adaptive.width(frame.count);db=(l.pages+1)*dw;iw=l.id_bytes
        directory=np.frombuffer(frame.payload,dtype=f"<u{dw}",count=l.pages+1)
        dtype=np.dtype([("id",f"<u{iw}"),("word","<u4")],align=False)
        if dtype.itemsize!=iw+4:raise AssertionError("record alignment changed")
        rows=np.frombuffer(frame.payload,dtype=dtype,offset=db,count=frame.count)
        ids=rows["id"];values=rows["word"]
        if np.any(ids>=l.slots) or np.any(ids[1:]<=ids[:-1]):
            raise ValueError("out-of-range, duplicate or unordered stable IDs")
        # Page directory is not ignored: derive it independently from
        # every actual stable ID, including batch/page-tail boundaries.
        page=((ids//l.edges)*l.pages_per_batch+
              ((ids%l.edges)//l.fanout)//l.page_neurons).astype(np.int64,copy=False)
        counts=np.bincount(page,minlength=l.pages)
        check=np.empty(l.pages+1,dtype=np.uint64);check[0]=0
        np.cumsum(counts,dtype=np.uint64,out=check[1:])
        if not np.array_equal(directory,check):
            raise ValueError("sparse page directory disagrees with stable IDs")
        index=ids.astype(np.intp,copy=False)
        if np.any(base[index]==values):
            raise ValueError("redundant default bit record")
        words=base.copy()
        words[index]=values
    if int(np.count_nonzero(words!=base))!=frame.count:
        raise ValueError("canonical changed-bit count differs")
    if sha256(words.tobytes()).digest()!=frame.canonical_sha256:
        raise ValueError("canonical FP32 bit digest mismatch")
    return words


def _freeze_canonical_origin(context,weight,binding,step):
    # Private helper used only when the original canonical tensor is
    # available and fixture_field constructed the bound payload from it.
    # The immutable sealed snapshot deliberately does not retain or trust
    # an arbitrary mutable Python default callable for later decoding.
    if (type(context) is not boundary.BoundaryFixtureField or context.state_epoch!=step
            or context.graph_namespace!=boundary.namespace(binding)):
        raise ValueError("origin context binding mismatch")
    field=context.field;l=field.layout
    if (l.neurons,l.fanout,l.batches,field.size)!=(
            binding.spec.n,binding.spec.fanout,binding.batch,4):
        raise ValueError("origin shape mismatch")
    base=boundary.immutable_base(binding)
    if context.base_sha256!=sha256(base).digest():
        raise ValueError("origin immutable base mismatch")
    # Original canonical array was already checked by fixture_field. Also
    # require the unchanged original bridge's domain/count proof here.
    record=bridge.encode_weights(weight,binding,step)
    raw=bridge._le32(weight).ravel().tobytes()
    if record["changed_count"]!=field.count:
        raise ValueError("origin changed count mismatch")
    frame=FrozenWeightFrame(l,field.mode,field.count,bytes(field.payload),
          context.graph_namespace,context.base_sha256,sha256(raw).digest(),step)
    frame=replace(frame,seal=seal(frame))
    actual=vectorized_words(frame,base)
    if actual.tobytes()!=raw:
        raise ValueError("frozen packet does not reconstruct exact original canonical bits")
    return frame,base


def prepare_from_canonical(weight,binding,step,mode,page_neurons=256):
    # No new public engine path. In a future production design a frozen
    # packet would need an independently validated ownership lifecycle.
    context,_=boundary.fixture_field(weight,binding,step,mode,page_neurons)
    frame,base=_freeze_canonical_origin(context,weight,binding,step)
    return context,frame,base


def fast_materialize_canonical(frame,binding,step,packed_limit_bytes=None):
    if (type(frame) is not FrozenWeightFrame or type(frame.layout) is not adaptive.Layout
            or type(step) is not int or frame.state_epoch!=step or frame.graph_namespace!=boundary.namespace(binding)):
        raise ValueError("frozen boundary namespace or logical step mismatch")
    l=frame.layout
    if (l.neurons,l.fanout,l.batches)!=(binding.spec.n,binding.spec.fanout,binding.batch):
        raise ValueError("frozen boundary layout mismatch")
    required=frame_required(frame,packed_limit_bytes)
    base=boundary.immutable_base(binding)
    bits=vectorized_words(frame,base,packed_limit_bytes)
    weight=bridge._array_from_bits(bits,binding.shape)
    # Preserve original finite/nonnegative/inhibitory bounds, topology
    # regeneration, count and v1 codec validation. No raw payload insert.
    record=bridge.encode_weights(weight,binding,step)
    if record["changed_count"]!=frame.count:
        raise ValueError("v1 changed-bit count mismatch")
    if sha256(bridge._le32(weight).ravel().tobytes()).digest()!=frame.canonical_sha256:
        raise ValueError("canonical FP32 export differs")
    return weight,required


def baseline_hot_words(context):
    # Exact hot enumeration expression in the original #540 boundary.
    # It does not perform the full boundary's pre/post original validation.
    l=context.field.layout
    words=b"".join(context.field.values())
    if len(words)!=4*l.slots:
        raise ValueError("canonical FP32 size mismatch")
    return np.frombuffer(words,dtype="<u4").copy()


def _fixture(neurons,fanout,changed,mode,seed=7301):
    if neurons*fanout>adaptive.MAX_CODEC_SLOTS:raise ValueError("bounded fixture only")
    spec=Spec(neurons,max(1,min(neurons-1,7*neurons//8)),fanout,seed)
    arrays=bridge.generated_arrays(spec)
    binding=bridge.verify_binding(spec,"a"*64,1,arrays)
    base=np.broadcast_to(bridge._le32(arrays[4]),binding.shape).ravel().copy()
    eligible=np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())
    if not 0<=changed<=len(eligible):raise ValueError("changed count exceeds admissible weights")
    ids=np.random.default_rng(seed+17).choice(eligible,size=changed,replace=False)
    raw=base.copy()
    raw[ids]=0x80000000 # exact signed-zero storage stress; original base > 0
    weight=bridge._array_from_bits(raw,binding.shape)
    context,frame,base_bytes=prepare_from_canonical(weight,binding,7,mode)
    return weight,binding,context,frame,base_bytes


class FastMaterializationFixtures(unittest.TestCase):
    def test_source_blobs(self):
        verify_source_blobs()

    def test_both_modes_counts_signed_zero_and_independent_output(self):
        # Bounded kernel/whole-boundary proof, not timed.
        for count in (0,1,19,20,21,30):
            for mode in (adaptive.SPARSE,adaptive.DENSE):
                w,b,c,f,base=_fixture(14,3,count,mode)
                required=len(f.payload)+4*f.layout.slots
                before=f.payload
                with self.assertRaises(MemoryError):fast_materialize_canonical(f,b,7,required-1)
                self.assertEqual(before,f.payload)
                baseline,_=boundary.materialize_canonical(c,b,7,required)
                candidate,n=fast_materialize_canonical(f,b,7,required)
                self.assertEqual(n,required)
                bridge.assert_tree_exact(w,baseline)
                bridge.assert_tree_exact(w,candidate)
                self.assertEqual(int(np.count_nonzero(bridge._le32(candidate)==0x80000000)),count)
                candidate.reshape(-1)[0]=np.float32(1)
                again,_=fast_materialize_canonical(f,b,7,required)
                bridge.assert_tree_exact(w,again)
                self.assertEqual(before,f.payload)

    def test_corrupt_seal_binding_epoch_and_base_refused(self):
        w,b,c,f,base=_fixture(14,3,5,adaptive.SPARSE)
        with self.assertRaises(ValueError):fast_materialize_canonical(f,b,8)
        for field in ("graph_namespace","immutable_base_sha256"):
            bad=replace(f,**{field:b"\0"*32});bad=replace(bad,seal=seal(bad))
            with self.assertRaises(ValueError):fast_materialize_canonical(bad,b,7)
        raw=bytearray(f.payload);raw[-1]^=1
        with self.assertRaisesRegex(ValueError,"seal"):vectorized_words(replace(f,payload=bytes(raw)),base)
        with self.assertRaises(ValueError):vectorized_words(f,base[:-1]+b"\0")

    def test_sparse_structural_guards_even_after_reseal(self):
        w,b,c,f,base=_fixture(14,3,5,adaptive.SPARSE)
        db=c.field.directory_bytes;rb=c.field.sparse_record_bytes
        def forged(payload):
            x=replace(f,payload=bytes(payload));return replace(x,seal=seal(x))
        bad=bytearray(f.payload);bad[0]=1
        with self.assertRaisesRegex(ValueError,"directory"):vectorized_words(forged(bad),base)
        bad=bytearray(f.payload);bad[db:db+4]=(f.layout.slots).to_bytes(4,"little")
        with self.assertRaisesRegex(ValueError,"stable IDs"):vectorized_words(forged(bad),base)
        bad=bytearray(f.payload);bad[db+rb:db+rb+4]=bad[db:db+4]
        with self.assertRaisesRegex(ValueError,"stable IDs"):vectorized_words(forged(bad),base)
        ident=int.from_bytes(f.payload[db:db+4],"little")
        bad=bytearray(f.payload);bad[db+4:db+8]=base[ident*4:ident*4+4]
        with self.assertRaisesRegex(ValueError,"default"):vectorized_words(forged(bad),base)
        bad=bytearray(f.payload);bad[db+4:db+8]=(0x3f800000).to_bytes(4,"little")
        with self.assertRaisesRegex(ValueError,"canonical FP32 bit digest"):vectorized_words(forged(bad),base)

    def test_current_v1_wire_and_unchanged_sections(self):
        b,arrays=bridge.fixture_binding()
        w=np.broadcast_to(arrays[4],b.shape).copy()
        ids=np.flatnonzero(~np.broadcast_to(arrays[2],b.shape).ravel())[:20]
        w.reshape(-1)[ids]=np.float32(-0.0)
        sections=bridge.fixture_sections(b,w,step=7,three=True)
        canonical_v1=bridge.pack_sections(sections,b,7)
        for mode in (adaptive.SPARSE,adaptive.DENSE):
            ctx,f,base=prepare_from_canonical(w,b,7,mode,page_neurons=4)
            value,_=fast_materialize_canonical(f,b,7)
            circuit,plastic=bridge._section_parts(sections,b,7)
            replaced=bridge._replace_only(sections,circuit,plastic,"weights_nS","weights_nS",value)
            bridge.assert_tree_exact(sections,replaced)
            packed=bridge.pack_sections(replaced,b,7)
            bridge.assert_tree_exact(canonical_v1,packed)
            bridge.assert_tree_exact(sections,bridge.unpack_sections(packed,b,7))

    def test_origin_cannot_accept_invalid_weight_words(self):
        b,arrays=bridge.fixture_binding()
        base=np.broadcast_to(arrays[4],b.shape).copy()
        eligible=np.flatnonzero(~np.broadcast_to(arrays[2],b.shape).ravel())[0]
        inhibited=np.flatnonzero(np.broadcast_to(arrays[2],b.shape).ravel())[0]
        for i,bits in ((eligible,0x7fc0abcd),(eligible,0xbf800000),(inhibited,0x80000000)):
            words=bridge._le32(base).ravel().copy();words[i]=bits
            with self.assertRaises(ValueError):
                prepare_from_canonical(bridge._array_from_bits(words,b.shape),b,7,adaptive.SPARSE)


def paired_measure(before,after,expected_bytes,repeats=5):
    # Both functions return identical shape/type uint32 words or float32
    # canonical bytes. Validation is outside the timing of each sample.
    a=before();b=after()
    if a.tobytes()!=expected_bytes or b.tobytes()!=expected_bytes:
        raise AssertionError("warm exact output mismatch")
    times={"base":[],"candidate":[]};orders=[]
    for i in range(repeats):
        order=("base","candidate") if i%2==0 else ("candidate","base")
        orders.append(list(order))
        for k in order:
            fn=before if k=="base" else after
            start=time.perf_counter_ns();value=fn();elapsed=time.perf_counter_ns()-start
            if value.tobytes()!=expected_bytes:raise AssertionError("timed exact output mismatch")
            if elapsed<=0:raise AssertionError("clock failed")
            times[k].append(elapsed)
    ratios=[a/b for a,b in zip(times["base"],times["candidate"],strict=True)]
    median_ratio=statistics.median(times["base"])/statistics.median(times["candidate"])
    median_paired=statistics.median(ratios);wins=sum(x>1 for x in ratios)
    qualifies=median_ratio>=1.05 and median_paired>=1.05 and wins>=4
    return dict(times_ns=times,sample_order=orders,paired_time_ratios=ratios,
                median_time_ratio=median_ratio,median_paired_ratio=median_paired,
                faster_pairs=wins,qualified=qualifies,comparison_count=repeats,
                exact_bytes_verified=True)


def measure_condition(n,k,ratio):
    slots=n*k
    if slots not in BENCH_SLOTS or slots>MAX_BENCH_SLOTS:
        raise ValueError("benchmark requires bounded predeclared slots")
    count=int(slots*ratio)
    mode=adaptive.SPARSE if ratio<.5 else adaptive.DENSE
    start=time.perf_counter_ns()
    # The preparation time includes original generated graph/binding,
    # canonical-origin field build, candidate freeze/verification. It is
    # explicitly not folded into repeated materialization speed.
    w,b,c,f,base=_fixture(n,k,count,mode)
    preparation_ns=time.perf_counter_ns()-start
    raw=bridge._le32(w).ravel().tobytes()
    required=len(f.payload)+4*slots
    before=f.payload
    try:fast_materialize_canonical(f,b,7,required-1)
    except MemoryError:pass
    else:raise AssertionError("candidate accepted insufficient cap")
    try:boundary.materialize_canonical(c,b,7,required-1)
    except MemoryError:pass
    else:raise AssertionError("baseline accepted insufficient cap")
    if f.payload!=before or c.field.payload!=before:raise AssertionError("cap changed field")
    hot=paired_measure(lambda:baseline_hot_words(c),
                       lambda:vectorized_words(f,base,required),raw)
    full=paired_measure(lambda:boundary.materialize_canonical(c,b,7,required)[0],
                        lambda:fast_materialize_canonical(f,b,7,required)[0],w.tobytes())
    return dict(neurons=n,fanout=k,slots=slots,changed_count=count,changed_ratio=count/slots,
                resident_mode="sparse" if mode==adaptive.SPARSE else "dense",
                packed_payload_bytes=len(f.payload),canonical_weight_bytes=len(raw),
                packed_coexistence_lower_bound_bytes=required,preparation_ns_not_in_timings=preparation_ns,
                exact_bits=True,cap_refusal_both=True,hot_reconstruction=hot,full_original_validation_boundary=full)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    ns=p.parse_args()
    verify_source_blobs()
    if ns.output.exists():raise FileExistsError("refuse evidence overwrite")
    ns.output.parent.mkdir(parents=True,exist_ok=True)
    results=[]
    for n,k in ((1024,4),(2048,8)):
        for ratio in (.01,.8):
            r=measure_condition(n,k,ratio);results.append(r)
            print(n,k,ratio,r["hot_reconstruction"]["median_time_ratio"],
                  r["full_original_validation_boundary"]["median_time_ratio"],flush=True)
    report=dict(kind="adaptive_vectorized_canonical_materialization_cpu_micro_v1",
                environment={"python":platform.python_version(),"platform":platform.platform(),
                             "numpy":np.__version__},
                scope="bounded repeated canonical-origin CPU packed reconstruction and full original bridge validation boundary, not engine or GPU",
                actual_gpu=False,actual_engine=False,production_memory=False,default_change=False,
                source_base="f3734e103cba0e71e4047dbbb5cdfd5043b2485b",source_blobs=SOURCE_BLOBS,
                prepare_excluded=True,qualification=dict(minimum_ratio=1.05,minimum_faster_pairs=4),
                cases=results)
    ns.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
