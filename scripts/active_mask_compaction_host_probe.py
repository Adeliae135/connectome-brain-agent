"""Host-only exact stable active-row compaction screen, not Torch/MPS runtime.

Frozen 16-step synthetic graph/mask fixtures; two equal host operations and
five alternating pairs. Primary gate is E16384, target activity .125, both
selection-only and complete ordered projection. No post-hoc variant tuning.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
import statistics
import time
import unittest

import numpy as np

SOURCE_COMMIT="a815f95eea764206be98bd0edefc26538930a90c"
SOURCE_PINS={
    "core/execution/prepared_heterogeneous_circuit.py":"8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "evaluation/heterogeneous_circuit_benchmark.py":"13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/fused_active_projection_benchmark.py":"94883ddf5702c17d7683a2f129dff5ace3b085ca",
    "evaluation/results/fused_active_cpu_qc.json":"ba8226cd17cf8c0f7a7614f128df6b481cda33de",
    "evaluation/results/fused_active_mps_qc.json":"643dbb8efa1d65e9bf7cb48008e91b6833854fba",
    "evaluation/results/native_cuda_stage_65k_qc.json":"0028b03827278bec68fe672d80500634b1c1d4ce",
}
N_VALUES=(256,1024)
FRACTIONS=(.0037,.125,.5)
STEPS=16
SWEEPS=4
PAIRS=5
MIN_RATIO=1.05
MIN_WINS=4
BASE_SEED=20261227


def exact(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def digest(a):
    h=hashlib.sha256(str(a.dtype).encode()+b"\0"+str(tuple(a.shape)).encode()+b"\0")
    h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Layout:
    neurons:int
    source:np.ndarray
    target:np.ndarray
    delay:np.ndarray
    inhibitory:np.ndarray
    order:np.ndarray
    ptr:np.ndarray
    groups:tuple
    fused:np.ndarray
    period:int


def build_layout(n,pre,post,delay,inh):
    if (type(n) is not int or not 1<=n<=1024 or
        any(a.ndim!=1 or a.shape!=pre.shape for a in (pre,post,delay,inh))
        or pre.dtype!=np.int64 or post.dtype!=np.int64 or delay.dtype!=np.int64 or inh.dtype!=np.bool_
        or pre.size>16384 or np.any(pre<0) or np.any(pre>=n) or np.any(post<0) or np.any(post>=n)
        or np.any(delay<1) or np.any(delay>4)):
        raise ValueError("bounded layout invalid")
    order=np.argsort(pre,kind="stable")
    ptr=np.concatenate((np.zeros(1,np.int64),np.cumsum(np.bincount(pre,minlength=n),dtype=np.int64)))
    group=tuple(sorted(set(zip(delay.tolist(),inh.tolist()))))
    identifiers={g:i for i,g in enumerate(group)}
    fused=np.array([identifiers[(int(d),bool(h))]*n+int(k) for d,h,k in zip(delay,inh,post)],np.int64)
    return Layout(n,pre,post,delay,inh,order,ptr,group,fused,int(delay.max()) if delay.size else 1)


def csr_rows(layout,emitted):
    # Expression/order mirror of the prepared runtime implementation:
    # exact CSR row expansion, then sort by original canonical row.
    active=np.flatnonzero(emitted)
    if active.size==0:return layout.order[:0]
    starts=layout.ptr[active]
    counts=layout.ptr[active+1]-starts
    total=int(counts.sum())
    if total==0:return layout.order[:0]
    owners=np.repeat(np.arange(active.size,dtype=np.int64),counts)
    offsets=np.arange(total,dtype=np.int64)-(counts.cumsum()-counts)[owners]
    selected=layout.order[starts[owners]+offsets]
    return np.sort(selected)


def mask_rows(layout,emitted):
    # One boolean activity byte per canonical edge, then stable ascending
    # row compaction. No sort or source-row expansion required.
    return np.flatnonzero(emitted[layout.source])


def independent_rows(layout,emitted):
    return np.asarray([j for j,i in enumerate(layout.source) if bool(emitted[i])],dtype=np.int64)


def projection(layout,emitted,weights,ring_e,ring_i,step,select):
    flat=np.zeros(len(layout.groups)*layout.neurons,np.float32)
    rows=select(layout,emitted)
    if rows.size:
        np.add.at(flat,layout.fused[rows],weights[rows])
    group=flat.reshape(len(layout.groups),layout.neurons)
    for g,(delay,inhibitory) in enumerate(layout.groups):
        ring=ring_i if inhibitory else ring_e
        ring[(step+delay)%layout.period]+=group[g]
    return flat


def dense_oracle(layout,emitted,weights,ring_e,ring_i,step):
    # Independent chronological canonical rows, including inactive signed
    # zero products, then identical group-to-pending addition order.
    flat=np.zeros(len(layout.groups)*layout.neurons,np.float32)
    for j in range(layout.source.size):
        ix=int(layout.fused[j])
        inc=np.float32(np.float32(emitted[layout.source[j]])*weights[j])
        flat[ix]=np.float32(flat[ix]+inc)
    for g,(delay,inhibitory) in enumerate(layout.groups):
        ring=ring_i if inhibitory else ring_e
        ring[(step+delay)%layout.period]+=flat[g*layout.neurons:(g+1)*layout.neurons]
    return flat


def engineered_weights(rng,steps,edges):
    # Positive finite domain and raw +/-0; heterogeneous values produce
    # order-dependent FP32 rounding without overflow. Values vary by step
    # to check emission-time weight reads, not actual plasticity.
    values=np.array([-0.,0.,2.**-24,2.**-20,.125,.25,.5,.75,1.],np.float32)
    return values[rng.integers(0,len(values),(steps,edges))]


def fixture(n,fraction):
    rng=np.random.default_rng(BASE_SEED+n)
    e=n*16
    pre=rng.integers(0,n,e,dtype=np.int64);post=rng.integers(0,n,e,dtype=np.int64)
    delay=np.arange(e,dtype=np.int64)%4+1;inh=(pre%5)==0
    layout=build_layout(n,pre,post,delay,inh)
    weights=engineered_weights(rng,STEPS,e)
    arng=np.random.default_rng(BASE_SEED+3*n+round(fraction*100000))
    emitted=np.zeros((STEPS,n),np.bool_)
    k=max(1,round(n*fraction))
    for t in range(STEPS):emitted[t,arng.choice(n,k,replace=False)]=True
    return layout,emitted,weights


def start_rings(layout):
    a=np.full((layout.period,layout.neurons),-0.,np.float32)
    b=a.copy()
    # Include existing pending positive cells, plus signed zeros. The
    # projection-stage workload clears actual due slots before emission.
    a[:,::7]=.125;b[:,::11]=.25
    return a,b


def ordered_workload(layout,emitted,weights,select,*,capture=False):
    e,i=start_rings(layout);history=[]
    for t in range(len(emitted)):
        # Mirrors due-slot consumption for stage accounting only, no
        # neuron/learning simulation or biological trace claim.
        e[t%layout.period].fill(0.);i[t%layout.period].fill(0.)
        flat=projection(layout,emitted[t],weights[t],e,i,t,select)
        if capture:history.append((flat.copy(),e.copy(),i.copy()))
    return e,i,history


class HostExactness(unittest.TestCase):
    def test_randomized_stable_rows_and_ordered_full_projection(self):
        rng=np.random.default_rng(88421)
        for n in (2,7,16,31):
            for _ in range(40):
                e=int(rng.integers(0,n*16+1))
                l=build_layout(n,rng.integers(0,n,e,dtype=np.int64),
                    rng.integers(0,n,e,dtype=np.int64),rng.integers(1,5,e,dtype=np.int64),
                    rng.integers(0,2,e).astype(np.bool_))
                # Include no/all spikes, duplicates, missing groups, signed
                # zeros and independent changing emission-time weights.
                emitted=rng.integers(0,2,(5,n)).astype(np.bool_);emitted[0]=False;emitted[1]=True
                weights=engineered_weights(rng,5,e)
                a,b=start_rings(l);c,d=a.copy(),b.copy();x,y=a.copy(),b.copy()
                for step in range(5):
                    expected=independent_rows(l,emitted[step])
                    self.assertTrue(exact(csr_rows(l,emitted[step]),expected))
                    self.assertTrue(exact(mask_rows(l,emitted[step]),expected))
                    for p in (a,b,c,d,x,y):p[step%l.period].fill(0.)
                    ra=projection(l,emitted[step],weights[step],a,b,step,csr_rows)
                    rb=projection(l,emitted[step],weights[step],c,d,step,mask_rows)
                    ref=dense_oracle(l,emitted[step],weights[step],x,y,step)
                    for u,v in ((ra,rb),(ra,ref),(a,c),(a,x),(b,d),(b,y)):self.assertTrue(exact(u,v))
    def test_arbitrary_canonical_order_missing_group_and_signed_zero(self):
        l=build_layout(4,np.array([2,0,2,1,0,3,2],np.int64),
            np.array([1,1,1,1,2,0,1],np.int64),np.array([1,1,1,1,3,3,1],np.int64),
            np.array([0,0,0,0,1,1,0],np.bool_))
        emit=np.array([True,False,True,False])
        a=np.full((3,4),-0.,np.float32);b=a.copy();c=a.copy();d=a.copy()
        w=np.array([1.,2.**-24,2.**-24,-0.,-0.,1.,.5],np.float32)
        self.assertEqual(mask_rows(l,emit).tolist(),[0,1,2,4,6])
        u=projection(l,emit,w,a,b,0,csr_rows);v=projection(l,emit,w,c,d,0,mask_rows)
        for x,y in ((u,v),(a,c),(b,d)):self.assertTrue(exact(x,y))
        self.assertTrue(np.signbit(a[2]).all()) # absent E group slot 2 must be untouched
        self.assertFalse(np.signbit(a[1]).any()) # globally present E slot flush to canonical +0
    def test_invalid_layout_and_empty(self):
        with self.assertRaises(ValueError):build_layout(4,np.array([-1],np.int64),np.array([0],np.int64),
            np.array([1],np.int64),np.array([0],np.bool_))
        l=build_layout(4,np.zeros(0,np.int64),np.zeros(0,np.int64),np.zeros(0,np.int64),np.zeros(0,np.bool_))
        a,b=start_rings(l);before_a,before_b=a.copy(),b.copy()
        f=projection(l,np.ones(4,np.bool_),np.zeros(0,np.float32),a,b,0,mask_rows)
        self.assertEqual(f.size,0);self.assertTrue(exact(a,before_a));self.assertTrue(exact(b,before_b))


def paired(a,b,check,*,offset=0):
    # Single warm pair, then five alternating equal-work pairs. Raw
    # durations and exact parity outside timing, no adaptive repetition.
    x=a();y=b();check(x,y)
    rows=[]
    def timed(fn):
        t=time.perf_counter_ns();value=fn();return value,(time.perf_counter_ns()-t)/1e6
    for i in range(PAIRS):
        order="AB" if (i+offset)%2==0 else "BA"
        if order=="AB":x,ta=timed(a);y,tb=timed(b)
        else:y,tb=timed(b);x,ta=timed(a)
        check(x,y)
        rows.append({"order":order,"csr_ms":ta,"mask_ms":tb,"ratio":ta/tb,"exact":True})
    am=statistics.median(r["csr_ms"] for r in rows);bm=statistics.median(r["mask_ms"] for r in rows)
    ratio=am/bm;paired_ratio=statistics.median(r["ratio"] for r in rows);wins=sum(r["ratio"]>1. for r in rows)
    return {"csr_median_ms":am,"mask_median_ms":bm,"ratio":ratio,"paired_median_ratio":paired_ratio,
            "faster_pairs":wins,"qualified":ratio>=MIN_RATIO and paired_ratio>=MIN_RATIO and wins>=MIN_WINS,
            "raw_pairs":rows}


def measure():
    report={"scope":"NumPy host-equivalent selection and ordered event-delivery stage only; NOT actual Torch CPU/MPS or model speed",
       "source_commit":SOURCE_COMMIT,"source_blobs":SOURCE_PINS,"python":platform.python_version(),
       "numpy":np.__version__,"platform":platform.platform(),"seed":BASE_SEED,"steps":STEPS,
       "sweeps_per_sample":SWEEPS,"pairs":PAIRS,"threshold":{"ratio":MIN_RATIO,"paired_median_ratio":MIN_RATIO,
       "faster_pairs":MIN_WINS},"primary":{"neurons":1024,"edges":16384,"target_fraction":.125,
       "require":"both selection and complete host projection stage"},"rows":[]}
    for num,n in enumerate(N_VALUES):
        for k,fraction in enumerate(FRACTIONS):
            l,emit,w=fixture(n,fraction)
            selected=[independent_rows(l,x) for x in emit]
            def selection(select):
                out=None
                for _ in range(SWEEPS):out=[select(l,x) for x in emit]
                return out
            def check_selection(a,b):
                if not (all(exact(x,y) for x,y in zip(a,selected)) and all(exact(x,y) for x,y in zip(a,b))):
                    raise AssertionError("stable row parity")
            ref=ordered_workload(l,emit,w,csr_rows,capture=True)
            cand=ordered_workload(l,emit,w,mask_rows,capture=True)
            if not all(exact(x,y) for a,b in zip(ref[2],cand[2]) for x,y in zip(a,b)):
                raise AssertionError("complete per-step host projection parity")
            def stage(select):
                out=None
                for _ in range(SWEEPS):out=ordered_workload(l,emit,w,select)
                return out
            def check_stage(a,b):
                if not (exact(a[0],b[0]) and exact(a[1],b[1])):raise AssertionError("ring parity")
            counts=[int(x.size) for x in selected]
            row={"neurons":n,"edges":int(l.source.size),"target_fraction":fraction,"active_sources_per_step":int(emit[0].sum()),
                "activity_mask_sha256":digest(emit),"graph_sha256":{"pre":digest(l.source),"post":digest(l.target),
                    "delay":digest(l.delay),"inhibitory":digest(l.inhibitory),"weights_by_step":digest(w)},
                "actual_selected_counts":counts,"observed_edge_event_fraction":sum(counts)/(STEPS*l.source.size),
                "per_step_ordered_projection_raw_parity":True,
                "logical_mask_scratch_bytes_per_step":int(l.source.size),
                "selection":paired(lambda:selection(csr_rows),lambda:selection(mask_rows),check_selection,offset=num+k),
                "full_host_projection":paired(lambda:stage(csr_rows),lambda:stage(mask_rows),check_stage,offset=num+k)}
            report["rows"].append(row)
    primary=next(r for r in report["rows"] if r["neurons"]==1024 and r["target_fraction"]==.125)
    report["primary_host_plausibility_passed"]=primary["selection"]["qualified"] and primary["full_host_projection"]["qualified"]
    report["decision"]="prepare_actual_CPU_correctness_gate_only" if report["primary_host_plausibility_passed"] else "negative_host_gate_stop_variant"
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path);args=p.parse_args()
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(HostExactness))
    if not tests.wasSuccessful():raise SystemExit(1)
    if args.output:
        r=measure();r["host_tests_passed"]=tests.testsRun
        args.output.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")

if __name__=="__main__":main()
