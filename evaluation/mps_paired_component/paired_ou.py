"""Review-only synthetic resident eager OU candidate; CPU CLI only."""
import os
import sys
import hashlib
import struct
import math
import statistics
import time
import json
from pathlib import Path
from source_pins import PINS

SCOPE = "adelie-sealed-ou-resident-eager-paired-v1"
T, N, PAIRS, CALLS, WARMUP, CAP = 16, 8, 12, 16, 4, 256
RSS_CAP = 512 * 1024 * 1024
WALL_NS = 45 * 10**9
F = struct.Struct("<f")
IDS = (7, 2, 0, 5, 3, 6, 1, 4)


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def verify_sources(root):
    root = Path(root).resolve(strict=True)
    for name, (size, sha, blob) in PINS.items():
        p = root / name
        need(p.is_file() and not p.is_symlink() and p.resolve() == p, "source_path")
        b = p.read_bytes()
        need(len(b) == size and digest(b) == sha, "source_bytes:" + name)
        need(hashlib.sha1(("blob %d\0" % size).encode("ascii")+b).hexdigest() == blob,
             "source_blob:" + name)
    return root


def words(start=0, steps=T):
    need(type(start) is int and type(steps) is int and
         0 <= start < T and 1 <= steps <= T-start, "fixture_range")
    # Invented, reproducible word blocks; no RNG or scientific data.
    return b"".join(hashlib.sha256((SCOPE+":word:%03d" % i).encode()).digest()[:16]
                    for i in range(start*N, (start+steps)*N))


def drive(start=0, steps=T):
    need(type(start) is int and type(steps) is int and
         0 <= start < T and 1 <= steps <= T-start, "fixture_range")
    return b"".join(F.pack((-0.0 if i % 2 == 0 else 0.0) if i % 5 == 0
                           else ((i % 17)-8)/4)
                    for i in range(start*N, (start+steps)*N))


def unpack(raw):
    return tuple(v for (v,) in F.iter_unpack(raw))


def pack(values):
    return b"".join(F.pack(v) for v in values)


def f32(x):
    return F.unpack(F.pack(x))[0]


def oracle(draw_bytes, coef_bytes, drive_bytes):
    need(len(draw_bytes) == len(drive_bytes) == T*N*4 and len(coef_bytes) == 8,
         "oracle_shape")
    z, u = unpack(draw_bytes), unpack(drive_bytes)
    a,b = unpack(coef_bytes)
    need(all(math.isfinite(v) for v in (*z, *u, a, b)), "oracle_finite")
    eta = [0.0]*N
    left, applied = [], []
    for t in range(T):
        left.extend(eta)
        applied.extend(v if t == 0 or e == 0 else f32(v+e)
                       for v,e in zip(u[t*N:(t+1)*N],eta))
        eta = [f32(f32(a*e)+f32(b*v)) for e,v in zip(eta,z[t*N:(t+1)*N])]
    return pack(left), pack(applied), pack(eta)


def make_fixture(n, d, start=0, steps=T, dyadic=False):
    i = n.WordTileIdentity((0x12345678, 0x9abcdef0), 71, 9,
                           digest(SCOPE.encode()), IDS, start, steps)
    raw = words(start, steps)
    w = n.word_tile_sha256(i, raw)
    p = n.capture_host_math_identity(
        implementation_sha256=digest((SCOPE+":fixture").encode()),
        libm_receipt_sha256=digest((SCOPE+":synthetic-no-external-libm-receipt").encode()))
    tile = n.transform_word_tile(i, raw, expected_word_sha256=w, provenance=p)
    if dyadic:
        c = d.make_ou_coefficients(dt_ms=1.0,tau_ms=1/math.log(2),
                                  stationary_std_pA=.25/math.sqrt(.75))
    else:
        c = d.make_ou_coefficients(dt_ms=.5,tau_ms=2.,stationary_std_pA=1.)
    u = drive(start,steps)
    args = dict(expected_identity=i,expected_word_sha256=w,
                expected_normal_sha256=tile.seal_sha256,coefficients=c,
                expected_coefficient_sha256=c.seal_sha256,
                drive_le=u,expected_drive_sha256=digest(u))
    return tile,args,c


def stage(torch, raw, shape, dev):
    need(len(raw) == 4*math.prod(shape), "tensor_byte_count")
    return torch.frombuffer(bytearray(raw),dtype=torch.float32).clone().reshape(shape).to(dev)


def resident(torch, inputs):
    z,coef,u,eta = inputs
    a,b = coef[0],coef[1]
    left,applied = [],[]
    for t in range(T):
        left.append(eta)
        applied.append(u[t] if t == 0 else torch.where(eta == 0,u[t],u[t]+eta))
        p,q = torch.mul(a,eta),torch.mul(b,z[t])
        eta = torch.add(p,q)
    return torch.stack(left),torch.stack(applied),eta


def bits(torch,x,shape,dev):
    need(x.dtype == torch.float32 and x.is_contiguous() and not x.requires_grad
         and tuple(x.shape)==shape and x.device.type==dev, "output_tensor")
    v = x.detach().cpu().reshape(-1).tolist()
    need(all(math.isfinite(a) for a in v),"output_finite")
    return pack(v)


def check(torch,r,expected,dev):
    need(type(r) is tuple and len(r)==3,"output_triple")
    got = tuple(bits(torch,x,s,dev) for x,s in zip(r,((T,1,N),(T,1,N),(1,N))))
    need(got == expected,"output_bits")
    return digest(b"".join(got))


def unchanged(torch,inputs,fixture,dev):
    z,c,u,eta = inputs
    need((bits(torch,z,(T,1,N),dev),bits(torch,c,(2,),dev),
          bits(torch,u,(T,1,N),dev),bits(torch,eta,(1,N),dev))
         == (*fixture,bytes(4*N)),"input_mutation")


def rss():
    # Pure contract tests are collected on Windows, but measured RSS is
    # available only on the explicitly supported Darwin/Linux workers.
    need(sys.platform in ("darwin","linux"),"rss_unsupported_platform")
    try:
        import resource
    except ModuleNotFoundError as exc:
        if exc.name != "resource":
            raise
        raise RuntimeError("rss_resource_unavailable") from exc
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform=="darwin" else peak*1024


class Budget:
    def __init__(self):
        self.start=time.perf_counter_ns()
        self.count={"cpu":0,"mps":0}
    def guard(self,dev=None,increment=0):
        if dev is not None:
            self.count[dev]+=increment
            need(self.count[dev] <= CAP,"invocation_cap")
        need(0 <= time.perf_counter_ns()-self.start <= WALL_NS,"wall_cap")
        need(0 < rss() <= RSS_CAP,"rss_cap")


def sync(torch,dev):
    if dev=="mps":
        torch.mps.synchronize()


def block(torch,inputs,expected,fixture,dev,budget):
    budget.guard(dev,CALLS)
    sync(torch,dev)
    start=time.perf_counter_ns()
    result=[resident(torch,inputs) for _ in range(CALLS)]
    sync(torch,dev)
    elapsed=time.perf_counter_ns()-start
    need(type(elapsed) is int and 0 < elapsed <= WALL_NS,"block_time")
    for r in result:
        check(torch,r,expected,dev)
    unchanged(torch,inputs,fixture,dev)
    budget.guard()
    return elapsed


def summary(pairs):
    need(type(pairs) is list and len(pairs)==PAIRS,"incomplete_pairs")
    for i,p in enumerate(pairs):
        need(type(p) is dict and set(p)=={"order","cpu_ns","mps_ns"},"pair_schema")
        need(p["order"]==("CPU_MPS" if i%2==0 else "MPS_CPU"),"pair_order")
        need(all(type(p[k]) is int and 0<p[k]<=WALL_NS for k in ("cpu_ns","mps_ns")),
             "pair_time")
    def stats(values):
        q1,_,q3=statistics.quantiles(values,n=4,method="inclusive")
        return {"median":statistics.median(values),"q1":q1,"q3":q3}
    return {"cpu_per_call_ns":stats([p["cpu_ns"]/CALLS for p in pairs]),
            "mps_per_call_ns":stats([p["mps_ns"]/CALLS for p in pairs]),
            "paired_cpu_over_mps":stats([p["cpu_ns"]/p["mps_ns"] for p in pairs])}


def public_parity(torch,n,d,budget):
    # Separate untouched accelerator API; no timing or CPU dispatch.
    budget.guard("mps",1)
    target=d._select_device("mps")
    z=d._transfer(pack((0.,-0.,1.)),(1,3),target)
    u=d._transfer(pack((-0.,0.,2.)),(1,3),target)
    out=d._apply_drive(u,z,genesis=False)
    sync(torch,"mps")
    need(bits(torch,out,(1,3),"mps")==pack((-0.,0.,3.)),"later_signed_zero")
    for dyadic in (True,False):
        full,args,c=make_fixture(n,d,dyadic=dyadic)
        expected=oracle(full.draws_le,c.coefficient_bytes_le,args["drive_le"])
        first,a1,_=make_fixture(n,d,0,5,dyadic)
        rest,a2,_=make_fixture(n,d,5,11,dyadic)
        budget.guard("mps",4)
        r=d.run_sealed_ou_device_tile(full,device_name="mps",**args)
        r1=d.run_sealed_ou_device_tile(first,device_name="mps",**a1)
        e1=bits(torch,r1.final_state.eta_pA,(1,N),"mps")
        r2=d.run_sealed_ou_device_tile(rest,device_name="mps",initial_state=r1.final_state,
             expected_initial_state_sha256=r1.final_state.state_sha256,**a2)
        check(torch,(r.eta_left_pA,r.applied_drive_pA,r.final_state.eta_pA),expected,"mps")
        need(bits(torch,r1.eta_left_pA,(5,1,N),"mps")+bits(torch,r2.eta_left_pA,(11,1,N),"mps")==expected[0],"split_left")
        need(bits(torch,r1.applied_drive_pA,(5,1,N),"mps")+bits(torch,r2.applied_drive_pA,(11,1,N),"mps")==expected[1],"split_drive")
        need(bits(torch,r2.final_state.eta_pA,(1,N),"mps")==expected[2]
             and r.final_state.state_sha256==r2.final_state.state_sha256
             and r.final_state.next_tick==r2.final_state.next_tick==T
             and bits(torch,r1.final_state.eta_pA,(1,N),"mps")==e1,"split_state")
        from dataclasses import replace
        bad=replace(r1.final_state,eta_pA=r1.final_state.eta_pA+1.)
        try:
            d.run_sealed_ou_device_tile(rest,device_name="mps",initial_state=bad,
                expected_initial_state_sha256=r1.final_state.state_sha256,**a2)
        except d.DevicePilotError as exc:
            need(str(exc)=="continuation_state_bytes","state_denial_reason")
        else:
            raise RuntimeError("corrupted_state_accepted")
        budget.guard()


def resident_inputs(torch,fixture,dev):
    z,c,u=fixture
    return (stage(torch,z,(T,1,N),dev),stage(torch,c,(2,),dev),
            stage(torch,u,(T,1,N),dev),torch.zeros((1,N),dtype=torch.float32,device=dev))


def cpu_smoke(torch,n,d,budget):
    # Exact CPU workload only, no pair ratio and no claimed macOS cap qualification.
    with torch.no_grad():
        for dyadic in (True,False):
            tile,args,c=make_fixture(n,d,dyadic=dyadic)
            fixture=(tile.draws_le,c.coefficient_bytes_le,args["drive_le"])
            expected=oracle(*fixture)
            inputs=resident_inputs(torch,fixture,"cpu")
            budget.guard("cpu",1)
            check(torch,resident(torch,inputs),expected,"cpu")
            unchanged(torch,inputs,fixture,"cpu")
        budget.guard("cpu",WARMUP)
        for _ in range(WARMUP):
            check(torch,resident(torch,inputs),expected,"cpu")
        for _ in range(PAIRS):
            block(torch,inputs,expected,fixture,"cpu",budget)
    return {"scope":SCOPE,"status":"CPU_SMOKE_ONLY","calls":budget.count,
            "fixture_sha256":digest(b"".join(fixture)),
            "output_sha256":digest(b"".join(expected)),"rss_bytes":rss()}


def paired_candidate(torch,n,d,budget):
    """Unexposed review-only MPS function; independently admitted wrapper required."""
    need(sys.platform=="darwin" and os.uname().machine=="arm64"
         and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="0"
         and os.environ.get("PYTORCH_MPS_FAST_MATH")=="0"
         and torch.backends.mps.is_built() and torch.backends.mps.is_available(),
         "strict_mps_platform")
    with torch.no_grad():
        public_parity(torch,n,d,budget)
        # Both coefficient cases are validated on both resident paths.
        for dyadic in (True,False):
            tile,args,c=make_fixture(n,d,dyadic=dyadic)
            fixture=(tile.draws_le,c.coefficient_bytes_le,args["drive_le"])
            expected=oracle(*fixture)
            inputs={dev:resident_inputs(torch,fixture,dev) for dev in ("cpu","mps")}
            for dev in inputs:
                budget.guard(dev,1)
                check(torch,resident(torch,inputs[dev]),expected,dev)
        for dev in inputs:
            budget.guard(dev,WARMUP)
            for _ in range(WARMUP):
                check(torch,resident(torch,inputs[dev]),expected,dev)
            sync(torch,dev)
        pairs=[]
        for i in range(PAIRS):
            order=("cpu","mps") if i%2==0 else ("mps","cpu")
            p={"order":"_".join(order).upper()}
            for dev in order:
                p[dev+"_ns"]=block(torch,inputs[dev],expected,fixture,dev,budget)
            pairs.append(p)
    return {"scope":SCOPE,"status":"CANDIDATE_COMPONENT_ONLY","pairs":pairs,
            "summary":summary(pairs),"calls":budget.count,"rss_bytes":rss(),
            "fixture_sha256":digest(b"".join(fixture)),"output_sha256":digest(b"".join(expected))}


def bounded_receipt(result,budget):
    budget.guard()
    result=dict(result,worker_wall_ns=time.perf_counter_ns()-budget.start)
    raw=json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":"))
    need(len(raw.encode("ascii"))<=16*1024,"receipt_cap")
    return raw


def verify_imports(root,modules):
    # Provider source is pinned but supplied-word input must not invoke it.
    need("core.dynamics.stochastic_innovation_words" not in modules,"unexpected_word_generator_import")
    expected={"core":"core/__init__.py",
              "core.dynamics":"core/dynamics/__init__.py",
              "core.dynamics.stochastic_normal_innovations":"core/dynamics/stochastic_normal_innovations.py",
              "core.dynamics.stochastic_sealed_ou_device":"core/dynamics/stochastic_sealed_ou_device.py"}
    for mod,name in expected.items():
        need(mod in modules,"missing_expected_import:"+mod)
        path=getattr(modules[mod],"__file__",None)
        need(type(path) is str and name in PINS,"import_origin:"+mod)
        need(Path(path).resolve()==root/name,"import_origin:"+mod)


def main():
    # CPU only; no CLI hardware path. Check dependencies once; no installation.
    need(len(sys.argv)==3 and sys.argv[1]=="--cpu-smoke","cpu_only_cli")
    budget=Budget()
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]="0"
    os.environ["PYTORCH_MPS_FAST_MATH"]="0"
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    need(torch.get_num_threads()==torch.get_num_interop_threads()==1,"thread_cap")
    root=verify_sources(sys.argv[2])
    sys.path.insert(0,str(root))
    from core.dynamics import stochastic_normal_innovations as n, stochastic_sealed_ou_device as d
    verify_imports(root,sys.modules)
    print(bounded_receipt(cpu_smoke(torch,n,d,budget),budget))


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ImportError,FileNotFoundError) as e:
        print(json.dumps({"scope":SCOPE,"status":"HOLD","reason":str(e)[:200]}))
        raise SystemExit(1)
