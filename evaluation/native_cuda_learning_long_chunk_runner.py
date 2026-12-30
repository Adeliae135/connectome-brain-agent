"""Reproducible long CUDA learning chunk validation runner.

Install the free ninja Python package before invoking on an ephemeral CUDA
runtime. Never allocate a device or install dependencies from this runner.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-device", default="T4")
    p.add_argument("--steps",type=int,choices=(256,512,1024),default=256)
    p.add_argument("--neurons",type=int,choices=(65536,131072),default=65536)
    args = p.parse_args()
    from evaluation.native_learning_long_chunk_plan import conditions
    conditions(args.steps,args.neurons)
    if args.output.exists():raise FileExistsError("refuse to overwrite measurement evidence")
    if not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    device=torch.cuda.get_device_name(0)
    if args.expected_device not in device:raise RuntimeError(f"unexpected CUDA device: {device}")
    tools={name:shutil.which(name) for name in ("ninja","nvcc","g++")}
    print(json.dumps({"cuda_device_name":device,"torch":torch.__version__,"cuda":torch.version.cuda,"tools":tools}),flush=True)
    if not all(tools.values()):raise RuntimeError("CUDA build preflight failed")
    env=dict(os.environ,MAX_JOBS="1",CONNECTOME_NATIVE_COMPILE_TESTS="1",CONNECTOME_NATIVE_TEST_DEVICE="cuda")
    log=args.output.with_suffix(".tests.log")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with log.open("w",encoding="utf-8") as f:
        test=subprocess.run([sys.executable,"-m","pytest","-q","tests/test_native_learning_long_chunk_plan.py",
            "-k",{512:"large",1024:"scale1024"}[args.steps] if args.neurons==131072 else {256:"not extended and not longer and not large and not scale1024",512:"extended",1024:"longer"}[args.steps]],
            env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
    print(log.read_text(encoding="utf-8"),flush=True)
    print("CUDA tests exit:",test.returncode,flush=True)
    if test.returncode:raise RuntimeError("CUDA correctness gate failed; benchmark not started")
    bench_log=args.output.with_suffix(".benchmark.log")
    try:
        with bench_log.open("w",encoding="utf-8") as f:
            bench=subprocess.run([sys.executable,"-m","evaluation.native_cuda_learning_long_chunk_benchmark","--output",str(args.output),"--steps",str(args.steps),"--neurons",str(args.neurons)],
                env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1500)
        print("CUDA benchmark exit:",bench.returncode,flush=True)
    except subprocess.TimeoutExpired:
        print("CUDA benchmark timeout after 1500s",flush=True)
        if args.output.is_file():print("Partial report:",args.output.read_text(encoding="utf-8"),flush=True)
        raise
    finally:print(bench_log.read_text(encoding="utf-8")[-12000:],flush=True)
    if bench.returncode or not args.output.is_file():
        if args.output.is_file():print("Partial report:",args.output.read_text(encoding="utf-8"),flush=True)
        raise RuntimeError("CUDA benchmark failed")
    import hashlib
    from evaluation.native_learning_long_chunk_plan import conditions,expected_counts,methods_for_steps
    raw=args.output.read_bytes();report=json.loads(raw)
    assert report["environment"]["cuda_device_name"]==device and report["status"]=="complete"
    assert report["condition"]==conditions(args.steps,args.neurons) and set(report["parity"])==set(report["timing"])==set(methods_for_steps(args.steps))
    for k,c in expected_counts(args.steps).items():
        assert all(report["native_calls"][k][key]==value for key,value in c.items())
    print("Report SHA256:",hashlib.sha256(raw).hexdigest(),"bytes:",len(raw),flush=True)
    print("Full report:",raw.decode("utf-8"),flush=True)
    print("CUDA native learning long chunk validation finished",flush=True)


if __name__=="__main__":
    main()
