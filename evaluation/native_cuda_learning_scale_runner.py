"""Reproducible CUDA learning validation runner with explicit compiler preflight.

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
    from evaluation.native_learning_scale_plan import SIZES,CHUNKS,conditions
    p.add_argument("--neurons",type=int,choices=SIZES)
    p.add_argument("--chunk",type=int,choices=CHUNKS)
    p.add_argument("--compact-ablation",action="store_true")
    args = p.parse_args()
    selected=conditions(args.neurons,args.chunk)
    if args.compact_ablation and selected!=conditions(131072,64):
        p.error("compact ablation requires --neurons 131072 --chunk 64")
    if args.output.exists():raise FileExistsError("refuse to overwrite measurement evidence")
    if not torch.cuda.is_available():
        raise RuntimeError("actual CUDA required")
    device = torch.cuda.get_device_name(0)
    if args.expected_device not in device:
        raise RuntimeError(f"unexpected CUDA device: {device}")
    tools = {name: shutil.which(name) for name in ("ninja", "nvcc", "g++")}
    print(json.dumps({"cuda_device_name": device, "torch": torch.__version__,
                      "cuda": torch.version.cuda, "tools": tools}), flush=True)
    if not all(tools.values()):
        raise RuntimeError("CUDA build preflight failed; install missing build prerequisites")
    env = dict(os.environ, MAX_JOBS="1", CONNECTOME_NATIVE_COMPILE_TESTS="1",
               CONNECTOME_NATIVE_TEST_DEVICE="cuda")
    log = args.output.with_suffix(".tests.log")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        test = subprocess.run([sys.executable, "-m", "pytest", "-q",
                               "tests/test_native_cuda_learning_chunk.py","tests/test_native_learning_scale_plan.py"],
                              env=env, stdout=f, stderr=subprocess.STDOUT,
                              timeout=900)
    print(log.read_text(encoding="utf-8"), flush=True)
    print("CUDA tests exit:", test.returncode, flush=True)
    if test.returncode:
        raise RuntimeError("CUDA correctness gate failed; benchmark not started")
    bench_log = args.output.with_suffix(".benchmark.log")
    cmd=[sys.executable,"-m","evaluation.native_cuda_learning_scale_benchmark","--output",str(args.output)]
    if args.neurons is not None:cmd += ["--neurons",str(args.neurons)]
    if args.chunk is not None:cmd += ["--chunk",str(args.chunk)]
    if args.compact_ablation:cmd += ["--compact-ablation"]
    try:
        with bench_log.open("w", encoding="utf-8") as f:
            bench = subprocess.run(cmd,
                                   env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1500)
        print("CUDA benchmark exit:", bench.returncode, flush=True)
    except subprocess.TimeoutExpired:
        print("CUDA benchmark timeout after 1500s",flush=True)
        if args.output.is_file():
            print("Partial report:",args.output.read_text(encoding="utf-8"),flush=True)
        raise
    finally:
        print(bench_log.read_text(encoding="utf-8")[-12000:],flush=True)
    if bench.returncode or not args.output.is_file():
        raise RuntimeError("CUDA benchmark failed")
    import hashlib
    raw = args.output.read_bytes()
    report = json.loads(raw)
    assert report["environment"]["cuda_device_name"] == device
    assert report["status"]=="complete" and report["rows"]
    assert report["selected_conditions"]==selected
    if args.compact_ablation:
        assert report["benchmark_kind"]=="native_cuda_learning_compact_indices_v1"
        assert report["index_load_layout"]["active_bytes"]==2*report["index_load_layout"]["compact_bytes"]
        assert report["index_load_layout"]["roundtrip"]=="exact"
    got=[(r["neurons"],r["chunk"]) for r in report["rows"]+report["skipped"]]
    assert len(got)==len(set(got))==len(selected) and set(got)=={(r["neurons"],r["chunk"]) for r in selected}
    print("Report SHA256:", hashlib.sha256(raw).hexdigest(), "bytes:", len(raw), flush=True)
    print("Full report:", raw.decode("utf-8"), flush=True)
    print("CUDA native learning scale validation finished", flush=True)


if __name__ == "__main__":
    main()
