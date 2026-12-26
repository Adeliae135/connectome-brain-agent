import os, signal, subprocess, sys
script = r'''
set -eu
SOURCE=3e004165800a2caa8f7a8ba7590fa866475220cc
git fetch --no-tags origin "$SOURCE"
git checkout --detach "$SOURCE"
test "$(git rev-parse HEAD)" = "$SOURCE"
mkdir -p artifacts
sysctl -n machdep.cpu.brand_string
sysctl -n hw.ncpu
sysctl -n hw.memsize
python3 -m venv .venv
.venv/bin/python -c 'import subprocess,sys; subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","numpy","psutil","pytest","torch==2.16.0"],check=True,timeout=100)'
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 CONNECTOME_NATIVE_TEST_DEVICE=mps
.venv/bin/python -c 'import torch; assert torch.backends.mps.is_available() and hasattr(torch.mps,"compile_shader"); x=torch.arange(8,device="mps",dtype=torch.float32); y=(x*x).sum(); torch.mps.synchronize(); assert y.item()==140; print("MPS_TENSOR_EXECUTION=PASS",flush=True)'
.venv/bin/python -c 'import json,subprocess,os; from pathlib import Path; r={"source_head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"source_tree":subprocess.check_output(["git","rev-parse","HEAD^{tree}"],text=True).strip(),"circle_workflow":os.environ.get("CIRCLE_WORKFLOW_ID"),"circle_build_num":os.environ.get("CIRCLE_BUILD_NUM"),"circle_branch":os.environ.get("CIRCLE_BRANCH"),"cpu":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),"memsize":int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),"logical_cpu_count":int(subprocess.check_output(["sysctl","-n","hw.ncpu"],text=True))}; Path("artifacts/m4pro-manifest.json").write_text(json.dumps(r,indent=2)+"\n"); print("SOURCE_MANIFEST",json.dumps(r),flush=True)'
.venv/bin/python -m pytest -q tests/test_native_metal_direct_bool_spikes.py
.venv/bin/python -m evaluation.native_metal_direct_bool_spikes --neurons 65536 --output artifacts/m4pro-direct-bool-spikes.json
.venv/bin/python -c 'import json; from evaluation.native_metal_direct_bool_spikes import validate_report; d=json.load(open("artifacts/m4pro-direct-bool-spikes.json")); validate_report(d,65536); print("M4PRO_DIRECT_BOOL_SPIKES",json.dumps({"timing":d["timing"],"paired":d["paired"],"selection":d["selection"]}),flush=True)'
'''
process = subprocess.Popen(["/bin/bash", "-c", script], start_new_session=True)
try:
    status = process.wait(timeout=330)
except subprocess.TimeoutExpired:
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()
    print("Hard 330-second free-resource limit reached", flush=True)
    sys.exit(124)
sys.exit(status)
