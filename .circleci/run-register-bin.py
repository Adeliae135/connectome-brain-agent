import os, signal, subprocess, sys, time
script = r"""
set -eu
SOURCE=08399456fde7a5ba491f82d906c557573d1e6b05
TREE=5c28e4f87a0b53e52e270de156b1b4ad51825e9a
git fetch --no-tags origin "$SOURCE"
git checkout --detach "$SOURCE"
test "$(git rev-parse HEAD)" = "$SOURCE"
test "$(git rev-parse HEAD^{tree})" = "$TREE"
test "$(git hash-object evaluation/native_metal_learning_chunk.py)" = "46c062a9a9e3581b5c261e34d0964ce45b35d019"
test "$(git hash-object evaluation/metal_register_bin_projection.py)" = "8aaef40fa82ba96b52d72fd32dd16e2dcd46716f"
test "$(git hash-object evaluation/native_metal_register_bin_benchmark.py)" = "d2686ac1b142f988fbad2403a609ea3a0d792b45"
test "$(git hash-object tests/test_metal_register_bin_projection.py)" = "cf157104d1a7a7045f0c329143e02b6ebd57eeec"
BRAND="$(sysctl -n machdep.cpu.brand_string)"
case "$BRAND" in *"M4 Pro"*) ;; *) echo "Unexpected Mac resource; stopping"; exit 1;; esac
uname -m
sw_vers
echo "$BRAND"
sysctl -n hw.ncpu
sysctl -n hw.memsize
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check numpy psutil pytest torch==2.16.0
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0
.venv/bin/python -c 'import torch; assert torch.backends.mps.is_available() and hasattr(torch.mps,"compile_shader"); x=torch.arange(8,device="mps",dtype=torch.float32); torch.mps.synchronize(); assert (x*x).sum().item()==140; print("MPS_TENSOR_EXECUTION=PASS",flush=True)'
.venv/bin/python -c 'import json,subprocess,os; from pathlib import Path; r={"source_head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"source_tree":subprocess.check_output(["git","rev-parse","HEAD^{tree}"],text=True).strip(),"circle_workflow":os.environ.get("CIRCLE_WORKFLOW_ID"),"circle_build_num":os.environ.get("CIRCLE_BUILD_NUM"),"circle_branch":os.environ.get("CIRCLE_BRANCH"),"cpu":subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),"memsize":int(subprocess.check_output(["sysctl","-n","hw.memsize"],text=True)),"logical_cpu_count":int(subprocess.check_output(["sysctl","-n","hw.ncpu"],text=True))}; Path("artifacts/m4pro-manifest.json").write_text(json.dumps(r,indent=2)+"\n"); print("SOURCE_MANIFEST",json.dumps(r),flush=True)'
.venv/bin/python -m unittest discover -s tests -p test_metal_register_bin_projection.py
.venv/bin/python -m evaluation.native_metal_register_bin_benchmark --neurons 262144 --output artifacts/register-bin-m4.json
.venv/bin/python -c 'import json; from evaluation.native_metal_register_bin_benchmark import validate_report; d=json.load(open("artifacts/register-bin-m4.json")); validate_report(d,262144); print("COMPLETE_REGISTER_BIN",json.dumps({"timing":d["timing"],"selection":d["selection"]}),flush=True)'
"""
begin=time.monotonic()
proc=subprocess.Popen(["/bin/bash","-eu","-o","pipefail","-c",script],start_new_session=True)
try:
    result=proc.wait(timeout=265)
except subprocess.TimeoutExpired:
    os.killpg(proc.pid,signal.SIGTERM)
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait(timeout=2)
    print("BOUND_EXPIRED: incomplete experiment, no performance qualification",flush=True)
    sys.exit(124)
print("BOUNDED_COMMAND_ELAPSED_SECONDS",time.monotonic()-begin,flush=True)
sys.exit(result)
