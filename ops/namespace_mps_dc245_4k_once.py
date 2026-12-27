"""Prospective 4K correctness-only Namespace M4 capture. Run only after separate root authorization.
Never provisions, changes a plan, retries, runs 65K, or measures speed.
"""
from __future__ import annotations
import hashlib,json,math,os,platform,re,signal,subprocess,sys,tarfile,time
from datetime import datetime,timezone
from pathlib import Path
COMMIT="dc24539e9d40c7ae86c7326466435a4b0a8921a8"
TREE="8739bd60e197aa7c0e52fae3906cab6ede987b62"
BASE="e557d5db85cfba32d3b80251523dfd964706c077"
ATTRS_BLOB="a25216bc0bc0cdc2f9272c95e754ef07edd2ccec"
REMOTE="https://github.com/Adeliae135/connectome-brain-agent.git"
ROOT=Path("/private/tmp/adelie-mps-serial-split-dc245-proof4k")
EXTERNAL_SECONDS=420
REQUIRED={4096:3377528832}
MODULE="evaluation.native_metal_serial_split_projection_benchmark"
SOURCE_SHA256={'core/__init__.py': 'ff3c54ed3ba22926143ef9d1056ec6c6ee9fb88a24c6781152f60f234a25b792', 'core/_legacy/delayed_pair_stdp.py': '19e86a015bfcf3eb6de2004b768b3056fa0bc6374c3dcd0a4b99412af1bfe849', 'core/_legacy/delayed_three_factor_stdp.py': '3563a3b9136590ca1494d0c73090783ca60e8aaf9041249c5eeb3f41769c594f', 'core/_legacy/heterogeneous_adex_circuit.py': 'b0263aeee443184bb08ac66bd9fa8b49de2ac3bde22a4fba6777cd9855d1c980', 'core/_legacy/prepared_heterogeneous_circuit.py': '06e42f639cb05e9901653a6f0f6dabccb902c58e6d97dd6780732614d80fbb3c', 'core/connectivity/sparse_connectivity.py': '3263d27be789448cea3a35eba486a9e752561185fd804f2a505e9dd87f38e05f', 'core/dynamics/adaptive_dynamics.py': '71828349d3927f8a1e23d73a9eb377eef96aaba09762db5a7a8655ced074ad9d', 'core/dynamics/heterogeneous_adex_circuit.py': '8a4c1d6b631e41ae2641cb55a0962eebf0aacd5c99630b817240c41241c740e2', 'core/execution/prepared_heterogeneous_circuit.py': '9dcc0e05b4e9193ddc504217d5db40324a642092739d25e0670ca9b1cdc0e762', 'core/plasticity/delayed_pair_stdp.py': 'bdfaf645baccdc156fc26d927ded561a99a2f99a42bddd7db0e7b93b4f8d368d', 'core/plasticity/delayed_three_factor_stdp.py': '2094665ef10e0a6af16fbaac8e22d6df0b948336977bcc78cc1b8364414a285e', 'evaluation/heterogeneous_circuit_benchmark.py': 'e524dc6b812a9dfd01ac35f7220f21fbbc22606051db70fd6d89c49aec5f0197', 'evaluation/heterogeneous_learning_benchmark.py': '39323c7a57e7f557a7783536b152dad2d87134d4a6da870733e6e563fa05b816', 'evaluation/heterogeneous_learning_scaling.py': 'c16383a6e203b9e41171165235bddb1d8cddbd80c341891e70d9a194d70339ea', 'evaluation/matched_neural_step_benchmark.py': '30c4f5035c04537ea5bdd0fbe7a67dba338d83d33482d2854467e6a83e8e92d1', 'evaluation/metal_contiguous_budget.py': 'f05bbb001e932a4d805773c04d71842a0374d6fe7010dca86dc81d9290a09264', 'evaluation/metal_serial_split_learning_projection.py': 'f345a168bc24763ad65610672b44b7f673e71ad5b11e0b2f305dc719ccb3eb4f', 'evaluation/native_cuda_dynamic_projection.py': '49903c704995ec62938eea90a199048979d3357e94f6613efd591b31909c5bac', 'evaluation/native_cuda_learning_chunk.py': 'bf885e16a29d522f063117f1083de36665579089e83f529135a7c189b2bcc0da', 'evaluation/native_cuda_learning_scale_benchmark.py': '0635429b3884fe789678ebc3e2c6e532fa268356ab767d98d0a6e090f1c041d8', 'evaluation/native_cuda_scaled_shard.py': 'd49792629468c79bf9478ebf14ee6962e37f95ce90e9a32b15b9ef07ef562ffb', 'evaluation/native_incoming_circuit.py': 'c71c45b5a40651a386d8769b8342aea144ba1b77999cd32191276a0f15bcbf93', 'evaluation/native_metal_combined_scale.py': '80ae86c69b1f00ea4eceac88882b0eabda5b2074fd0896b11e030e5a61ccd6ac', 'evaluation/native_metal_contiguous_budget.py': '5824b4c1411b001ad4c31df4e26494aae85a83c5f7fb582416c3d278ad64dec6', 'evaluation/native_metal_contiguous_budget_benchmark.py': 'de1293ccef24c585c73a925447825a90903c82361a0e994b61851e25984cf559', 'evaluation/native_metal_gpu_drive.py': '8a4927804d758511f35644e95b95d8da89ea272d1ecf634947fdccb8f1193c86', 'evaluation/native_metal_launch_geometry.py': 'db950a61fe0a5996886810bc703d36fc4d997f60e705c9eeaa6fc7b3487242a8', 'evaluation/native_metal_learning_chunk.py': '1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c', 'evaluation/native_metal_learning_profile.py': 'fc9d46e39ac251d317f876f9bcab5ba8c4744497f96ff47c269cf8b3fe64e226', 'evaluation/native_metal_serial_split_projection.py': '60fe1ee2861bd22da671650544c152ca323486a8cdd0654d995100220a60af19', 'evaluation/native_metal_streamed_drive.py': '7c2402203ae123a8e44e59857e6de765811ded5af6b5d8684d09e6dda7bb1e75', 'evaluation/native_metal_tiled_horizon.py': '6635539a344fb7fee2972138a64ccd213433933cddb7755cc75c0e10f6c94ec2', 'evaluation/native_metal_tiled_validation.py': 'ee9fa8864ded84268a719dc5838170840c8d35ac7d4e2c57a4b163316b519c0f', 'evaluation/native_metal_vector_output.py': '8c714a001811692e9a056c9213ab562b1ae26155a578dbd9318c4a11e902d110'}
CANDIDATE_FILES={'docs/MPS_SERIAL_SPLIT_LEARNING_PROJECTION.md': {'sha256': '2c7c9f9ead1bc43eac79c2d7178f31b87b4a726c8eb62118055474458c764944', 'git_blob_sha1': 'a845bfb9c0d0b4b7cdec42883b746fb08fb70377', 'bytes': 9628}, 'evaluation/metal_serial_split_learning_projection.py': {'sha256': 'f345a168bc24763ad65610672b44b7f673e71ad5b11e0b2f305dc719ccb3eb4f', 'git_blob_sha1': '8bb10d45fa345e9ceefa0ac64a8e5703de881659', 'bytes': 10443}, 'evaluation/native_metal_serial_split_projection.py': {'sha256': '60fe1ee2861bd22da671650544c152ca323486a8cdd0654d995100220a60af19', 'git_blob_sha1': 'a39bf9316f093a9b1e5ab96bee180e1e4321ae2d', 'bytes': 3423}, 'evaluation/native_metal_serial_split_projection_benchmark.py': {'sha256': '999e73cc409d2a576b3a4ef9b586b3d7b042650d37140a140a286e90f160298d', 'git_blob_sha1': '5971f4a202d75a4181509a0355eb3531b2e9b904', 'bytes': 19960}, 'tests/test_metal_serial_split_learning_projection.py': {'sha256': '27fb7885abc1935af2e238d1a8c24b370c6419f2ab0f198efb4d949b8f7ec5ac', 'git_blob_sha1': '6eddc3b4eed1dabde1db5cd262e1d10542dd8ae8', 'bytes': 16913}}

class Refusal(RuntimeError): pass

def sha(raw): return hashlib.sha256(raw).hexdigest()
def descriptor(path):
    raw=path.read_bytes();return {"bytes":len(raw),"sha256":sha(raw)}
def write_json(path,obj):
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)

def verify_checkout(repo):
    def git(*args):return subprocess.check_output(("git","-C",str(repo),*args),text=True,timeout=10).strip()
    state={"commit":git("rev-parse","HEAD"),"tree":git("rev-parse","HEAD^{tree}"),
        "status_porcelain":git("status","--porcelain=v1","--untracked-files=all","--ignore-submodules=none"),
        "attrs_blob":git("rev-parse","HEAD:.gitattributes")}
    if state!={"commit":COMMIT,"tree":TREE,"status_porcelain":"","attrs_blob":ATTRS_BLOB}:
        raise Refusal("exact clean isolated checkout mismatch")
    for path,expected in SOURCE_SHA256.items():
        if sha((repo/path).read_bytes())!=expected:raise Refusal("source SHA drift: "+path)
    for path,row in CANDIDATE_FILES.items():
        data=(repo/path).read_bytes()
        blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
        if {"bytes":len(data),"sha256":sha(data),"git_blob_sha1":blob}!=row:
            raise Refusal("candidate byte drift: "+path)
    return state

def hardware():
    # Do not record device/account IDs or whole system_profiler output.
    if platform.system()!="Darwin" or platform.machine()!="arm64":
        raise Refusal("actual arm64 macOS required")
    def check(argv,limit=15):return subprocess.check_output(argv,text=True,timeout=limit).strip()
    brand=check(["sysctl","-n","machdep.cpu.brand_string"])
    logical=int(check(["sysctl","-n","hw.logicalcpu"]))
    mem=int(check(["sysctl","-n","hw.memsize"]))
    display=check(["system_profiler","SPDisplaysDataType"],30)
    chip=[x.strip() for x in display.splitlines() if re.match(r"\s*Chipset Model:",x)]
    metal=[x.strip() for x in display.splitlines() if re.match(r"\s*Metal(?: Support)?:",x)]
    result={"model":brand,"logical_cpu_count":logical,"guest_ram_bytes":mem,
        "architecture":platform.machine(),"macos_version":platform.mac_ver()[0],
        "display_chipset":chip,"metal_support":metal}
    if (brand!="Apple M4 Pro (Virtual)" or logical!=6 or mem!=15032385536
            or not any("Apple Paravirtual device" in x for x in chip)
            or not metal or any("unsupported" in x.lower() or "not supported" in x.lower() for x in metal)):
        raise Refusal("exact requested M4 Pro Virtual / 6 vCPU / 14 GiB / Metal not established")
    return result

PROBE="""import json,platform,sys
from pathlib import Path
import torch,numpy,psutil
assert __debug__ and torch.__version__=="2.16.0"
assert torch.backends.mps.is_built() and torch.backends.mps.is_available()
assert hasattr(torch.mps,"compile_shader")
x=torch.ones(8,dtype=torch.float32,device="mps");y=x+1
torch.mps.synchronize()
assert y.device.type=="mps" and bool((y.cpu()==2).all())
del x,y
torch.mps.synchronize();torch.mps.empty_cache()
Path(sys.argv[1]).write_text(json.dumps({"python":platform.python_version(),"torch":torch.__version__,"numpy":numpy.__version__,"psutil":psutil.__version__,"mps_built":True,"mps_available":True,"actual_mps_operation":True,"compile_shader_available":True,"host_available_bytes":int(psutil.virtual_memory().available),"mps_recommended_bytes":int(torch.mps.recommended_max_memory()),"mps_driver_allocated_bytes":int(torch.mps.driver_allocated_memory())},indent=2,sort_keys=True)+chr(10))"""

PREFLIGHT="""import json,sys
from pathlib import Path
from evaluation.native_metal_serial_split_projection_benchmark import verify_benchmark_sources,preflight_serial_split
assert __debug__
verify_benchmark_sources()
n=int(sys.argv[1]);expected=int(sys.argv[2]);d=preflight_serial_split(n)
Path(sys.argv[3]).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+chr(10))
assert d["required_bytes"]==expected and d["native_state_limit"]==10000000
assert d["state_allowed"] and d["allowed"]
assert min(d["host_available_bytes"],d["mps_recommended_bytes"]-d["mps_driver_allocated_bytes"])>=expected"""

VALIDATE="""import hashlib,json,sys
from pathlib import Path
from evaluation.native_metal_serial_split_projection_benchmark import verify_benchmark_sources,validate_report,SOURCE_SHA256
assert __debug__
verify_benchmark_sources()
n=int(sys.argv[1]);required=int(sys.argv[2]);path=Path(sys.argv[3]);raw=path.read_bytes();d=json.loads(raw)
validate_report(d,n)
assert d["status"]=="complete" and d["preflight"]["required_bytes"]==required
assert d["source_sha256"]==SOURCE_SHA256 and d["environment"]["mps_available"] is True
assert d["environment"]["device_type"]=="mps" and d["private_extra_guard"]=="passed"
assert d["native_exact_checkpoint"]=="passed" and d["default_change"] is False
assert n==4096 and d["scope"]=="correctness_only"
assert d["selection"]=={"selected":"base","qualified":False,"reason":"correctness_only"}
assert not any(k in d for k in ("timing","native_calls","paired","sample_orders"))
Path(sys.argv[4]).write_text(json.dumps({"status":"VALIDATED_COMPLETE","neurons":n,"required_bytes":required,"raw_bytes":len(raw),"raw_sha256":hashlib.sha256(raw).hexdigest(),"selection":d["selection"],"scope":d["scope"],"source_sha256":d["source_sha256"]},sort_keys=True,indent=2,allow_nan=False)+chr(10))"""

# These are operational refusal/cleanup cutoffs, NOT measured run times,
# not a changed benchmark workload, and not a provider duration entitlement.
# Time measured from observed provider creation timestamp, not terminal-ready.
START_BY=60
SETUP_BY=160
PREFLIGHT_BY=175
BENCHMARK_BY=255
VALIDATE_BY=275
PACKAGE_BY=300
STAGE_LIMITS={
    "hardware":15,"git-init":5,"git-fetch":30,"git-checkout":10,
    "pin-check":15,"venv":20,"install":60,"hardware-torch-probe":15,
    "pin-check-before":15,"4k-preflight":15,"4k-benchmark":80,
    "4k-validate":15,"pin-check-after":15,
}
def parse_creation(value):
    t=datetime.fromisoformat(value.replace("Z","+00:00"))
    if t.utcoffset()!=timezone.utc.utcoffset(t):
        raise Refusal("provider UTC timestamp required")
    e=time.time()-t.timestamp()
    if not math.isfinite(e) or e<0 or e>START_BY:
        raise Refusal("missed creation-to-bootstrap admission or clock mismatch")
    return e

def main(created):
    if sys.version_info[:2]!=(3,14) or not __debug__:
        raise Refusal("previously verified normal python3.14 required")
    elapsed_at_start=parse_creation(created)
    start=time.monotonic()
    def age():return elapsed_at_start+time.monotonic()-start
    ROOT.mkdir(exist_ok=False,mode=0o700)
    capture=ROOT/"capture";capture.mkdir();logs=ROOT/"logs";logs.mkdir()
    repo=ROOT/"repo";repo.mkdir();venv=ROOT/"venv"
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1",PYTHONOPTIMIZE="0",
               PYTORCH_ENABLE_MPS_FALLBACK="0",PYTORCH_MPS_FAST_MATH="0",
               PIP_NO_INPUT="1",PIP_DISABLE_PIP_VERSION_CHECK="1",
               PIP_CONFIG_FILE=os.devnull)
    for k in ("PYTORCH_MPS_HIGH_WATERMARK_RATIO","PYTORCH_MPS_LOW_WATERMARK_RATIO",
              "PYTORCH_MPS_PREFER_METAL","PYTORCH_MPS_LOG_PROFILE_INFO","PYTORCH_MPS_TRACE_SIGNPOSTS",
              "PIP_EXTRA_INDEX_URL","PIP_TRUSTED_HOST","PIP_FIND_LINKS"):
        env.pop(k,None)
    staged=[]
    manifest={"schema":"namespace_mps_serial_split_dc245_4k_only_v1",
        "source":{"commit":COMMIT,"tree":TREE,"base":BASE,"attrs_blob":ATTRS_BLOB},
        "source_sha256_pins":SOURCE_SHA256,"candidate_files":CANDIDATE_FILES,
        "provider":"Namespace","external_cleanup_deadline_seconds_from_creation":EXTERNAL_SECONDS,
        "provider_creation_utc":created,"creation_to_runner_seconds":elapsed_at_start,
        "cutoffs_seconds_from_creation":{"runner_start":START_BY,"setup":SETUP_BY,
             "preflight":PREFLIGHT_BY,"benchmark":BENCHMARK_BY,
             "validation_and_final_pins":VALIDATE_BY,"package":PACKAGE_BY},
        "stage_max_seconds":STAGE_LIMITS,"stage_results":staged,
        "memory_admission_required_bytes":{"4096":REQUIRED[4096]},
        "state_cap":10000000,"precise_flags":{"fallback":"0","fast_math":"0"},
        "default_change":False,"performance_measurement":False,
        "large_scope_executed":False,"status":"IN_PROGRESS","before_checkout":None,
        "after_checkout":None,"small_gate":None}

    def command(label,argv,cutoff,cwd=ROOT):
        # Reserve termination grace; actual exit must be within stage cutoff.
        remaining=cutoff-age()-8
        if remaining<=0:raise Refusal("stage boundary missed before "+label)
        limit=min(STAGE_LIMITS[label],remaining);file=logs/(label+".log")
        stage={"name":label,"argv":list(map(str,argv)),"timeout_seconds":limit,
               "cutoff_seconds_from_creation":cutoff,"start_age_seconds":age(),
               "exit_code":None,"timed_out":False}
        staged.append(stage);t=time.monotonic()
        print("STAGE",label,"budget",int(limit),flush=True)
        with file.open("xb") as out:
            proc=subprocess.Popen(list(map(str,argv)),cwd=str(cwd),env=env,
                stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                stage["timed_out"]=True
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    proc.wait(timeout=5)
                rc=proc.returncode
        stage.update(exit_code=rc,elapsed_seconds=time.monotonic()-t,
                     end_age_seconds=age(),log=descriptor(file))
        print("STAGE_END",label,rc,flush=True)
        if stage["timed_out"] or age()>cutoff:raise Refusal("hard timeout in "+label)
        if rc!=0:raise Refusal("nonzero stage exit: "+label+" ("+str(rc)+")")

    def pins(label,cutoff):
        path=logs/(label+".json")
        command(label,[sys.executable,"-B",str(Path(__file__).resolve()),
                       "--verify-checkout-only",str(repo),str(path)],cutoff)
        return json.loads(path.read_bytes())

    exit_code=1
    try:
        hwpath=capture/"hardware.json"
        command("hardware",[sys.executable,"-B",str(Path(__file__).resolve()),
                            "--hardware-only",str(hwpath)],SETUP_BY)
        hw=json.loads(hwpath.read_bytes());manifest["hardware"]=hw
        command("git-init",["git","init","-q"],SETUP_BY,repo)
        command("git-fetch",["git","fetch","--depth=1","--no-tags",REMOTE,COMMIT],SETUP_BY,repo)
        command("git-checkout",["git","checkout","--detach","--quiet",COMMIT],SETUP_BY,repo)
        manifest["before_checkout"]=pins("pin-check",SETUP_BY)
        command("venv",[sys.executable,"-m","venv",str(venv)],SETUP_BY)
        py=str(venv/"bin/python")
        command("install",[py,"-m","pip","install","--quiet","--only-binary=:all:",
            "--index-url","https://pypi.org/simple","torch==2.16.0","numpy","psutil"],SETUP_BY)
        command("hardware-torch-probe",[py,"-B","-c",PROBE,str(capture/"torch-probe.json")],SETUP_BY,repo)
        probe=json.loads((capture/"torch-probe.json").read_bytes());manifest["torch_probe"]=probe
        if not probe.get("actual_mps_operation"):raise Refusal("actual MPS operation not established")
        if pins("pin-check-before",SETUP_BY)!=manifest["before_checkout"]:
            raise Refusal("source changed before 4K")
        write_json(capture/"capture-start.json",{"source":manifest["source"],
                   "before_checkout":manifest["before_checkout"],"hardware":hw,
                   "torch_probe":probe,"precise_flags":manifest["precise_flags"],
                   "memory_admission_required_bytes":manifest["memory_admission_required_bytes"],
                   "test_order":["4K correctness only"],"external_cleanup_deadline_seconds_from_creation":EXTERNAL_SECONDS})
        preflight=capture/"4k-preflight.json";out=capture/"4k-raw.json"
        validated=capture/"4k-validator.json"
        command("4k-preflight",[py,"-B","-c",PREFLIGHT,"4096",str(REQUIRED[4096]),str(preflight)],PREFLIGHT_BY,repo)
        command("4k-benchmark",[py,"-B","-m",MODULE,"--neurons","4096","--output",str(out)],BENCHMARK_BY,repo)
        command("4k-validate",[py,"-B","-c",VALIDATE,"4096",str(REQUIRED[4096]),str(out),str(validated)],VALIDATE_BY,repo)
        proof=json.loads(validated.read_bytes())
        if proof["raw_sha256"]!=descriptor(out)["sha256"] or proof["status"]!="VALIDATED_COMPLETE":
            raise Refusal("independent validator receipt mismatch")
        manifest["small_gate"]=proof
        manifest["after_checkout"]=pins("pin-check-after",VALIDATE_BY)
        if manifest["after_checkout"]!=manifest["before_checkout"]:
            raise Refusal("source changed after 4K")
        manifest["status"]="COMPLETE_CORRECTNESS_ONLY"
        exit_code=0
    except BaseException as exc:
        manifest.update(status="BLOCKED_OR_FAILED",error_type=type(exc).__name__,error=str(exc))
        print("STOP",type(exc).__name__,str(exc),flush=True)
    finally:
        # No extra benchmark/repair/late validation; preserve partial evidence.
        # Only small primary artifacts and log digests; not full logs in primary.
        # Parent's independent external cleanup deadline is mandatory.
        manifest["elapsed_operational_wall_seconds"]=time.monotonic()-start
        manifest["creation_age_at_package_seconds"]=age()
        manifest["exit_code"]=exit_code
        files=[p for p in sorted(capture.iterdir()) if p.is_file()]
        if any(p.stat().st_size>2*1024*1024 for p in files):
            raise Refusal("unexpected primary member size; stop/delete")
        manifest["capture_files"]={p.name:descriptor(p) for p in files}
        # Bound optional diagnostics hashing to prevent a giant failed log delaying cleanup.
        manifest["stage_logs"]={p.name:descriptor(p) for p in sorted(logs.iterdir())
            if p.is_file() and p.stat().st_size<=2*1024*1024}
        write_json(capture/"run-manifest.json",manifest)
        primary=ROOT/"capture-primary.tgz"
        with tarfile.open(primary,"x:gz",compresslevel=9) as archive:
            for p in sorted(capture.iterdir()):
                if p.is_file():archive.add(p,arcname=p.name,recursive=False)
        receipt=descriptor(primary)
        print("FINAL_STATUS",manifest["status"],flush=True)
        print("BUNDLE",primary.name,receipt["bytes"],receipt["sha256"],flush=True)
        print("PACKAGE_AGE_SECONDS",age(),flush=True)
        if age()>PACKAGE_BY:print("PACKAGE DEADLINE MISSED: STOP AND DELETE NOW",flush=True)
        print("STOP AND DELETE THIS GUEST AS SOON AS PRIMARY EVIDENCE IS RECOVERED",flush=True)
    return exit_code

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--hardware-only":
        write_json(Path(sys.argv[2]),hardware())
    elif len(sys.argv)==4 and sys.argv[1]=="--verify-checkout-only":
        write_json(Path(sys.argv[3]),verify_checkout(Path(sys.argv[2])))
    elif len(sys.argv)==2:
        raise SystemExit(main(sys.argv[1]))
    else:
        raise SystemExit("provide exact provider creation UTC timestamp")
