"""Source-only candidate launcher; external independent one-use reservation required.

A public workflow can validate admission bytes but cannot prevent a second
manual dispatch by itself. The coordinator must atomically reserve and
consume before the first dispatch, then reconcile exact run/job identity.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
import time
from importlib import metadata, util

SCOPE="adelie-sealed-ou-resident-eager-paired-v1"
REPO="Adeliae135/connectome-brain-agent"
REPO_ID=1499208929
TARGET="19ff95f1519c5ab039504d04bc201d691a461721"
WORKFLOW=".github/workflows/native-sealed-ou-mps-paired-v1.yml"
REL="evaluation/mps_paired_component"
LOCK="wheels-darwin-arm64.txt"
LOCK_SHA="4f703ebe982ec62209d50a9e76d652e22f463d8b753192abd60119ebf247770b"
CPU_RECEIPT="0b7bcbad308a0e2c4971d963e8bd87310ee87cd2d4c9ad5423715f033f07e004"
PINS={"paired_ou.py":"be0fc4b673e5dda35a89db452791e9e6e7a00aca5c07cb61227a8c43493fed88",
      "source_pins.py":"9fe7cbc32f62bc07c0f08b7ebc434c14d40199842bbe92f21243c7c0938a6b19",
      "test_paired_ou.py":"d13831459ecce7bd776edd432b366d855817430b2f7e87217f1bbb3cf4457b02",
      "test_launch_paired.py":"980c93746c948efb216196c4525a8ed42d83eacdea30c1a666a89dadd3a1e20d",LOCK:LOCK_SHA}
WHEEL_BYTES=143260952
MAX_RECEIPT=16*1024
HEX64=re.compile(r"[0-9a-f]{64}\Z")
HEX40=re.compile(r"[0-9a-f]{40}\Z")
ROW=re.compile(r"([a-z0-9-]+)==([0-9.]+) --hash=sha256:([0-9a-f]{64}) # ([A-Za-z0-9_.-]+\.whl)\Z")
FLAGS={"PYTORCH_ENABLE_MPS_FALLBACK":"0","PYTORCH_MPS_FAST_MATH":"0",
       "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
       "VECLIB_MAXIMUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}


def need(ok,reason):
    if not ok:
        raise RuntimeError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def blob(raw):
    return hashlib.sha1(("blob %d\0"%len(raw)).encode("ascii")+raw).hexdigest()


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)


def bytes_at(p,max_bytes=1024*1024):
    need(p.is_file() and not p.is_symlink() and p.resolve()==p and p.stat().st_size<=max_bytes,"bounded_file")
    return p.read_bytes()


def verify_candidate_surface(candidate):
    # Only the exact flat candidate roster may exist, even untracked.
    need(candidate.is_dir() and not candidate.is_symlink() and candidate.resolve()==candidate,
         "candidate_directory")
    entries=list(candidate.iterdir())
    need({x.name for x in entries}==set(PINS)|{"launch_paired.py"},"candidate_extra_or_missing")
    for x in entries:
        need(x.is_file() and not x.is_symlink() and x.resolve()==x,"candidate_path")


def verify_checkout_import_surface(reference):
    # Inspect immediate import-relevant directories, not an entire repository.
    # The actual worker imports only the isolated eight-file copy below.
    shadow={name.casefold() for name in sys.stdlib_module_names}
    shadow.update(("torch","numpy","paired_ou","source_pins"))
    for name in ("","core","core/dynamics","core/_legacy"):
        p=reference/name
        if name=="core/_legacy" and not p.exists() and not p.is_symlink():
            continue
        need(p.is_dir() and not p.is_symlink() and p.resolve()==p,"reference_import_directory")
        for x in p.iterdir():
            low=x.name.casefold()
            need(low!="__pycache__" and not low.endswith(".pyc"),"reference_cached_bytecode")
            if not name:
                # A root package/module with these names could shadow Python
                # or verified dependencies if accidentally added to sys.path.
                stem=low.split(".",1)[0]
                if x.is_dir() or x.is_symlink() or low.endswith((".py",".so",".pyd")):
                    need(stem not in shadow,"reference_shadow_module:"+stem)


def load_pinned_module(name,path,sha,package=False):
    # Explicit path and byte pin before execution; bypass SourceFileLoader's
    # bytecode cache entirely. No candidate or reference root in sys.path.
    need(name not in sys.modules,"preloaded_module:"+name)
    need(digest(bytes_at(path))==sha,"module_sha:"+name)
    spec=util.spec_from_file_location(name,path,submodule_search_locations=[str(path.parent)] if package else None)
    need(spec is not None and spec.loader is not None and spec.origin==str(path),"module_spec:"+name)
    module=util.module_from_spec(spec)
    need(module.__file__==str(path) and module.__spec__.origin==str(path),"module_origin:"+name)
    raw=bytes_at(path)
    need(digest(raw)==sha,"module_recheck:"+name)
    sys.modules[name]=module
    try:
        exec(compile(raw,str(path),"exec",dont_inherit=True,optimize=0),module.__dict__)
        need(sys.modules.get(name) is module and module.__file__==str(path)
             and module.__spec__.origin==str(path),"module_origin_after:"+name)
        if "." in name:
            parent,child=name.rsplit(".",1)
            need(parent in sys.modules,"module_parent:"+name)
            setattr(sys.modules[parent],child,module)
    except BaseException:
        sys.modules.pop(name,None)
        raise
    return module


def load_candidate(candidate):
    verify_candidate_surface(candidate)
    pins=load_pinned_module("source_pins",candidate/"source_pins.py",PINS["source_pins.py"])
    paired=load_pinned_module("paired_ou",candidate/"paired_ou.py",PINS["paired_ou.py"])
    need(paired.PINS is pins.PINS and len(pins.PINS)==8,"source_pins_identity")
    return paired


def pristine_reference_copy(reference,work,paired):
    # New private bounded source closure; no broad repository import path.
    paired.verify_sources(reference)
    root=work/"reference-source"
    root.mkdir(mode=0o700)
    for name,(size,sha,expected_blob) in paired.PINS.items():
        raw=bytes_at(reference/name)
        need(len(raw)==size and digest(raw)==sha and blob(raw)==expected_blob,"reference_copy_pin")
        dest=root/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as f:
            f.write(raw)
    verify_pristine_reference(root,paired)
    return root


def verify_pristine_reference(root,paired):
    # Exact known directory/file graph of the 8-file import closure.
    expect_files=set(paired.PINS)
    # Manifest keys are Git/POSIX paths even on a Windows test host.
    expect_dirs={parent.as_posix() for name in expect_files for parent in PurePosixPath(name).parents
                 if parent.as_posix()!="."}
    need(root.is_dir() and root.resolve()==root and not root.is_symlink(),"isolated_reference_root")
    for directory in {".",*expect_dirs}:
        parent=root/directory
        need(parent.is_dir() and not parent.is_symlink() and parent.resolve()==parent,
             "isolated_reference_directory")
        allowed={PurePosixPath(x).name for x in expect_files|expect_dirs
                 if PurePosixPath(x).parent.as_posix()==directory}
        entries=list(parent.iterdir())
        need({x.name for x in entries}==allowed,"isolated_reference_extra_or_missing")
        for p in entries:
            rel=p.relative_to(root).as_posix()
            need(not p.is_symlink() and p.resolve()==p and
                 ((rel in expect_files and p.is_file()) or (rel in expect_dirs and p.is_dir())),
                 "isolated_reference_entry")
    paired.verify_sources(root)


def source_checkout(p,expected):
    actual=subprocess.check_output(["git","-C",str(p),"rev-parse","HEAD"],text=True,timeout=8).strip()
    need(actual==expected,"checkout_revision")
    dirty=subprocess.check_output(["git","-C",str(p),"status","--porcelain"],text=True,timeout=8)
    need(not dirty.strip(),"checkout_dirty")


def validate_admission(a,raw_sha,event_sha,workflow_raw,launcher_raw):
    need(type(a) is dict,"admission_object")
    exact={"scope":SCOPE,"repo":REPO,"repo_id":REPO_ID,"event_sha":event_sha,
           "target_commit":TARGET,"ref":"refs/heads/main","workflow_path":WORKFLOW,
           "workflow_sha256":digest(workflow_raw),"workflow_blob":blob(workflow_raw),
           "launcher_sha256":digest(launcher_raw),"source_pins":PINS,
           "wheel_bytes":WHEEL_BYTES,"cpu_smoke_receipt_sha256":CPU_RECEIPT,
           "run_limit":1,"retry_allowed":False,"runner":"macos-15",
           "job_timeout_minutes":8,"worker_timeout_seconds":45}
    need(set(a)==set(exact)|{"claim_nonce","workflow_id"},"admission_fields")
    # bool/int equality in Python must not admit malformed types.
    for key,value in exact.items():
        need(type(a[key]) is type(value) and a[key]==value,"admission_value:"+key)
    need(type(a["claim_nonce"]) is str and HEX64.fullmatch(a["claim_nonce"]) is not None,"claim_nonce")
    need(type(a["workflow_id"]) is int and a["workflow_id"]>0,"workflow_id")
    need(type(raw_sha) is str and HEX64.fullmatch(raw_sha) is not None
         and digest(canonical(a).encode("ascii"))==raw_sha,"admission_digest")


def context():
    need(__debug__ and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,
         "strict_python")
    need(sys.version_info[:3]==(3,12,10) and platform.system()=="Darwin"
         and platform.machine()=="arm64","darwin_arm64_python")
    need(all(os.environ.get(k)==v for k,v in FLAGS.items()),"strict_runtime_flags")
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REPOSITORY_ID")==str(REPO_ID)
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_EVENT_NAME")=="workflow_dispatch"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
         and os.environ.get("RUNNER_OS")=="macOS" and os.environ.get("RUNNER_ARCH")=="ARM64",
         "event_environment")
    rev=os.environ.get("GITHUB_SHA","")
    need(HEX40.fullmatch(rev) is not None,"event_sha")
    event=Path(os.environ["GITHUB_EVENT_PATH"]).resolve(strict=True)
    e=json.loads(bytes_at(event))
    need(e["repository"]["id"]==REPO_ID and e["repository"]["private"] is False
         and e["repository"]["visibility"]=="public","public_repository")
    inp=e["inputs"]
    need(set(inp)=={"admission_json","admission_sha256","dispatch_revision"}
         and inp["dispatch_revision"]==rev,"dispatch_revision")
    need(type(inp["admission_json"]) is str and len(inp["admission_json"])<=8192,"admission_size")
    a=json.loads(inp["admission_json"])
    need(canonical(a)==inp["admission_json"],"admission_canonical")
    base=Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    candidate=base/"paired-current"/REL
    reference=base/"paired-reference"
    work=Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)/"sealed-ou-paired-v1"
    need(Path(__file__).resolve()==candidate/"launch_paired.py","launcher_path")
    verify_candidate_surface(candidate)
    verify_checkout_import_surface(candidate.parent.parent)
    verify_checkout_import_surface(reference)
    for name,sha in PINS.items():
        need(digest(bytes_at(candidate/name))==sha,"candidate_pin:"+name)
    validate_admission(a,inp["admission_sha256"],rev,
                       bytes_at(base/"paired-current"/WORKFLOW),bytes_at(candidate/"launch_paired.py"))
    return candidate,reference,work,a,inp["admission_sha256"]


def lock_rows(candidate):
    raw=bytes_at(candidate/LOCK)
    need(digest(raw)==LOCK_SHA,"lock_pin")
    rows={}
    names=set()
    for line in raw.decode("ascii").splitlines():
        m=ROW.fullmatch(line);need(m is not None,"lock_row")
        package,ver,sha,filename=m.groups()
        need(package not in names and filename not in rows,"duplicate_wheel")
        names.add(package);rows[filename]=(package,ver,sha)
    need(len(rows)==16,"wheel_count")
    return rows


def wheelhouse(candidate,work):
    rows=lock_rows(candidate)
    w=work/"wheelhouse"
    files=list(w.iterdir())
    need(len(files)==16 and {p.name for p in files}==set(rows),"wheel_filenames")
    need(sum(p.stat().st_size for p in files)==WHEEL_BYTES<=160*1024*1024,"wheel_total")
    for p in files:
        need(p.is_file() and not p.is_symlink() and p.resolve()==p,"wheel_path")
        with p.open("rb") as f:
            need(hashlib.file_digest(f,"sha256").hexdigest()==rows[p.name][2],"wheel_digest")
    print("reviewed_wheels=16 exact_bytes="+str(WHEEL_BYTES))


def norm(s):
    return re.sub(r"[-_.]+","-",s).lower()


def worker(candidate,reference,work,a,admission_sha):
    # -S prevents .pth execution; add the one verified isolated wheel root.
    lib=work/"venv"/"lib"/"python3.12"/"site-packages"
    need(Path(sys.executable)==work/"venv"/"bin"/"python","worker_executable")
    need(lib.resolve()==lib and lib.is_dir(),"wheel_root")
    need(not any("site-packages" in x or "dist-packages" in x for x in sys.path),"ambient_packages")
    sys.path.append(str(lib))
    expected={norm(row[0]):row[1] for row in lock_rows(candidate).values()}
    actual={}
    for dist in metadata.distributions(path=[str(lib)]):
        name=norm(dist.metadata["Name"])
        need(name not in actual and Path(dist.locate_file("")).resolve()==lib,"distribution_origin")
        actual[name]=dist.version
    need(set(actual)==set(expected)|{"pip"} and all(actual[k]==v for k,v in expected.items())
         and re.fullmatch(r"[0-9.]+",actual["pip"]) is not None,"installed_closure")
    need("torch" not in sys.modules,"preimport_torch")
    p=load_candidate(candidate)
    budget=p.Budget()
    root=work/"reference-source"
    verify_pristine_reference(root,p)
    import torch
    need(torch.__version__=="2.16.0" and Path(torch.__file__).resolve().is_relative_to(lib),
         "torch_origin_version")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    need(torch.get_num_threads()==torch.get_num_interop_threads()==1,"thread_cap")
    need(torch.backends.mps.is_built() and torch.backends.mps.is_available(),"actual_mps_required")
    for mod,name,package in (("core","core/__init__.py",True),
                              ("core.dynamics","core/dynamics/__init__.py",True)):
        load_pinned_module(mod,root/name,p.PINS[name][1],package)
    n_name="core/dynamics/stochastic_normal_innovations.py"
    d_name="core/dynamics/stochastic_sealed_ou_device.py"
    n=load_pinned_module("core.dynamics.stochastic_normal_innovations",root/n_name,p.PINS[n_name][1])
    d=load_pinned_module("core.dynamics.stochastic_sealed_ou_device",root/d_name,p.PINS[d_name][1])
    p.verify_imports(root,sys.modules)
    result=p.paired_candidate(torch,n,d,budget)
    p.verify_imports(root,sys.modules)
    need(result["calls"]=={"cpu":198,"mps":207},"exact_call_counts")
    result.update(admission_sha256=admission_sha,run_id=int(os.environ["GITHUB_RUN_ID"]),
                  run_attempt=1,event_sha=a["event_sha"],source_commit=TARGET,
                  wheel_lock_sha256=LOCK_SHA,wheel_bytes=WHEEL_BYTES,exact_source_count=8,
                  python=platform.python_version(),torch=torch.__version__,threads=1,
                  fallback=0,fast_math=0,mps_available=True,skips=0,
                  benchmark_kind="resident_eager_cpu_vs_mps_component_only",
                  production_api_speedup_claim=False,scientific_fit_claim=False)
    print(p.bounded_receipt(result,budget))


def hw(key):
    value=subprocess.check_output(["/usr/sbin/sysctl","-n",key],text=True,timeout=8).strip()
    need(re.fullmatch(r"[A-Za-z0-9 .,_+()/-]{1,100}",value) is not None,"hardware_field")
    return value


def supervise(candidate,reference,work,a,admission_sha):
    before=time.monotonic_ns()
    fields={"model":hw("hw.model"),"chip":hw("machdep.cpu.brand_string"),
            "macos":platform.mac_ver()[0],"architecture":platform.machine()}
    # Single worker process, no fallback or retry. On timeout subprocess.run
    # kills and waits for the child; outer Actions job has an 8-minute cap.
    paired=load_candidate(candidate)
    pristine_reference_copy(reference,work,paired)
    exe=work/"venv"/"bin"/"python"
    cp=subprocess.run([str(exe),"-I","-S","-B",str(candidate/"launch_paired.py"),"worker"],
                      capture_output=True,timeout=45,check=False)
    elapsed=time.monotonic_ns()-before
    need(cp.returncode==0 and cp.stderr==b"" and len(cp.stdout)<=MAX_RECEIPT,"worker_result")
    r=json.loads(cp.stdout)
    need(r["status"]=="CANDIDATE_COMPONENT_ONLY" and r["admission_sha256"]==admission_sha
         and r["calls"]=={"cpu":198,"mps":207} and len(r["pairs"])==12
         and r["rss_bytes"]<=512*1024*1024 and r["worker_wall_ns"]<=45*10**9,"worker_receipt")
    need(r["skips"]==0 and r["fallback"]==0 and r["fast_math"]==0,"worker_flags")
    r.update(fields,supervisor_elapsed_ns=elapsed,workflow_id=a["workflow_id"],
             claim_nonce=a["claim_nonce"])
    raw=canonical(r)
    need(len(raw.encode("ascii"))<=MAX_RECEIPT,"receipt_cap")
    print(raw)


def main():
    need(len(sys.argv)==2 and sys.argv[1] in ("preflight","wheelhouse","worker","supervise"),"mode")
    candidate,reference,work,a,admission_sha=context()
    mode=sys.argv[1]
    if mode=="preflight":
        source_checkout(candidate.parent.parent,a["event_sha"])
        source_checkout(reference,TARGET)
        paired=load_candidate(candidate)
        paired.verify_sources(reference)
        lock_rows(candidate)
        print("preflight_exact_sources=8 admission_sha256="+admission_sha)
    elif mode=="wheelhouse":
        wheelhouse(candidate,work)
    elif mode=="worker":
        worker(candidate,reference,work,a,admission_sha)
    else:
        supervise(candidate,reference,work,a,admission_sha)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as exc:
        # No partial performance receipt is emitted.
        print("HOLD_PAIRED_COMPONENT:"+type(exc).__name__,file=sys.stderr)
        raise SystemExit(1)
