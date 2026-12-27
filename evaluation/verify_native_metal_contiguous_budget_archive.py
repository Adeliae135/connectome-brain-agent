"""Require independently observed actual 65K evidence from the exact tested tree.

The source and raw digest guard archive integrity, not provider signatures.
Publication review must independently check the recorded external observation.
No old archive, CPU proof, or 4K smoke result can satisfy this check.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
REPORT="evaluation/results/native_metal_contiguous_budget_65k_qc.json"
MANIFEST="evaluation/results/native_metal_contiguous_budget_65k_manifest.json"


def _plain(root,name):
    p=root/name
    if p.is_symlink() or not p.is_file():
        raise ValueError("pending actual 65K capture: "+name)
    return p.read_bytes()


def read_capture(root):
    manifest=json.loads(_plain(root,MANIFEST))
    raw=_plain(root,REPORT)
    if manifest.get("schema")!="native_metal_contiguous_budget_external_capture_v1":
        raise ValueError("unrecognized capture schema")
    source=manifest["source"]
    for field in ("commit","tree"):
        if not isinstance(source.get(field),str) or not re.fullmatch(r"[0-9a-f]{40}",source[field]):
            raise ValueError("invalid measured source "+field)
    if manifest["report"]!={"path":REPORT,"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}:
        raise ValueError("raw capture digest/bytes mismatch")
    capture=manifest["capture"]
    clean={"commit":source["commit"],"tree":source["tree"],"status_porcelain":""}
    if not (capture.get("before_checkout")==clean and capture.get("after_checkout")==clean
            and capture.get("status_argv")==["git","status","--porcelain=v1","--untracked-files=all","--ignore-submodules=none"]
            and type(capture.get("exit_code")) is int and capture["exit_code"]==0
            and capture.get("observed_actual_mps") is True
            and capture.get("fallback")=="0" and capture.get("fast_math")=="0"
            and capture.get("provider") and capture.get("hardware")
            and capture.get("argv")==["python","-m","evaluation.native_metal_contiguous_budget_benchmark",
                                      "--neurons","65536","--output",capture.get("external_output")]
            and isinstance(capture.get("external_output"),str) and capture["external_output"].startswith("/")):
        raise ValueError("incomplete independently observed execution/checkout record")
    report=json.loads(raw)
    return manifest,report


def verify_source(root,source):
    def git(*args):
        return subprocess.check_output(["git","--no-replace-objects",*args],cwd=root,
                                       stderr=subprocess.PIPE)
    commit=source["commit"]
    if git("rev-parse","--verify",commit+"^{tree}").decode().strip()!=source["tree"]:
        raise ValueError("measured tree mismatch")
    git("merge-base","--is-ancestor",commit,"HEAD")
    if git("status","--porcelain=v1","-z","--untracked-files=all","--ignore-submodules=none"):
        raise ValueError("tested checkout not clean")
    changed=set(git("diff","--no-ext-diff","--no-textconv","--no-renames",
                    "--ignore-submodules=none","--name-only","-z",commit,"HEAD","--"
                    ).decode().split("\0"))-{""}
    if changed!={REPORT,MANIFEST}:
        raise ValueError("tested tree differs beyond exact evidence pair: "+str(sorted(changed)))
    for name in (REPORT,MANIFEST):
        if not git("ls-tree","HEAD","--",name).startswith(b"100644 blob "):
            raise ValueError("nonregular evidence path: "+name)
        # Evidence must be new; never replace an earlier capture.
        if git("ls-tree",commit,"--",name):
            raise ValueError("evidence file was already in measured source")


def require_performance_selection(report):
    if report.get("selection")!={"selected":"contiguous","qualified":True,
                                 "min_gain":1.05,"min_wins":4}:
        raise ValueError("actual 65K capture complete but candidate unqualified; preserve evidence and leave unmerged")


def verify(root=ROOT):
    if not __debug__:
        raise RuntimeError("qualification requires normal Python assertions")
    manifest,report=read_capture(root)
    verify_source(root,manifest["source"])
    from evaluation.native_metal_contiguous_budget_benchmark import validate_report
    if report["environment"]["github_sha"] is not None or report["environment"]["github_run_id"] is not None:
        raise ValueError("not the described independent external capture")
    validate_report(report,65536)
    require_performance_selection(report)
    print("Actual 65K measurement passes original performance criteria; this is not default promotion.")
    print("External capture validated on the exact tested source plus evidence pair.")


if __name__=="__main__":
    verify()
