"""Pinned source-level host experiment; not a live Metal execution backend."""
from __future__ import annotations
from hashlib import sha1,sha256
from pathlib import Path
import re

SOURCE_BLOBS={
 "evaluation/native_metal_learning_chunk.py":"13334e7425f590549846c9d47a72f3869233382d",
 "evaluation/metal_contiguous_budget.py":"d72f3d9c034b1e21b46db5b87d1366bd3db5753c",
 "evaluation/native_metal_contiguous_budget.py":"e13c8451bc74b8b25543e04dbf58036b460a28d2",
 "evaluation/native_metal_contiguous_budget_benchmark.py":"f9c61e663db0fbc173471e4d5083388998d75a3c",
 "evaluation/native_metal_streamed_drive.py":"b4801e12f88a60371c1fc0b53254bbe954020d53",
}
BASE_WRAPPER_SHA256="1f7a21e3d818f28e33472a9baeabdd792dbaecf8dbac3e7c71eed4295cc5550c"
BASE_COMMIT="a0e2688e7a40660ca139f03486d712e19eb24060"
# Exact five-row intrinsic dictionary, four delays, contiguous budget.
APPROVED_BASE_SHADER_SHA256={
 4096:"0ef3e9c420199a6337edb9149b6d644831b255e959ece139a5c806d24aa2874b",
 65536:"f741bb11692f37d627d2967207c1f3b7b226104c6aa26782ef914c1cfe5849fb",
 131072:"c042c07a42efb2e487cafb81e8a7e70aaaf52afe52037a66318f01669a11d47c"}
APPROVED_DEFERRED_SHADER_SHA256={
 4096:"8760e240b75a329e1e4e040b4aa76935143da76cd046dce1f2ec7aa16ba655b8",
 65536:"27df5ba034040c998567ce62cdf34ed745c4ef90792d1d7f81ce27b04f5aa0a4",
 131072:"193bf095a31f8fb623b274246f4e087181bee4b522144458947cfbc19ff383d1"}

def verify_pins(root):
    for path,want in SOURCE_BLOBS.items():
        data=(Path(root)/path).read_bytes()
        if sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=want:
            raise RuntimeError("deferred emission reviewed dependency drift: "+path)
    if sha256((Path(root)/"evaluation/native_metal_learning_chunk.py").read_bytes()).hexdigest()!=BASE_WRAPPER_SHA256:
        raise RuntimeError("deferred emission exact wrapper bytes drift")


def plan_chunk(modes):
    """One plan entry per original logical step; final emission always immediate."""
    if not isinstance(modes,(list,tuple)) or not 1<=len(modes)<=1_000_000 or any(
            type(x) is not int or not 0<=x<=2 for x in modes):
        raise ValueError("unsupported exact mode schedule")
    out=[]
    for t,mode in enumerate(modes):
        prior=t>0 and modes[t-1]==1
        immediate=mode!=1 or t==len(modes)-1
        out.append({"step":t,"prior_fused":prior,"emit_immediate":immediate,
                    "update_edge":True,"budget":mode==2})
    assert out[-1]["emit_immediate"] and not out[0]["prior_fused"]
    assert sum(x["prior_fused"] for x in out)==sum(not x["emit_immediate"] for x in out)
    return out


def _once(s,old,new):
    if s.count(old)!=1:raise RuntimeError("deferred emission source anchor changed: "+old[:80])
    return s.replace(old,new,1)


def append_deferred_kernel(source,expected_source_sha256):
    """Add exact helper and fused entrypoint; original shader prefix unchanged.

    expected_source_sha256 must be the approved digest of the original
    dictionary+contiguous source generated from verify_pins-checked code.
    This pure source transform is not a host-runtime dispatch adapter.
    """
    if (expected_source_sha256 not in APPROVED_BASE_SHADER_SHA256.values()
            or not isinstance(source,str) or sha256(source.encode()).hexdigest()!=expected_source_sha256):
        raise RuntimeError("unreviewed base shader source")
    istart=source.index("kernel void integrate_step(")
    pstart=source.index("kernel void emit_project(",istart)
    pend=source.index("inline float clip_local",pstart)
    integrate=source[istart:pstart].strip()
    project=source[pstart:pend].strip()
    if (source.count("kernel void integrate_step(")!=1 or source.count("kernel void emit_project(")!=1
            or "const device int* target_ptr [[buffer(5)]]" not in project
            or "int row=row_base+offset;" not in project
            or "while(g<group)" not in project
            or "int pidx=parameter_ids[i]" not in integrate
            or "device float* post_factor [[buffer(13)]]" not in integrate
            or "const device int* parameter_ids [[buffer(14)]]" not in integrate):
        raise RuntimeError("deferred emission requires exact packed scalar dictionary profile")
    # The helper owns the same argument address spaces, with only device
    # kernel annotations/time pointer replaced by explicit previous index.
    helper=_once(project,"kernel void emit_project(","inline void deferred_emit_project_at(")
    helper=_once(helper,"constant int* time_step [[buffer(11)]],uint tid [[thread_position_in_grid]]",
                        "int t,uint tid")
    helper=re.sub(r"\s*\[\[buffer\(\d+\)\]\]","",helper)
    helper=_once(helper,"int t=time_step[0],i=int(tid);if(i>=n)return;","int i=int(tid);if(i>=n)return;")
    if "[[" in helper or "time_step" in helper:raise RuntimeError("deferred helper residual Metal ABI")
    fused=_once(integrate,"kernel void integrate_step(","kernel void integrate_step_with_prior_emit(")
    sig="uint tid [[thread_position_in_grid]]) {"
    extra="""const device float* prior_weights [[buffer(15)]],
    const device int* prior_ptr [[buffer(16)]],const device int* prior_degree [[buffer(17)]],
    const device int* prior_key [[buffer(18)]],const device int* prior_target_ptr [[buffer(19)]],
    const device uchar* prior_present [[buffer(20)]],constant int* deferred_modes [[buffer(21)]],
    uint tid [[thread_position_in_grid]]) {"""
    fused=_once(fused,sig,extra)
    anchor="int i=int(tid), t=time_step[0]; if(i>=n)return;"
    call="""int i=int(tid), t=time_step[0]; if(i>=n)return;
    // Only exact mode1 previous emission; no pending work crosses a chunk boundary.
    if(t<=0||t>=steps||deferred_modes[t-1]!=1){ok[i]=0;return;}
    deferred_emit_project_at(spikes,prior_weights,prior_ptr,prior_degree,prior_key,
        prior_target_ptr,prior_present,pe,pi,ok,shape,t-1,tid);"""
    fused=_once(fused,anchor,call)
    result=source+"\n\n"+helper+"\n\n"+fused+"\n"
    size=next(n for n,h in APPROVED_BASE_SHADER_SHA256.items() if h==expected_source_sha256)
    if sha256(result.encode()).hexdigest()!=APPROVED_DEFERRED_SHADER_SHA256[size]:
        raise RuntimeError("deferred shader output differs from frozen transform")
    return result
