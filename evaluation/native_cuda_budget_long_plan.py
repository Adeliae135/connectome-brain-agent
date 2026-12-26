"""Bounded plans, admission and evidence gates for the CUDA identity long screen."""
import hashlib
import math
import statistics

N65=65536
N131=131072
FIELDS=("voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA")
NAMES=("base","identity")
TILE=64
REPEATS=5
GIB=1024**3
WRAPPER_BLOB="230c1a831b5d4b47cf229a6de1998c5031e1eba5"
BASE_NAME="connectome_native_cuda_learning_chunk_v1_active"
IDENTITY_NAME=BASE_NAME+"_budget_identity"


def condition_spec(neurons=N65,steps=1024,allow_131k=False):
    if type(neurons) is not int or type(steps) is not int or type(allow_131k) is not bool:
        raise ValueError("explicit bounded integer condition required")
    if ((neurons==N65 and steps in (512,1024) and not allow_131k) or
            (neurons==N131 and steps==512 and allow_131k)):
        return {"neurons":neurons,"edges":16*neurons,"steps":steps,"chunk":steps//2,
                "reference_tile":TILE,"learning":"competitive","dtype":"float32",
                "allow_131k":allow_131k}
    raise ValueError("only 65K 512/1024 or explicitly gated 131K 512 allowed")


def wrapper_blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def deadline_limit(spec,seconds=None):
    cap=600 if spec["allow_131k"] else 900
    if seconds is None:
        return cap
    if type(seconds) is not int or not 60<=seconds<=cap:
        raise ValueError("outside bounded run time")
    return seconds


def admission(spec,original,host,free,total):
    """Require prior conservative plan plus extra reserve against actual free bytes."""
    n,e,t,c=(spec[k] for k in ("neurons","edges","steps","chunk"))
    expected=3*e+5*n
    if (original.get("native_state_elements")!=expected or original.get("native_state_limit")!=10000000
            or type(original.get("state_allowed")) is not bool
            or original["state_allowed"]!=(expected<=original["native_state_limit"])):
        raise ValueError("native state cap or dimensions changed")
    # Match the original conservative planning formula; do not replace it
    # with a smaller estimate based on our tiled verification.
    old_host=n*t*12+n*c*17*4+e*256+512*1024**2
    old_device=n*t*8+n*c*17*4+e*192+512*1024**2
    if original.get("host_estimate_bytes")!=old_host or original.get("device_estimate_bytes")!=old_device:
        raise ValueError("original memory reservation changed")
    if any(type(x) is not int or x<=0 for x in (host,free,total)) or free>total:
        raise ValueError("measured available/resident memory required")
    extra={"second_layout":e*256,"second_native_trace":n*c*17,
           "reference_tile":n*TILE*17,"strict_headroom":(2 if spec["allow_131k"] else 1)*GIB}
    reserve=sum(extra.values())
    need_h,need_d=old_host+reserve,old_device+reserve
    return {"original_plan":original,"additional_reserve":extra,
            "host_available_bytes":host,"cuda_free_bytes":free,"cuda_total_bytes":total,
            "host_required_bytes":need_h,"cuda_required_bytes":need_d,
            "allowed":original["state_allowed"] and host>=need_h and free>=need_d}


def timing_summary(samples,steps):
    if set(samples)!=set(NAMES):
        raise ValueError("expected two matched timing series")
    if any(len(samples[k])!=REPEATS or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in samples[k]) for k in NAMES):
        raise ValueError("incomplete/nonpositive paired timing series")
    ratios=[a/b for a,b in zip(samples["base"],samples["identity"],strict=True)]
    return {"steps_s":{k:steps/statistics.median(samples[k]) for k in NAMES},
            "paired_ratios":ratios,"screen_qualified":statistics.median(ratios)>=1.05 and sum(r>1 for r in ratios)>=4}


def validate_report(d):
    """Strict success gate; incomplete or interrupted reports cannot qualify."""
    if d.get("kind")!="native_cuda_budget_identity_long_v1" or d.get("status")!="complete":
        raise ValueError("not completed bounded identity screen")
    spec=d["condition"]
    n,e,t,c=(spec[k] for k in ("neurons","edges","steps","chunk"))
    if spec!=condition_spec(n,t,spec["allow_131k"]):
        raise ValueError("unexpected condition")
    if d["wrapper_blob"]!=WRAPPER_BLOB or d["native_modules"]!={"base":BASE_NAME,"identity":IDENTITY_NAME}:
        raise ValueError("wrong/stacked binary or source")
    if d["environment"]["device_type"]!="cuda" or not d["environment"]["cuda_available"]:
        raise ValueError("actual CUDA required")
    if d["deadline_seconds"]!=deadline_limit(spec,d["deadline_seconds"]):
        raise ValueError("invalid deadline")
    p=d["preflight"]
    if not p["allowed"] or p!=admission(spec,p["original_plan"],p["host_available_bytes"],
                                       p["cuda_free_bytes"],p["cuda_total_bytes"]):
        raise ValueError("memory admission missing")
    validation=d["validation"]
    expected={"compared_spike_positions":n*t,"compared_analog_positions":4*n*t,
              "native_chunks":t//c,"reference_tiles":t//TILE,"native_signed_outputs_and_checkpoint":"passed",
              "base_restore":"passed","identity_restore":"passed",
              "independent_reference":"passed","candidate_reference_via_exact_native":"passed",
              "spike_mismatches":0,"max_native_pair_trace_bytes":2*n*c*17,
              "max_native_reference_trace_bytes":n*(c+TILE)*17}
    if any(validation.get(k)!=v for k,v in expected.items()):
        raise ValueError("incomplete full-output or reference validation")
    if not (0<validation["spikes"]<=n*t and 0<validation["changed_batch_edges"]<=e
            and validation["checkpoint_tensor_bytes"]>0):
        raise ValueError("no valid full-learning activity")
    errors=validation["max_abs_trace_errors"]
    if set(errors)!=set(FIELDS) or any(not math.isfinite(x) or x<0 for x in errors.values()):
        raise ValueError("invalid reference errors")
    if set(d["threshold"])!=set(NAMES) or any(not (d["threshold"][k]["spikes"]>0 and
          d["threshold"][k]["spike_mismatches"]==0 and d["threshold"][k]["checkpoint"]=="passed") for k in NAMES):
        raise ValueError("threshold parity missing")
    expected_calls={"steps":REPEATS*t,"chunks":REPEATS*(t//c),"last_dispatches":4*c+c//8,
                    "host_calls":1}
    if any(d["native_calls"].get(k)!=expected_calls for k in NAMES):
        raise ValueError("native timed dispatch accounting mismatch")
    if d["sample_orders"]!=[list(NAMES if r%2==0 else NAMES[::-1]) for r in range(REPEATS)]:
        raise ValueError("invalid paired order")
    summary=timing_summary(d["samples_seconds"],t)
    if any(d.get(k)!=v for k,v in summary.items()):
        raise ValueError("invalid timing summary")
    if type(d["profile_requested"]) is not bool:
        raise ValueError("invalid diagnostic flag")
    if d["profile_requested"]:
        dp=d["diagnostic_preflight"]
        if not dp["allowed"] or dp!=admission(spec,dp["original_plan"],dp["host_available_bytes"],dp["cuda_free_bytes"],dp["cuda_total_bytes"]):
            raise ValueError("missing separate diagnostic memory admission")
        q=d["budget_profile"]
        rows=q["rewarded_steps"]
        if [r["step"] for r in rows]!=list(range(5,t,8)) or q["chunk_steps"]!=32 or q["bitwise_full_output_and_checkpoint"]!="passed" or q["checkpoint_restore"]!="passed" or q["long_partition_boundary_checkpoints"]!="passed":
            raise ValueError("incomplete untimed diagnostic")
        for r in rows:
            a,b,ae,be=(r[k] for k in ("identity_targets","scaled_targets","identity_edges","scaled_edges"))
            if any(type(x) is not int or x<0 for x in (a,b,ae,be)) or a+b!=n or ae+be!=e or (a==0 and ae) or (b==0 and be):
                raise ValueError("budget diagnostic count mismatch")
        if (q["identity_target_fraction"]!=sum(r["identity_targets"] for r in rows)/(n*len(rows)) or
            q["identity_edge_fraction"]!=sum(r["identity_edges"] for r in rows)/(e*len(rows))):
            raise ValueError("wrong reported diagnostic fraction")
    elif "budget_profile" in d:
        raise ValueError("unexpected diagnostic")
    return True
