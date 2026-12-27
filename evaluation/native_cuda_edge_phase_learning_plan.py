"""CPU-only evidence gate for one isolated 65K/1024 native edge-phase experiment."""
import math
import statistics

from evaluation.native_cuda_budget_long_plan import (
    condition_spec, admission, deadline_limit,
)
from evaluation.native_cuda_edge_phase_learning_builder import (
    BASE_BLOB, DYNAMIC_BLOB, COMMON_BLOB, TRANSFORM_BLOB, BASE_NAME, CANDIDATE_NAME,
)

SPEC = condition_spec(65536, 1024)
KINDS = ("base", "edge_phase")
SOURCE_BLOBS = {
    "native_cuda_learning_chunk.py": BASE_BLOB,
    "native_cuda_dynamic_projection.py": DYNAMIC_BLOB,
    "native_incoming_circuit.py": COMMON_BLOB,
    "native_cuda_edge_phase_wrap.py": TRANSFORM_BLOB,
    "native_cuda_edge_phase_learning_builder.py": "204487fb19d3f1156ec4677890a783fee06a2846",
    "native_cuda_edge_phase_learning_circuit.py": "0b0aae8739fc172159a329071afd936d78dd5452",
    "native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
}
MODULES = {"base": BASE_NAME, "edge_phase": CANDIDATE_NAME}


def timing_summary(samples):
    if set(samples) != set(KINDS) or any(len(v) != 5 or any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in v)
            for v in samples.values()):
        raise ValueError("five matched positive finite pairs required")
    ratios = [a / b for a, b in zip(samples["base"], samples["edge_phase"], strict=True)]
    return dict(steps_s={k: SPEC["steps"] / statistics.median(samples[k]) for k in KINDS},
                paired_ratios=ratios,
                screen_qualified=statistics.median(ratios) >= 1.05 and sum(x > 1 for x in ratios) >= 4)


def validate_report(r):
    if r.get("kind") != "native_cuda_edge_phase_learning_long_v1" or r.get("status") != "complete":
        raise ValueError("complete isolated report required")
    if r["condition"] != SPEC or r["source_blobs"] != SOURCE_BLOBS or r["native_modules"] != MODULES:
        raise ValueError("unexpected source, condition or stacked binary")
    env = r["environment"]
    if env["device_type"] != "cuda" or env["cuda_available"] is not True or not env["cuda_device_name"]:
        raise ValueError("actual NVIDIA CUDA required")
    if r["profile_requested"] is not False or "budget_profile" in r:
        raise ValueError("no profile or stacked experiment")
    if r["deadline_seconds"] != deadline_limit(SPEC, r["deadline_seconds"]):
        raise ValueError("unexpected deadline")
    p = r["preflight"]
    if p.get("allowed") is not True or p != admission(
            SPEC, p["original_plan"], p["host_available_bytes"], p["cuda_free_bytes"], p["cuda_total_bytes"]):
        raise ValueError("unchanged strict measured-free memory admission required")
    n, t, c, e = (SPEC[k] for k in ("neurons", "steps", "chunk", "edges"))
    a = r["validation"]
    required = dict(compared_spike_positions=n*t, compared_analog_positions=4*n*t,
                    native_chunks=t//c, reference_tiles=t//64,
                    native_signed_outputs_and_checkpoint="passed", base_restore="passed",
                    edge_phase_restore="passed", independent_reference="passed",
                    candidate_reference_via_exact_native="passed", spike_mismatches=0,
                    max_native_pair_trace_bytes=2*n*c*17, max_native_reference_trace_bytes=n*(c+64)*17)
    if any(a.get(k) != v for k, v in required.items()) or not (
            0 < a["spikes"] <= n*t and 0 < a["changed_batch_edges"] <= e and a["checkpoint_tensor_bytes"] > 0):
        raise ValueError("incomplete reference or exact native validation")
    errors = a["max_abs_trace_errors"]
    if set(errors) != {"voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA"} or any(
            not math.isfinite(x) or x < 0 for x in errors.values()):
        raise ValueError("invalid reference errors")
    if set(r["threshold"]) != set(KINDS) or any(not (
            z["spikes"] > 0 and z["spike_mismatches"] == 0 and z["checkpoint"] == "passed")
            for z in r["threshold"].values()):
        raise ValueError("missing threshold parity")
    if r.get("source_level_delay_modulo_opportunities") != dict(
            original_per_step=e, candidate_per_step=0, logical_removed_over_horizon=e*t):
        raise ValueError("incorrect logical modulo opportunities")
    if r["native_calls"] != {k: dict(steps=t*5, chunks=5*(t//c),
            last_dispatches=4*c+c//8, host_calls=1) for k in KINDS}:
        raise ValueError("unexpected native dispatch accounting")
    if r["sample_orders"] != [list(KINDS if i % 2 == 0 else KINDS[::-1]) for i in range(5)]:
        raise ValueError("invalid paired timing order")
    if any(r.get(k) != v for k, v in timing_summary(r["samples_seconds"]).items()):
        raise ValueError("incorrect timed summary")
    return True
