"""Standard-library-only frozen plan for a future standalone locality screen."""
import math
import statistics

from evaluation.native_cuda_budget_long_plan import condition_spec, admission, deadline_limit

MIB = 1024**2
MAX_INDEX = 2**31 - 1
BLOCK = 32
SOURCE_BITS = 20
SPEC = condition_spec(65536, 1024)
KINDS = ("base", "target_major")
BASE_NAME = "connectome_native_cuda_learning_chunk_v1_active"
ADAPTER_NAME = "stable_target_major_v1"
MODULES = {k: BASE_NAME for k in KINDS}
ADAPTERS = dict(base=None, target_major=ADAPTER_NAME)
SOURCE_PIN_COMMIT = "f80da7119d4e30c9d3bc522e1e6ff789448a37d9"
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/compiled_dynamics_probe.py": "5c9a13d8c91affc3ca45c5b67948c3a13f491c76",
    "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
    "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
    "evaluation/learning_dynamics.py": "973c47cc080af9ecdba48254c414062305d0462c",
    "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5",
    "evaluation/metal_incoming_benchmark.py": "7ea6bd1b73572eb45ad4611cfbe87600d6643adc",
    "evaluation/native_cuda_budget_long_benchmark.py": "29e2d81ec827c01a2f20efaf929c83bed31afaa0",
    "evaluation/native_cuda_budget_long_plan.py": "7d4758793108f40f1a9bb249226fd6bc7ce4301a",
    "evaluation/native_cuda_dynamic_projection.py": "df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0",
    "evaluation/native_cuda_learning_chunk.py": "230c1a831b5d4b47cf229a6de1998c5031e1eba5",
    "evaluation/native_cuda_learning_scale_benchmark.py": "370e75c9ba1fd5d36952dcbd4536a180606379dd",
    "evaluation/native_cuda_scaled_shard.py": "81221c387883e27daca99a0f68bf080e910a161d",
    "evaluation/native_incoming_circuit.py": "fe49bb4cab64e69d5923f1805d45e8f528f743fd",
    "evaluation/native_learning_long_chunk_plan.py": "c91c527789ebffd0f02a625efefd1cf1349db12e",
    "evaluation/native_learning_scale_plan.py": "262db8bd09cb5ea78f09414a1c3b50fa69a1b235",
    "evaluation/native_metal_combined_scale.py": "94d7ba44ea9b617ca2b757218d56366d93dbd270",
    "evaluation/native_metal_learning_chunk.py": "13334e7425f590549846c9d47a72f3869233382d",
    "evaluation/native_metal_tiled_validation.py": "34b855a3cda504252643ceadee7c22c3d02e4b2a",
    "evaluation/task_benchmark.py": "b632c49cd2b15d4300268aaa0e1b1eab58ee4249",
}


def extra_reserve_bytes(neurons, edges, slots):
    """Conservative *additional* reservation, not an observed peak.

    Cover canonical layout snapshots, mapped rows + guards, validation and
    remap temporaries (24 B/slot); canonical and private edge fields/maps/
    guards, sort and reorder workspace (384 B/edge); per-neuron index tables
    and a fixed margin. Use worst padded slots before constructing layouts.
    """
    if (type(neurons) is not int or type(edges) is not int or type(slots) is not int
            or not 0 < neurons <= 1 << SOURCE_BITS
            or not 0 <= edges < MAX_INDEX
            or not 1 <= slots <= max(1, BLOCK * edges)
            or slots >= MAX_INDEX):
        raise ValueError("target-major bound outside existing native layout domain")
    return max(512*MIB, 24*slots + 384*edges + 192*neurons + 128*MIB)


def worst_extra_reserve_bytes(neurons, edges):
    if type(edges) is not int or edges < 0:
        raise ValueError("invalid edge count")
    return extra_reserve_bytes(neurons, edges, max(1, BLOCK*edges))


def additional_admission(preflight, neurons, edges, slots):
    extra = extra_reserve_bytes(neurons, edges, slots)
    if preflight.get("allowed") is not True:
        return dict(additional_host_bytes=extra, additional_cuda_bytes=extra, allowed=False)
    h, d, rh, rd = (preflight[k] for k in ("host_available_bytes", "cuda_free_bytes",
                                         "host_required_bytes", "cuda_required_bytes"))
    if any(type(v) is not int or v <= 0 for v in (h, d, rh, rd)):
        raise ValueError("actual free memory and original requirements required")
    return dict(additional_host_bytes=extra, additional_cuda_bytes=extra,
                allowed=h >= rh + extra and d >= rd + extra)


def timing_summary(samples):
    if set(samples) != set(KINDS) or any(len(v) != 5 or any(
            type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in v)
            for v in samples.values()):
        raise ValueError("five matched positive finite pairs required")
    ratios = [a / b for a,b in zip(samples["base"], samples["target_major"], strict=True)]
    return dict(steps_s={k: SPEC["steps"]/statistics.median(samples[k]) for k in KINDS},
                paired_ratios=ratios,
                screen_qualified=statistics.median(ratios)>=1.05 and sum(x>1 for x in ratios)>=4)


def check_extra_receipt(r, required):
    if (r.get("additional_required_bytes") != required
            or any(type(r.get(k)) is not int or r[k] <= 0
                   for k in ("host_available_bytes","cuda_free_bytes","cuda_total_bytes"))
            or r["cuda_free_bytes"] > r["cuda_total_bytes"]
            or min(r["host_available_bytes"],r["cuda_free_bytes"]) < required):
        raise ValueError("additional measured-free construction admission refused")


def validate_report(r):
    if (r.get("kind") != "native_cuda_target_major_learning_long_v1"
            or r.get("status") != "complete" or r.get("condition") != SPEC
            or r.get("source_pin_commit") != SOURCE_PIN_COMMIT
            or r.get("source_blobs") != SOURCE_BLOBS
            or r.get("native_modules") != MODULES or r.get("adapters") != ADAPTERS
            or r.get("shared_native_binary") is not True
            or r.get("profile_requested") is not False or "budget_profile" in r):
        raise ValueError("complete isolated exact-source report required")
    env = r["environment"]
    if (env["device_type"] != "cuda" or env["cuda_available"] is not True
            or not env["cuda_device_name"] or r["deadline_seconds"] != deadline_limit(SPEC,r["deadline_seconds"])):
        raise ValueError("actual bounded NVIDIA CUDA required")
    n,t,c,e = (SPEC[k] for k in ("neurons","steps","chunk","edges"))
    p = r["preflight"]
    if (p.get("allowed") is not True or p != admission(SPEC,p["original_plan"],
                p["host_available_bytes"],p["cuda_free_bytes"],p["cuda_total_bytes"])):
        raise ValueError("original strict measured-free memory admission required")
    worst = worst_extra_reserve_bytes(n,e)
    if (r["worst_extra_admission"] != additional_admission(p,n,e,BLOCK*e)
            or r["worst_extra_admission"]["allowed"] is not True):
        raise ValueError("worst-case reserve refused")
    slots = r["private_layout_slots"]
    extra = extra_reserve_bytes(n,e,slots)
    if (r["actual_slot_admission"] != additional_admission(p,n,e,slots)
            or r["actual_slot_admission"]["allowed"] is not True):
        raise ValueError("actual-slot reserve refused")
    check_extra_receipt(r["construction_worst_admission"],worst)
    check_extra_receipt(r["construction_actual_admission"],extra)
    locality = r["locality_proxy"]
    if (locality.get("adjacent_pairs") != e-1
            or type(locality.get("canonical_equal")) is not int
            or type(locality.get("private_equal")) is not int
            or not 0 <= locality["canonical_equal"] <= e-1
            or not e-n <= locality["private_equal"] <= e-1
            or locality["private_equal"] < locality["canonical_equal"]):
        raise ValueError("invalid logical target adjacency counts")
    sizes = r["retained_private_tensors"]
    if (set(sizes) != {"canonical_guard_bytes","private_bytes","private_guard_bytes"}
            or any(type(x) is not int or x <= 0 for x in sizes.values())
            or sizes["private_bytes"] != sizes["private_guard_bytes"]
            or sum(sizes.values()) > extra):
        raise ValueError("invalid retained private tensor byte accounting")
    if r["logical_boundary_reorder"] != dict(
            fp32_positions_per_chunk=6*e, fp32_read_write_payload_bytes=48*e,
            bool_positions_per_chunk=2*e, bool_read_write_payload_bytes=4*e):
        raise ValueError("invalid logical boundary payload accounting")
    a = r["validation"]
    expected = dict(compared_spike_positions=n*t, compared_analog_positions=4*n*t,
                    native_chunks=t//c, reference_tiles=t//64,
                    native_signed_outputs_and_checkpoint="passed", base_restore="passed",
                    target_major_restore="passed", independent_reference="passed",
                    candidate_reference_via_exact_native="passed", spike_mismatches=0,
                    max_native_pair_trace_bytes=2*n*c*17, max_native_reference_trace_bytes=n*(c+64)*17)
    if any(a.get(k)!=v for k,v in expected.items()) or not (
            0<a["spikes"]<=n*t and 0<a["changed_batch_edges"]<=e and a["checkpoint_tensor_bytes"]>0):
        raise ValueError("incomplete exact full-learning/reference/restore validation")
    errors = a["max_abs_trace_errors"]
    if (set(errors)!={"voltage_mV","adaptation_pA","excitatory_current_pA","inhibitory_current_pA"}
            or any(not math.isfinite(x) or x<0 for x in errors.values())):
        raise ValueError("invalid reference errors")
    if set(r["threshold"])!=set(KINDS) or any(not (
            z["spikes"]>0 and z["spike_mismatches"]==0 and z["checkpoint"]=="passed")
            for z in r["threshold"].values()):
        raise ValueError("missing threshold parity")
    if r["native_calls"]!={k:dict(steps=5*t,chunks=5*(t//c),
                                   last_dispatches=4*c+c//8,host_calls=1) for k in KINDS}:
        raise ValueError("native extension dispatch accounting changed")
    if r["sample_orders"]!=[list(KINDS if i%2==0 else KINDS[::-1]) for i in range(5)]:
        raise ValueError("timing order changed")
    if any(r.get(k)!=v for k,v in timing_summary(r["samples_seconds"]).items()):
        raise ValueError("incorrect paired screen summary")
    return True
