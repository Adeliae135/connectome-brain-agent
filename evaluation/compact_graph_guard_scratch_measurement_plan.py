"""Frozen small exact CPU scratch-vs-compact measurement design; stdlib only."""
import hashlib
from pathlib import Path

from evaluation.compact_cpu_storage_measurement_plan import (
    BASELINE, CANDIDATE, CHUNK, EDGES_PER_CELL, PREFIX, SEED, STEPS, THREADS, TILE,
    Plan, ordered_pairs, paired_distribution,
)
from evaluation.compact_graph_guard_plan import plan_guard_storage

BASE_COMMIT = "1c67e182d15a371e0573d0d7ec51956d20c50f7a"
BASE_TREE = "d0128a796e17fe79acaca7b211fca89db5ae7d38"
SCHEMA = "compact_graph_guard_scratch_measurement_v1"
COMPARISON = "compact_guard_reused_widen_scratch"
MODE = "fused_active_csr_i32"
ARMS = {BASELINE: "CompactGraphGuardLearningCPU",
        CANDIDATE: "ReusedScratchGraphGuardLearningCPU"}
SOURCE_BLOBS = {
    "core/__init__.py": "53f3da0dbb0a9f04cc98b524bffe509185dda917",
    "core/_legacy/__init__.py": "8f135acb6a6300987414104e8924a502d2c62814",
    "core/_legacy/adaptive_dynamics.py": "928352bde523e8f6fc2327cfcc423e76763546f0",
    "core/_legacy/brain_state.py": "cd0ea154b8d1b777dd41aca8eae3291966ec37a0",
    "core/_legacy/compiled_dynamics.py": "774eed9b675cbbcfae1340e7fd9af4fa3a21f18d",
    "core/_legacy/compiled_group_projection.py": "609a501d6297c58c92bce46721d0900875865286",
    "core/_legacy/compiled_plasticity.py": "c40f633bda0df0280c4ce575d1282ff77a5a163b",
    "core/_legacy/delayed_pair_stdp.py": "4ef67397dff2d5faf791a16d4dab2f409b8c3d28",
    "core/_legacy/delayed_three_factor_stdp.py": "adfae430d5df159c7eeaf1bf2ca40d6af9ae2976",
    "core/_legacy/eligibility_traces.py": "6a687db1f50d78e02961207676db892510f0e917",
    "core/_legacy/event_driven_conductance.py": "39083c69d1c43fac2da7ffea4b03de06c08fcab0",
    "core/_legacy/event_driven_runtime.py": "66ea23039ce828317be477a5072314c3b3a34f1f",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/neuron_dynamics.py": "752e7b01f881c04ed00b516e99e15cddfd7f0de2",
    "core/_legacy/prepared_heterogeneous_circuit.py": "fd9d11aba94fbc426e7a8bc8baf87106072c8cc3",
    "core/_legacy/sparse_connectivity.py": "a7870d426d7cbbe99f3db9380be639b92d1fc54e",
    "core/_legacy/synaptic_plasticity.py": "37a295d126c41af59dee604b85e8b0a0c85340ce",
    "core/connectivity/__init__.py": "3a268510c1693681a3b52860a164d145247a2651",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
    "core/dynamics/__init__.py": "8297da51dd6f8746130ca6de017f4f67b759cc3f",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/neuron_dynamics.py": "e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b",
    "core/execution/__init__.py": "6c76687cb0abccfdada099fd921caa1ccd6e152b",
    "core/execution/compiled_dynamics.py": "d20587a3bb804570c445442f1ad84126957c7e9c",
    "core/execution/compiled_group_projection.py": "751b0c602da47b8dc79fa6b073f5611f4b889ea0",
    "core/execution/compiled_plasticity.py": "062a84da928db0c970c1ca035853cfffe3dc1976",
    "core/execution/event_driven_conductance.py": "c0fdfdf641c552062060173bfd12af740253e2e7",
    "core/execution/event_driven_runtime.py": "bb8e6b973d7e245d9459fcaae7f8705d25c157a9",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/plasticity/__init__.py": "e5be4a0bd3ebfa8dd30cb514f94d3e724a262757",
    "core/plasticity/delayed_pair_stdp.py": "ec5261594801194559354843a10d519c747d7309",
    "core/plasticity/delayed_three_factor_stdp.py": "563a2f8282c0aa63070a9d4de520f28c3773bc34",
    "core/plasticity/eligibility_traces.py": "aa45d4da9692426f17f691990c74e4130fa3a62d",
    "core/plasticity/synaptic_plasticity.py": "5a096c64e84ed4c38090d63c1a5881cdd636843a",
    "core/state/__init__.py": "611654d7f130c5a3f7c8e987afeded9958fbedf8",
    "core/state/brain_state.py": "daad017e904e8d639baf3877da8beafcd471f0e2",
    "evaluation/__init__.py": "0283fa07b604aa69a6325556912cd9c1351a6526",
    "evaluation/compact_active_learning_group_plan.py": "7826ad37959d09b542abd2ea24d0442514e8b840",
    "evaluation/compact_active_learning_group_storage.py": "109732214692df2fd969846c2cb6e2a802d17712",
    "evaluation/compact_cpu_storage_measurement_plan.py": "1e28dfe515aa0d0938b143e2dd860e4f62eab50d",
    "evaluation/compact_cpu_storage_measurement.py": "1fa2a840cc8d5ea9aea930e582a481ef89ea0e46",
    "evaluation/compact_graph_guard_plan.py": "801f0beae8b50244bf54fd2d84a2bc8e334d0581",
    "evaluation/compact_graph_guard_reused_scratch.py": "5a47c2804301cddcc410e1ee8c102ad4ee93f37c",
    "evaluation/compact_graph_guard_scratch_plan.py": "2efc4aa9f1c87d91d2ca4dfe7c97b671ca6793b1",
    "evaluation/compact_graph_guard_storage.py": "9cec894afecec2a665cebf1c33641a59f448bc61",
    "evaluation/fused_active_projection_benchmark.py": "94883ddf5702c17d7683a2f129dff5ace3b085ca",
    "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
    "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
    "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5"
}
MEASUREMENT_FILES = (
    "compact_graph_guard_scratch_measurement.py",
    "compact_graph_guard_scratch_measurement_plan.py",
    "compact_graph_guard_scratch_measurement_receipt.py",
)
REVIEWED_SMOKE_TORCH = ("2.16.0", "2.16.0+cpu", "2.16.0+cu132")
MAX_RAW_BYTES = 256*1024
SCOPE = [
    "Only compact guard baseline versus reused scratch subclass in the same mode.",
    "Four retained backing categories only; no added retained scratch; no allocator, RSS, peak or traffic claim.",
    "Dedicated untimed graph guard source-path instrumentation; never timed or included in paired durations.",
    "Source-level widening backing requests, not allocator calls; actual equal operand widths and scratch requests.",
    "Whole warmed public CPU full-learning continuation; preparation single sample separately.",
    "Same-mode exact full traces, checkpoints and cross-restores; independent reference existing float tolerances.",
    "No default, promotion threshold, pooling, biological equivalence, large-scale or GPU claim.",
]


def verify_source_pins(root):
    for path, expected in SOURCE_BLOBS.items():
        raw=(Path(root)/path).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if actual!=expected:
            raise RuntimeError("scratch measurement source pin mismatch: "+path)


def measurement_hashes(root):
    return {name:hashlib.sha256((Path(root)/"evaluation"/name).read_bytes()).hexdigest()
            for name in MEASUREMENT_FILES}


def plan(profile):
    if profile=="screen":
        return Plan(profile,(128,1024),("stress","sparse"),2,6,180,1376,True)
    if profile=="smoke":
        return Plan(profile,(32,257),("stress",),2,2,90,432,False)
    raise ValueError("unknown frozen scratch measurement profile")


def row_outer_steps(p):
    # Prefix/reference, full same-mode traces, split/cross restore, then paired streams.
    return PREFIX+STEPS+4*STEPS+2*(p.warmups+p.repeats)*STEPS


def configuration(p,actual_steps):
    if type(actual_steps) is not int or actual_steps!=p.max_simulated_outer_steps:
        raise ValueError("incomplete frozen step coverage")
    if row_outer_steps(p)*len(p.sizes)*len(p.regimes)!=actual_steps:
        raise ValueError("frozen step plan differs")
    return {"seed":SEED,"prefix_steps":PREFIX,"timed_steps":STEPS,"chunk_steps":CHUNK,
            "dt_ms":.2,"substeps":2,"batch":1,"edges_per_neuron":EDGES_PER_CELL,
            "sizes":list(p.sizes),"regimes":list(p.regimes),"rule":"competitive",
            "warmups_per_arm":p.warmups,"repeats_per_arm":p.repeats,"guard_tile":TILE,
            "all_simulated_outer_steps":actual_steps,"internal_deadline_seconds":p.internal_seconds}


def _edges(n):
    if type(n) is not int or n not in (32,128,257,1024):
        raise ValueError("unreviewed scratch measurement size")
    return n*EDGES_PER_CELL


# Exact quarter-nS input degree maxima from the reviewed CPU randint
# generator and the pinned learning workload. Historical screen rows
# independently confirm the 128 and 1024 cases; smoke values are derived
# expectations, not actual smoke results.
def expected_budget_nS(n):
    _edges(n)
    return {32:4.75,128:5.5,257:6.0,1024:6.75}[n]


def retained_storage(n):
    e=_edges(n)
    amounts={"group_projection":0,"global_projection":4*(2*e+n+1),
             "graph_guard_and_sign":14*e,"canonical_graph":21*e}
    amounts["four_category_subtotal"]=sum(amounts.values())
    return amounts


def compact_receipt(n):
    e=_edges(n)
    return dict(plan_guard_storage(n,n,e,TILE),actual_old_unique_guard_bytes=22*e,
                actual_new_unique_guard_bytes=14*e,actual_unique_canonical_graph_bytes=21*e,
                actual_removed_unique_guard_bytes=8*e,array_allocator_memory_measured=False,
                preparation_peak_measured=False,runtime_throughput_measured=False)


def expected_storage(n):
    return {BASELINE:retained_storage(n),CANDIDATE:retained_storage(n),
            "actual_removed_unique_backing_bytes":0,
            "both_compact_receipts":{BASELINE:compact_receipt(n),CANDIDATE:compact_receipt(n)},
            "both_removed_original_endpoint_references_released":True,
            "canonical_and_guard_values_exact":True}


def helper_counts(n,arm,checks):
    if type(checks) is not int or checks not in (1,6):
        raise ValueError("unreviewed guard check count")
    e=_edges(n)
    if arm not in (BASELINE,CANDIDATE):
        raise ValueError("unreviewed guard arm")
    return {"baseline_original":2*checks if arm==BASELINE else 0,
            "candidate_original_fallback":2*checks if arm==CANDIDATE and e<=TILE else 0,
            "candidate_scratch":2*checks if arm==CANDIDATE and e>TILE else 0}


def expected_public_parity_counts(n):
    # Full public 16-step call plus two 8-step calls for each arm.
    # Every public call has one entry and one exit graph guard.
    a,b=helper_counts(n,BASELINE,6),helper_counts(n,CANDIDATE,6)
    return {k:a[k]+b[k] for k in a}


def expected_guard_diagnostic(n,arm):
    e=_edges(n)
    counts=helper_counts(n,arm,1)
    widths=[min(TILE,e-i) for i in range(0,e,TILE)]
    use_scratch=counts["candidate_scratch"]>0
    conversions=0 if use_scratch else 2*len(widths)
    scratch_count=2 if use_scratch else 0
    # Width/backing/empty/release values must be observed by the actual
    # runner; these are predeclared exact expectations for admission.
    backing=[8*TILE for _ in widths] if use_scratch else [8*w for w in widths]
    payload=16*e
    return {"dedicated_untimed_guard_checks":1,"helper_calls":counts,
            "observed_int64_equal_widths_per_endpoint":[widths.copy(),widths.copy()],
            "observed_equal_right_backing_bytes_per_endpoint":[backing.copy(),backing.copy()],
            "observed_explicit_scratch_empty_requests":scratch_count,
            "observed_explicit_scratch_backing_bytes":[8*TILE]*scratch_count,
            "observed_scratch_reuse_per_endpoint":[True,True] if use_scratch else [],
            "scratch_tensor_objects_released":scratch_count,
            "source_level_conversion_requests":conversions,
            "source_level_widen_backing_requests":conversions+scratch_count,
            "logical_widen_payload_bytes":payload,
            "modeled_two_chunk_guard_checks":4,
            "modeled_two_chunk_source_widen_backing_requests":4*(conversions+scratch_count),
            "modeled_two_chunk_logical_widen_payload_bytes":4*payload,
            "guard_and_graph_bytes_unchanged":True,"retained_storage_unchanged":True}


def exact_equal(a,b):
    # Python bool==1 and int==float are not sufficient for a typed receipt.
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(exact_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(exact_equal(x,y) for x,y in zip(a,b,strict=True))
    return a==b
