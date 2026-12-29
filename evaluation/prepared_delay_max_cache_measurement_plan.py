"""Frozen small CPU delay maximum cache measurement; stdlib only."""
import hashlib
from pathlib import Path

from evaluation.compact_cpu_storage_measurement_plan import (
    BASELINE, CANDIDATE, CHUNK, EDGES_PER_CELL, PREFIX, SEED, STEPS, THREADS,
    Plan, ordered_pairs, paired_distribution,
)
from evaluation.prepared_delay_max_cache_plan import delay_scan_plan

BASE_COMMIT = "f0e3092edd7f4831279d699d844d6638708e3efb"
BASE_TREE = "307214fd5efb3f6ec0ab66d1afa38cd93a306b82"
SCHEMA = "prepared_delay_max_cache_measurement_v1"
COMPARISON = "immutable_configuration_delay_max_cache"
MODE = "fused_active_csr_i32"
ARMS = {BASELINE: "PreparedLearningCircuit", CANDIDATE: "DelayMaxCacheLearningCPU"}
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
    "core/_legacy/heterogeneous_adex.py": "71fe334b904e7678f63a6080ca8026fb78310630",
    "core/_legacy/heterogeneous_adex_circuit.py": "3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2",
    "core/_legacy/heterogeneous_adex_runtime_state.py": "510b953ed0242adbc8e6f0cd160a684f3d475378",
    "core/_legacy/neuron_dynamics.py": "752e7b01f881c04ed00b516e99e15cddfd7f0de2",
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
    "evaluation/compact_graph_guard_plan.py": "801f0beae8b50244bf54fd2d84a2bc8e334d0581",
    "evaluation/compact_graph_guard_storage.py": "9cec894afecec2a665cebf1c33641a59f448bc61",
    "evaluation/fused_active_projection_benchmark.py": "94883ddf5702c17d7683a2f129dff5ace3b085ca",
    "evaluation/heterogeneous_circuit_benchmark.py": "13702ea72861458b448cb37d8a41f476b9314a1e",
    "evaluation/heterogeneous_learning_benchmark.py": "fc1a4f0192377a49c6b5b6a6ea555e819ad825e1",
    "evaluation/heterogeneous_learning_scaling.py": "9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c",
    "evaluation/matched_neural_step_benchmark.py": "0e8b3d70e3d5e2e5975c9df6a861beef5cd65ea5",
    "evaluation/compact_cpu_storage_measurement.py": "1fa2a840cc8d5ea9aea930e582a481ef89ea0e46",
    "evaluation/compact_cpu_storage_measurement_plan.py": "1e28dfe515aa0d0938b143e2dd860e4f62eab50d",
    "evaluation/prepared_delay_max_cache.py": "8d5b8e2b49d9f51e27fcd13be30bcce4585639fb",
    "evaluation/prepared_delay_max_cache_plan.py": "6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e"
}
MEASUREMENT_FILES = (
    "prepared_delay_max_cache_measurement.py",
    "prepared_delay_max_cache_measurement_plan.py",
    "prepared_delay_max_cache_measurement_receipt.py",
)
REVIEWED_SMOKE_TORCH = ("2.16.0", "2.16.0+cpu", "2.16.0+cu132")
MAX_RAW_BYTES = 256 * 1024
SCOPE = [
    "Only original PreparedLearningCircuit versus isolated delay-maximum cache; no compact/scratch stacking.",
    "Actual untimed source-level configuration tuple scans and cache hits in separate diagnostic circuits; not preparation, serialization, learner-wide calls, physical reads or allocation.",
    "Whole warmed public CPU competitive full-learning continuation, no instrumentation during timing; preparation single sample separately.",
    "Same-mode exact full traces, checkpoints, cross-restores and unchanged original graph guard; independent reference existing float tolerances.",
    "Four retained tensor backing categories only; Python object overhead, allocator, RSS, peak and traffic not measured.",
    "No default, promotion threshold, pooling, biological equivalence, large-scale or GPU claim.",
]


def verify_source_pins(root):
    for name,expected in SOURCE_BLOBS.items():
        raw=(Path(root)/name).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()
        if actual!=expected:
            raise RuntimeError("delay maximum measurement source pin mismatch: "+name)


def measurement_hashes(root):
    return {name:hashlib.sha256((Path(root)/"evaluation"/name).read_bytes()).hexdigest()
            for name in MEASUREMENT_FILES}


def plan(profile):
    if profile=="screen":
        return Plan(profile,(128,1024),("stress","sparse"),2,6,180,1504,True)
    if profile=="smoke":
        return Plan(profile,(32,),("stress",),2,2,90,248,False)
    raise ValueError("unknown frozen delay-cache measurement profile")


def row_outer_steps(p):
    # Reference prefix/trace, both independent diagnostic continuations,
    # full same-mode parity and split/cross restore, paired streams.
    return PREFIX+STEPS+2*STEPS+4*STEPS+2*(p.warmups+p.repeats)*STEPS


def configuration(p,actual_steps):
    if (type(actual_steps) is not int or actual_steps!=p.max_simulated_outer_steps
            or row_outer_steps(p)*len(p.sizes)*len(p.regimes)!=actual_steps):
        raise ValueError("incomplete frozen delay-cache step coverage")
    return {"seed":SEED,"prefix_steps":PREFIX,"timed_steps":STEPS,"chunk_steps":CHUNK,
            "dt_ms":.2,"substeps":2,"batch":1,"edges_per_neuron":EDGES_PER_CELL,
            "sizes":list(p.sizes),"regimes":list(p.regimes),"rule":"competitive",
            "projection_mode":MODE,"dynamics_mode":"eager","learning_mode":"eager",
            "validation_mode":"reference","skip_zero_reward":True,"recheck_configuration":False,
            "flat_history":False,"warmups_per_arm":p.warmups,"repeats_per_arm":p.repeats,
            "diagnostic_continuation_steps_per_arm":STEPS,
            "all_simulated_outer_steps":actual_steps,"internal_deadline_seconds":p.internal_seconds,
            "outer_deadline_seconds":240 if p.name=="screen" else 110}


def _edges(n):
    if type(n) is not int or n not in (32,128,1024):
        raise ValueError("unreviewed delay-cache measurement size")
    return n*EDGES_PER_CELL


def expected_budget_nS(n):
    # Frozen generator expectations: positive .25nS per excitatory edge,
    # CPU uint32 randint arrays pre then post, maximum incoming excitatory
    # degree. Historical N128/1024 receipts independently confirm these.
    _edges(n)
    return {32:4.75,128:5.5,1024:6.75}[n]


def retained_storage(n):
    e=_edges(n)
    amounts={"group_projection":0,"global_projection":4*(2*e+n+1),
             "graph_guard_and_sign":22*e,"canonical_graph":21*e}
    amounts["four_category_subtotal"]=sum(amounts.values())
    return amounts


def expected_storage(n):
    return {BASELINE:retained_storage(n),CANDIDATE:retained_storage(n),
            "actual_removed_unique_backing_bytes":0,
            "canonical_and_original_guard_values_exact":True,
            "python_object_overhead_measured":False,
            "allocator_rss_peak_or_traffic_measured":False}


def expected_diagnostic(n,arm,checkpoint_pins):
    """Predeclared exact diagnostic shape; actual observations must be emitted."""
    e=_edges(n)
    if arm not in (BASELINE,CANDIDATE):
        raise ValueError("unreviewed delay diagnostic arm")
    one=delay_scan_plan(e,0,1)
    two=delay_scan_plan(e,0,2)
    scans=one["original_config_tuple_scans"] if arm==BASELINE else 0
    hits=one["proposed_config_cache_hits"] if arm==CANDIDATE else 0
    return {"separate_disposable_preparation":True,
            "continued_chunk_steps":[CHUNK,CHUNK],
            "chunk_start_logical_steps":[PREFIX,PREFIX+CHUNK],
            "chunk_end_logical_steps":[PREFIX+CHUNK,PREFIX+STEPS],
            "observed_configuration_tuple_scans_per_chunk":[scans,scans],
            "observed_candidate_cache_hits_per_chunk":[hits,hits],
            "observed_max_delay":4,
            "source_level_logical_tuple_entries_visited":2*scans*e,
            "modeled_original_tuple_entries_per_two_chunk_stream":two["original_tuple_entries_visited"],
            "same_tuple_identity_and_original_descriptor":True,
            "restores_and_checkpoint_serialization_outside_instrumentation":True,
            "initial_and_middle_checkpoint_preserved":True,
            "canonical_and_original_guard_unchanged":True,
            "patches_removed_after_each_chunk":True,
            "start_checkpoint_sha256":checkpoint_pins["start_checkpoint_sha256"],
            "middle_checkpoint_sha256":checkpoint_pins["middle_checkpoint_sha256"],
            "final_checkpoint_sha256":checkpoint_pins["final_checkpoint_sha256"],
            "graph_guard_digest_sha256":checkpoint_pins["graph_guard_digest_sha256"]}


def exact_equal(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(exact_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a)==len(b) and all(exact_equal(x,y) for x,y in zip(a,b,strict=True))
    return a==b
