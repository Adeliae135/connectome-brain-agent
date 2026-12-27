"""Opt-in packed active-frontier transport screen on verified HMI structure.

Binary engineering messages only. Existing CSR sparse/hybrid paths are
comparators, not reimplementations. No biological weights, neuronal steps,
new acquisition, runtime/default adoption, or GPU.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix

from scripts import fish1_hmi_output_topology as hmi
from data.microconnectome import h01_sparse_transport as sparse
from data.microconnectome import h01_hybrid_transport as hybrid

BASE = "8959f93bb45f9d9b4190b6032e027420a305680d"
PINS = (
    (hmi, "d1ccba0a1d57538b15f29878e492d0a705b39a0b",
     "2a122aaa03bc46cd07f1c30f69d8feb512d899f0e54144623722a5125541854a"),
    (sparse, "2e4565c34ba33fa0b28d8193402b7eb6b04746dc",
     "403cb79d8a2162bb20a2e1ce8bde988ba44e91d13ce6a08790af3ed1339bd025"),
    (hybrid, "de8005147410604870a106f00d726ab649ef42d6",
     "f56d905e0ff7e0ee7fef4463ffc3b82a8d544fac54b0e11246456008def6afda"),
)
REPORT_BLOB = "434e6e2ee8697400e372c0391042c3f44d4eba96"
REPORT_SHA256 = "7fabf74edc8e7b99d7a373fbb90fed303e386748d81171862ac2836758df6409"
DEFAULT_TOPOLOGY_REPORT = (Path(__file__).resolve().parents[1] /
                           "data/empirical/fish1_static/hmi_output_topology_actual.json")
MAX_VERTICES = 2048
MAX_PAIRS = 200_000
PROJECTIONS = 256
REPEATS = 5
SEED = 20261227
ACTIVITY = ((1, 1000), (1, 100), (1, 10), (1, 1))
METHODS = ("dense_bool", "full_csr", "active_csr", "hybrid", "packed")


@dataclass(frozen=True)
class PackedPlan:
    n: int
    width_bytes: int
    indptr: np.ndarray
    indices: np.ndarray
    row_masks: tuple[int, ...]
    all_destinations: np.ndarray


def validate_graph(matrix):
    sparse.validate_csr(matrix)
    n = matrix.shape[0]
    if not 1 <= n <= MAX_VERTICES or matrix.nnz > MAX_PAIRS:
        raise ValueError("packed structural screen bounds")
    return matrix


def prepare(matrix) -> PackedPlan:
    """Own immutable binary mask and row-index copies; no count-weight conversion."""
    validate_graph(matrix)
    n = matrix.shape[0]
    indptr = matrix.indptr.copy()
    indices = matrix.indices.copy()
    masks = []
    for i in range(n):
        bits = 0
        for target in indices[indptr[i]:indptr[i + 1]]:
            bits |= 1 << int(target)
        masks.append(bits)
    all_dest = np.unique(indices).astype(np.int64, copy=True)
    for array in (indptr, indices, all_dest):
        array.flags.writeable = False
    return PackedPlan(n, (n + 7) // 8, indptr, indices, tuple(masks), all_dest)


def project(plan: PackedPlan, active: np.ndarray):
    """Exact sorted unique observed targets from a sorted unique active frontier."""
    sparse.validate_active(active, plan.n)
    k = len(active)
    if not k:
        return np.empty(0, dtype=np.int64)
    if k == plan.n:
        return plan.all_destinations.copy()
    if k == 1:
        # A canonical CSR row already contains sorted unique targets. Return
        # an owned int64 array, never a mutable view of the plan.
        i = int(active[0])
        return plan.indices[plan.indptr[i]:plan.indptr[i + 1]].astype(np.int64, copy=True)
    bits = 0
    for i in active:
        bits |= plan.row_masks[int(i)]
    if not bits:
        return np.empty(0, dtype=np.int64)
    # Little-endian byte/bit ordering is fixed, including a final partial
    # byte for non-multiple-of-eight vertex counts.
    packed = np.frombuffer(bits.to_bytes(plan.width_bytes, "little"), dtype=np.uint8)
    flags = np.unpackbits(packed, bitorder="little", count=plan.n)
    return np.flatnonzero(flags).astype(np.int64, copy=False)


def dense_bool_project(matrix: np.ndarray, active):
    sparse.validate_active(active, matrix.shape[0])
    return np.flatnonzero(np.any(matrix[active, :], axis=0)).astype(np.int64, copy=False)


def immutable_activity(a):
    a = np.asarray(a, dtype=np.int64)
    a.flags.writeable = False
    return a


def schedules(matrix, projections=PROJECTIONS):
    """Frozen uniform regimes, and a separate observed-source singleton diagnostic."""
    validate_graph(matrix)
    if type(projections) is not int or not 1 <= projections <= PROJECTIONS:
        raise ValueError("projection count bound")
    n = matrix.shape[0]
    for index, (num, den) in enumerate(ACTIVITY):
        # Round positive fraction half-up, at least one active vertex.
        k = max(1, (n*num + den//2)//den)
        rng = np.random.Generator(np.random.PCG64(SEED + index))
        if k == n:
            all_active = immutable_activity(np.arange(n, dtype=np.int64))
            active = [all_active] * projections
        else:
            active = [immutable_activity(np.sort(rng.choice(n, k, replace=False)))
                      for _ in range(projections)]
        yield {"regime": "uniform_observed_ids", "requested_fraction": [num, den],
               "active_vertices": k, "actual_fraction": k/n}, active
    sources = np.flatnonzero(np.diff(matrix.indptr) > 0)
    if len(sources):
        # Deterministic cycling, not a post-result selection or a ratio
        # extrapolation. Every singleton has an observed outgoing pair.
        active = [immutable_activity(np.array([sources[i % len(sources)]], dtype=np.int64))
                  for i in range(projections)]
        yield {"regime": "observed_nonzero_outdegree_singleton",
               "requested_fraction": None, "active_vertices": 1,
               "actual_fraction": 1/n, "eligible_observed_sources": len(sources)}, active


def schedule_digest(schedule):
    # Do not publish individual active indices; hash canonical decimal arrays.
    data = json.dumps([a.tolist() for a in schedule], separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def graph_digest(graph):
    # The published digest binds local row order, source IDs and observed raw
    # multiplicity. It does not disclose source or destination identifiers.
    coo = graph.counts.tocoo()
    value = {"source_ids_decimal": [str(int(i)) for i in graph.ids],
             "directed_pairs_contact_counts": sorted(
                 (int(i), int(j), int(c)) for i, j, c in zip(coo.row, coo.col, coo.data))}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def matrix_digest(matrix):
    """Byte-order-normalized CSR arrays; no raw row output."""
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype="<i8").tobytes())
    for array in (matrix.indptr, matrix.indices, matrix.data):
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    return digest.hexdigest()


def plan_digest(plan):
    digest = hashlib.sha256()
    digest.update(int(plan.n).to_bytes(8, "little"))
    for array in (plan.indptr, plan.indices, plan.all_destinations):
        digest.update(np.asarray(array, dtype="<i8").tobytes())
    for bits in plan.row_masks:
        digest.update(bits.to_bytes(plan.width_bytes, "little"))
    return digest.hexdigest()


def packed_memory(plan):
    # Approximate object accounting, not process RSS; count shared Python
    # integer objects once (e.g. repeated zero rows).
    unique = {id(mask): mask for mask in plan.row_masks}
    arrays = sum(a.nbytes for a in (plan.indptr, plan.indices, plan.all_destinations))
    object_bytes = sys.getsizeof(plan.row_masks) + sum(sys.getsizeof(i) for i in unique.values())
    return {"owned_numpy_payload_bytes": int(arrays),
            "python_mask_tuple_and_unique_int_object_bytes": int(object_bytes),
            "fixed_width_mask_capacity_bytes": plan.n * plan.width_bytes,
            "not_rss_or_peak_memory": True}


def workload_accounting(matrix, schedule, truth):
    n = matrix.shape[0]
    degree = np.diff(matrix.indptr).astype(np.int64)
    row_contacts = np.asarray(matrix.sum(axis=1)).reshape(-1)
    count = len(schedule)
    k = len(schedule[0])
    if any(len(a) != k for a in schedule):
        raise ValueError("mixed activity within regime")
    pair_visits = sum(int(degree[a].sum(dtype=np.int64)) for a in schedule)
    contact_visits = sum(int(row_contacts[a].sum(dtype=np.int64)) for a in schedule)
    unique_visits = sum(len(b) for b in truth)
    nonempty = sum(bool(len(b)) for b in truth)
    positive_rows = sum(int(np.count_nonzero(degree[a])) for a in schedule)
    if not contact_visits >= pair_visits >= unique_visits:
        raise ValueError("contact/pair/destination accounting inconsistent")
    or_ops = count*k if 1 < k < n else 0
    hybrid_mode = ("cached_all" if k == n else "active_csr" if k*100 <= n else "full_pair_mask")
    return {
        "projections": count,
        "active_vertex_selections": count*k,
        "active_nonzero_observed_outdegree_selections": positive_rows,
        "active_zero_observed_outdegree_selections": count*k - positive_rows,
        "nonempty_destination_projections": nonempty,
        "empty_destination_projections": count - nonempty,
        "active_observed_directed_pair_visits": pair_visits,
        "active_raw_contact_multiplicity": contact_visits,
        "active_duplicate_contact_multiplicity_above_pairs": contact_visits - pair_visits,
        "unique_destination_visits": unique_visits,
        "convergent_pair_visits_above_unique_destinations": pair_visits - unique_visits,
        "full_csr_pair_visit_opportunities": matrix.nnz * count,
        "true_dense_selected_cell_opportunities": n*k*count,
        "hybrid_branch": hybrid_mode,
        "hybrid_logical_pair_visit_opportunities":
            (0 if hybrid_mode == "cached_all" else pair_visits if hybrid_mode == "active_csr"
             else matrix.nnz*count),
        "packed_mask_or_row_operations": or_ops,
        "packed_fixed_width_union_byte_upper_bound": or_ops*((n+7)//8),
        "packed_nonempty_multi_unpack_bit_opportunities": n*nonempty if or_ops else 0,
        "not_hardware_memory_traffic_or_neural_operations": True,
    }


def require_equal(expected, result, *, method):
    if (not isinstance(result, np.ndarray) or result.dtype != np.int64
            or result.ndim != 1 or not np.array_equal(expected, result)):
        raise ValueError(f"destination parity failed: {method}")


def benchmark(matrix, *, projections=PROJECTIONS, repeats=REPEATS):
    validate_graph(matrix)
    if repeats != REPEATS:
        raise ValueError("exactly five paired repetitions required")
    raw_hash = matrix_digest(matrix)
    # Setup is outside all projection timings and is disclosed individually.
    setup = {}
    t0 = time.perf_counter()
    dense = matrix.toarray() != 0
    dense.flags.writeable = False
    setup["dense_bool_seconds"] = time.perf_counter()-t0
    t0 = time.perf_counter()
    transpose = matrix.T.tocsr()
    setup["full_csr_transpose_seconds"] = time.perf_counter()-t0
    t0 = time.perf_counter()
    h = hybrid.prepare(matrix)
    setup["hybrid_seconds"] = time.perf_counter()-t0
    t0 = time.perf_counter()
    p = prepare(matrix)
    setup["packed_seconds"] = time.perf_counter()-t0
    setup["active_csr_seconds"] = 0.0
    p_hash = plan_digest(p)
    funcs = {
        "dense_bool": lambda a: dense_bool_project(dense, a),
        "full_csr": lambda a: sparse.dense_frontier_transport(transpose, a),
        "active_csr": lambda a: sparse.sparse_transport(matrix, a),
        "hybrid": lambda a: hybrid.project(h, a),
        "packed": lambda a: project(p, a),
    }
    # A separately constructed all-edge-removed control verifies no message
    # can leak from any of the selected frontiers. It is never timed.
    zero = csr_matrix(matrix.shape, dtype=np.int64)
    zero_dense = np.zeros(matrix.shape, dtype=bool)
    zero_transpose = zero.T.tocsr()
    zero_h, zero_p = hybrid.prepare(zero), prepare(zero)
    control = {
        "dense_bool": lambda a: dense_bool_project(zero_dense, a),
        "full_csr": lambda a: sparse.dense_frontier_transport(zero_transpose, a),
        "active_csr": lambda a: sparse.sparse_transport(zero, a),
        "hybrid": lambda a: hybrid.project(zero_h, a),
        "packed": lambda a: project(zero_p, a),
    }
    empty_expected = np.empty(0, dtype=np.int64)
    results = []
    for description, active in schedules(matrix, projections):
        frozen_hash = schedule_digest(active)
        truth = [funcs["dense_bool"](a) for a in active]
        # Exact every-array parity and warmup for all paths before timed runs.
        for name, function in funcs.items():
            for a, expected in zip(active, truth, strict=True):
                require_equal(expected, function(a), method=name)
        for name, function in control.items():
            # Test the identical frontiers, including zero-outdegree and
            # convergent paths, against all five empty-graph implementations.
            for a in active:
                require_equal(empty_expected, function(a), method=name + "_no_edges")
        accounting = workload_accounting(matrix, active, truth)
        times = {name: [] for name in METHODS}
        orders = []
        for i in range(repeats):
            order = METHODS[i:] + METHODS[:i]
            orders.append(list(order))
            for name in order:
                t0 = time.perf_counter()
                outputs = [funcs[name](a) for a in active]
                elapsed = time.perf_counter()-t0
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("invalid projection timer")
                times[name].append(elapsed)
                # Exclude checking overhead from projection timing, but check
                # every output array of every measured repetition, not sums.
                for expected, actual in zip(truth, outputs, strict=True):
                    require_equal(expected, actual, method=name)
                del outputs
        if frozen_hash != schedule_digest(active):
            raise ValueError("active schedule changed")
        medians = {name: statistics.median(t) for name, t in times.items()}
        rates = {name: projections/value for name, value in medians.items()}
        comparisons = {}
        for other in METHODS[:-1]:
            ratios = [x/y for x, y in zip(times[other], times["packed"], strict=True)]
            comparisons[other] = {"paired_speedup": ratios,
                                  "paired_median_speedup": statistics.median(ratios),
                                  "packed_wins": sum(x > 1.0 for x in ratios)}
        fastest = min(METHODS[:-1], key=lambda name: (medians[name], name))
        screening = comparisons[fastest]
        results.append({**description,
                        "schedule_sha256": frozen_hash,
                        "workload": accounting,
                        "timing_order_by_repetition": orders,
                        "times_seconds": times,
                        "median_seconds": medians,
                        "projections_per_second": rates,
                        "packed_vs_baselines": comparisons,
                        "fastest_baseline_by_median": fastest,
                        "packed_screen_5percent_and_5of5": (
                            screening["paired_median_speedup"] >= 1.05 and
                            screening["packed_wins"] == REPEATS),
                        "all_warm_and_timed_destination_arrays_exact": True,
                        "all_edge_removed_control_exact_empty": True})
    if matrix_digest(matrix) != raw_hash or plan_digest(p) != p_hash:
        raise ValueError("source graph or prepared candidate state mutated")
    memory = {
        "dense_bool_payload_bytes": int(dense.nbytes),
        "full_csr_transpose_payload_bytes": int(transpose.data.nbytes + transpose.indices.nbytes + transpose.indptr.nbytes),
        "hybrid_owned_graph_copy_bytes": int(h.matrix.data.nbytes + h.matrix.indices.nbytes + h.matrix.indptr.nbytes),
        "hybrid_extra_index_bytes": int(h.pre_index.nbytes + h.all_destinations.nbytes),
        "packed": packed_memory(p),
    }
    return {"preparation_seconds": setup, "memory_accounting": memory,
            "results": results, "source_matrix_and_packed_plan_unmodified": True,
            "not_neuronal_step_speed": True, "default_adoption": False}


def validate_sources():
    for module, blob, sha256 in PINS:
        data = Path(module.__file__).read_bytes()
        hmi.verify_exact_blob(data, blob)
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("source implementation SHA256 changed")


def load_topology_report(path: Path):
    with path.open("rb") as stream:
        raw = stream.read(hmi.REPORT_LIMIT + 1)
    if len(raw) > hmi.REPORT_LIMIT or hashlib.sha256(raw).hexdigest() != REPORT_SHA256:
        raise ValueError("pinned HMI actual topology report mismatch")
    hmi.verify_exact_blob(raw, REPORT_BLOB)
    report = json.loads(raw)
    if (report.get("kind") != "fish1_hmi_output_only_induced_topology_v1"
            or report.get("prior_output_only_qc_counters_exact") is not True
            or report.get("outputs_only") is not True
            or report.get("inputs_not_summed_or_joined") is not True
            or report.get("ten_hmi_cross_join") is not False
            or report.get("functional_integration_ready") is not False):
        raise ValueError("HMI report scope mismatch")
    return report


def run(hmi_archive: Path, qc_report: Path, topology_report: Path):
    validate_sources()
    expected = load_topology_report(topology_report)
    expected_qc = hmi.load_qc_report(qc_report)
    graph = hmi.read_observed_outputs(hmi_archive)
    hmi.check_qc_counters(graph, expected_qc)
    actual = hmi.summarize(graph)
    actual["prior_output_only_qc_counters_exact"] = True
    actual["status"] = "bounded_observed_structural_transport_checked"
    if actual != expected:
        raise ValueError("recomputed source topology differs from pinned actual report")
    before = graph_digest(graph)
    result = benchmark(graph.counts)
    if graph_digest(graph) != before:
        raise ValueError("private observed graph changed")
    return {"kind": "fish1_hmi_packed_frontier_transport_screen_v1",
            "base_commit": BASE, "topology_report_blob": REPORT_BLOB,
            "topology_report_sha256": REPORT_SHA256,
            "source_module_pins": [{"module": m.__name__, "git_blob": b, "sha256": s}
                                   for m, b, s in PINS],
            "source_hmi_pin": actual["source_hmi_pin"],
            "private_full_observed_graph_sha256": before,
            "full_observed_graph": actual["full_observed_graph"],
            "graph_coverage": actual["full_graph_coverage"],
            "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(),
            "activity_seed": SEED, "activity_fractions": [list(r) for r in ACTIVITY],
            "projections_per_regime": PROJECTIONS, "paired_repetitions": REPEATS,
            "scope": "output-only observed binary structural message transport",
            "physiological_weights_sign_delay_inferred": False,
            "biological_validation": "not_established",
            "functional_integration_ready": False,
            **result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hmi", type=Path, required=True)
    p.add_argument("--qc-report", type=Path, default=hmi.DEFAULT_QC_REPORT)
    p.add_argument("--topology-report", type=Path, default=DEFAULT_TOPOLOGY_REPORT)
    args = p.parse_args()
    try:
        result = run(args.hmi, args.qc_report, args.topology_report)
    except Exception as exc:
        # Print only refusal type for untrusted/library error text.
        print(json.dumps({"status": "refused", "reason_type": type(exc).__name__},
                         sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
