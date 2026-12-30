"""Bounded evaluation of real fixed-CPU named storages, not a throughput benchmark."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE_REVISION = "20b9f6ace966f87e09229a8bb30d76af8f09c6ba"
SOURCE_PINS = {
    "evaluation/fixed_cpu_storage_inventory.py": "4c5296d11cbfda19066c5764eb42d4608bd0bf4c",
    "core/execution/prepared_heterogeneous_circuit.py": "8445756e0846bda7d20be29759bc52af1ca4f2ed",
    "core/dynamics/heterogeneous_adex_circuit.py": "fb3f43d84ffed2abf0539391c293c72ab313eea0",
    "core/dynamics/heterogeneous_adex.py": "f67ea2967343bb4ed25e7dec27a5fe2e2207b151",
    "core/dynamics/adaptive_dynamics.py": "fc5ca48c763301601bfe5e7469962593b2a97818",
    "core/dynamics/heterogeneous_adex_runtime_state.py": "52bd1333c10cc1ef9a26618acc44e408441bcfa6",
    "core/connectivity/sparse_connectivity.py": "00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6",
}
PARAMETERS = (
    "capacitance_pF", "leak_conductance_nS", "resting_potential_mV", "slope_factor_mV",
    "exponential_threshold_mV", "spike_cutoff_mV", "reset_potential_mV",
    "adaptation_coupling_nS", "adaptation_time_constant_ms", "spike_adaptation_pA",
)
BATCH = 2
STEPS = 4
DELAY = 2
GROUPS = 4
WORKER_TIMEOUT_S = 60
OS_PHASES = ("after_imports", "after_config", "prepared_before_inventory",
             "prepared_after_inventory", "checkpoint_before_inventory", "checkpoint_after_inventory")


@dataclass(frozen=True)
class Case:
    name: str
    neurons: int
    degree: int

    @property
    def edges(self):
        return self.neurons * self.degree


CASES = (Case("base", 128, 4), Case("more_neurons", 512, 4), Case("more_edges", 512, 16))
CASE_BY_NAME = {case.name: case for case in CASES}


def _blob_sha(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def _verify_pins(root):
    for path, expected in SOURCE_PINS.items():
        p = root / path
        if not p.is_file() or p.stat().st_size > 1_000_000:
            raise ValueError("missing or oversized pinned source: " + path)
        if _blob_sha(p.read_bytes()) != expected:
            raise ValueError("pinned source changed: " + path)


def _topology(case):
    if case not in CASES:
        raise ValueError("unsupported fixed scaling case")
    n = case.neurons
    pre, post, weights, inhibitory, delays = [], [], [], [], []
    for source in range(n):
        for offset in range(1, case.degree + 1):
            pre.append(source)
            post.append((source + offset) % n)
            weights.append(.25)
            inhibitory.append(bool(source % 2))
            delays.append(1 + (offset % 2))
    return pre, post, weights, inhibitory, tuple(delays)


def predicted(case, include_checkpoint=False):
    """Prespecified exact storage hypotheses for this topology and base engine."""
    if case not in CASES:
        raise ValueError("unsupported fixed scaling case")
    if type(include_checkpoint) is not bool:
        raise ValueError("boolean checkpoint flag required")
    e, n = case.edges, case.neurons
    labels = {}

    def item(name, slots, size):
        labels[name] = dict(tensor_slots=slots, logical_tensor_bytes=size, unique_backing_bytes=size)

    for name, width in (("pre_indices", 8), ("post_indices", 8), ("weights_nS", 4), ("is_inhibitory", 1)):
        for prefix in ("graph.", "guard."):
            item(prefix + name, 1, e * width)
    item("guard.weight_sign", 1, e)
    for name, width in (("row_indices", 8), ("pre_indices", 8), ("post_indices", 8), ("weights_nS", 4)):
        item("group." + name, GROUPS, e * width)
    item("csr.order", GROUPS, e * 8)
    item("csr.ptr", GROUPS, 8 * GROUPS * (n + 1))
    for name in PARAMETERS:
        item("neuron_parameter." + name, 1, 4 * n)
    item("decay.excitatory", 1, 4)
    item("decay.inhibitory", 1, 4)
    if include_checkpoint:
        for name in ("voltage_mV", "adaptation_pA", "excitatory_nS", "inhibitory_nS"):
            item("checkpoint." + name, 1, 4 * BATCH * n)
        for name in ("pending_excitatory_nS", "pending_inhibitory_nS"):
            item("checkpoint." + name, 1, 4 * DELAY * BATCH * n)
    total = sum(v["unique_backing_bytes"] for v in labels.values())
    # Redundant independent aggregate expression; catches accidental category omission.
    assert total == 79 * e + 72 * n + 40 + (64 * n if include_checkpoint else 0)
    return {
        "by_name": labels, "logical_tensor_bytes": total, "unique_named_backing_bytes": total,
        "cross_name_overlap_bytes": 0, "profile": "fixed_cpu_fp32_eager_active_csr",
        "checkpoint_included": include_checkpoint,
    }


def _compare(actual, case, include_checkpoint):
    expected = predicted(case, include_checkpoint)
    if actual != expected:
        labels = actual.get("by_name", {}) if isinstance(actual, dict) else {}
        bad = sorted(k for k in set(labels) | set(expected["by_name"])
                     if labels.get(k) != expected["by_name"].get(k))
        details = {k: {"observed": labels.get(k), "expected": expected["by_name"].get(k)} for k in bad}
        observed_total = actual.get("unique_named_backing_bytes") if isinstance(actual, dict) else None
        raise ValueError("named-storage prediction mismatch: " + json.dumps(
            {"categories": details, "observed_total": observed_total,
             "expected_total": expected["unique_named_backing_bytes"]}, sort_keys=True
        ))


def _worker(case):
    if sys.platform != "linux":
        raise RuntimeError("Linux procfs is required for this specific measurement")
    root = Path(__file__).resolve().parents[1]
    _verify_pins(root)
    import torch
    from core.adaptive_dynamics import AdExParameters
    from core.heterogeneous_adex import HeterogeneousAdExConfiguration
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitConfiguration
    from core.sparse_connectivity import SparseConnectivity
    from core.execution.prepared_heterogeneous_circuit import PreparedFixedCircuit
    from evaluation.fixed_cpu_storage_inventory import fixed_cpu_inventory, linux_process_memory

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rss = {"after_imports": linux_process_memory()}
    pre, post, weights, inhibitory, delays = _topology(case)
    neurons = HeterogeneousAdExConfiguration(
        tuple("n" + str(i) for i in range(case.neurons)),
        (AdExParameters(),) * case.neurons,
    )
    graph = SparseConnectivity(
        torch.tensor(pre, dtype=torch.int64, device="cpu"),
        torch.tensor(post, dtype=torch.int64, device="cpu"),
        torch.tensor(weights, dtype=torch.float32, device="cpu"),
        torch.tensor(inhibitory, dtype=torch.bool, device="cpu"), case.neurons, case.neurons,
    )
    config = HeterogeneousCircuitConfiguration(neurons, graph, delays, .2)
    del pre, post, weights, inhibitory, delays  # do not retain input construction lists
    rss["after_config"] = linux_process_memory()
    engine = PreparedFixedCircuit(config, projection_mode="active_csr", dynamics_mode="eager")
    rss["prepared_before_inventory"] = linux_process_memory()
    prepared = fixed_cpu_inventory(engine)
    rss["prepared_after_inventory"] = linux_process_memory()
    _compare(prepared, case, False)

    drive = torch.full((STEPS, BATCH, case.neurons), 350., dtype=torch.float32, device="cpu")
    drive[0, :, 0] = 1e6  # fabricated activation, not a biological protocol
    # Retain only the engine, caller graph/config and final_state; neither drive nor trace.
    checkpoint = engine.simulate(drive).final_state
    del drive
    rss["checkpoint_before_inventory"] = linux_process_memory()
    with_checkpoint = fixed_cpu_inventory(engine, checkpoint=checkpoint)
    rss["checkpoint_after_inventory"] = linux_process_memory()
    _compare(with_checkpoint, case, True)

    return {
        "case": case.name, "neurons": case.neurons, "degree": case.degree, "edges": case.edges,
        "groups": GROUPS, "max_delay": DELAY, "batch": BATCH, "steps": STEPS,
        "engine": prepared, "engine_plus_checkpoint": with_checkpoint, "rss": rss,
        "configuration_fingerprint": engine.config_fingerprint,
        "checkpoint_logical_step": checkpoint.neuron.logical_step,
        "torch_version": str(torch.__version__), "python_version": sys.version.split()[0],
        "source_pins": SOURCE_PINS,
    }


def _validate_result(result, case):
    # Reject partial or internally inconsistent receipts; schema checks are not authenticity proof.
    for key, v in (("case", case.name), ("neurons", case.neurons), ("degree", case.degree),
                   ("edges", case.edges), ("groups", GROUPS), ("max_delay", DELAY),
                   ("batch", BATCH), ("steps", STEPS), ("checkpoint_logical_step", STEPS)):
        if type(result.get(key)) is not type(v) or result.get(key) != v:
            raise ValueError("unexpected result field: " + key)
    if result.get("source_pins") != SOURCE_PINS:
        raise ValueError("unexpected source pins")
    fingerprint = result.get("configuration_fingerprint")
    if type(fingerprint) is not str or len(fingerprint) != 64 or any(
        c not in "0123456789abcdef" for c in fingerprint
    ):
        raise ValueError("invalid configuration fingerprint")
    for key in ("torch_version", "python_version"):
        if type(result.get(key)) is not str or not result[key] or len(result[key]) > 128:
            raise ValueError("missing runtime version")
    _compare(result.get("engine"), case, False)
    _compare(result.get("engine_plus_checkpoint"), case, True)
    rss = result.get("rss")
    if type(rss) is not dict or set(rss) != set(OS_PHASES):
        raise ValueError("incomplete RSS phases")
    previous_peak = 0
    for phase in OS_PHASES:
        m = rss[phase]
        if type(m) is not dict or set(m) != {"current_process_rss_bytes", "process_lifetime_peak_rss_bytes"}:
            raise ValueError("invalid RSS receipt")
        current, peak = m["current_process_rss_bytes"], m["process_lifetime_peak_rss_bytes"]
        if type(current) is not int or type(peak) is not int or not 0 < current <= peak or peak < previous_peak:
            raise ValueError("invalid RSS/peak values")
        previous_peak = peak


def _launch(case):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, "-B", "-m", "evaluation.fixed_cpu_storage_scaling", "--worker", case.name]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True,
                          timeout=WORKER_TIMEOUT_S, env=env)
    if proc.returncode:
        raise RuntimeError("case " + case.name + " failed: " + proc.stderr[-8000:])
    raw = proc.stdout
    if len(raw) > 128_000:
        raise ValueError("oversized worker receipt")
    result = json.loads(raw)
    _validate_result(result, case)
    return result


def measure():
    if sys.platform != "linux":
        raise RuntimeError("Linux procfs is required for this specific measurement")
    root = Path(__file__).resolve().parents[1]
    _verify_pins(root)
    if Path.cwd() != root:
        raise ValueError("run from the pinned repository root")
    result = [_launch(case) for case in CASES]  # sequential, one fresh process per size; no retries
    if len({(row["torch_version"], row["python_version"]) for row in result}) != 1:
        raise ValueError("runtime versions changed between cases")
    return {
        "experiment": "fixed_cpu_named_storage_scaling_v1",
        "base_revision": BASE_REVISION,
        "scope": "measured_named_virtual_storage_and_process_rss_not_total_ram",
        "prediction_exact_all_cases": True,
        "cases": result,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", choices=sorted(CASE_BY_NAME), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        case = CASE_BY_NAME[args.worker]
        receipt = _worker(case)
        _validate_result(receipt, case)
    else:
        receipt = measure()
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
