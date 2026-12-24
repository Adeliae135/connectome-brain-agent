"""Separate synchronized structural attribution for the unchanged prepared circuit.

Timing probes serialize accelerator work. Only the separate ordinary warm
pass measures throughput. A residual is not a projection-only measurement.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

import core.prepared_heterogeneous_circuit as prepared_module
from core.delayed_pair_stdp import DelayedPairSTDP
from core.delayed_three_factor_stdp import DelayedThreeFactorSTDP
from core.prepared_heterogeneous_circuit import PreparedFixedCircuit, PreparedLearningCircuit
from evaluation.heterogeneous_circuit_benchmark import DT_MS, SEED, _sync
from evaluation.heterogeneous_learning_benchmark import condition, learning_workload
from evaluation.heterogeneous_learning_scaling import _measure, _prepare, _ref
from evaluation.heterogeneous_realtime_profile import activity, parity
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.realtime_metrics import realtime_metrics

STEPS, CHUNK = 16, 8
SCOPES = (
    ("transaction", PreparedFixedCircuit, "_simulate"),
    ("body", PreparedFixedCircuit, "_simulate_body"),
    ("tensor_chunk", PreparedFixedCircuit, "_run_tensor_chunk"),
    ("graph_guard", PreparedFixedCircuit, "_check_static_graph"),
    ("checkpoint_validation", PreparedFixedCircuit, "_validate_checkpoint"),
    ("neuron_capture", PreparedFixedCircuit, "_capture_neuron"),
    ("conductance", prepared_module, "_integrate_conductance_step"),
    ("adex", prepared_module, "_integrate_adex_step"),
    ("local_delta", DelayedPairSTDP, "_local_step_unchecked"),
    ("pair_update", DelayedPairSTDP, "_pair_update"),
    ("zero_reward_update", DelayedThreeFactorSTDP, "_zero_reward_update"),
    ("reward_update", DelayedThreeFactorSTDP, "_reward_update"),
    ("budget", DelayedThreeFactorSTDP, "_apply_budget_unchecked"),
    ("plasticity_validation", PreparedLearningCircuit, "_plasticity_valid"),
)


def structural_pass(cfg, reference, call, drive, signal):
    """Measure nested synchronized wall scopes, with no model mutation."""
    rows = {name: {"calls": 0, "inclusive_seconds": 0., "exclusive_seconds": 0.}
            for name, _, _ in SCOPES}
    frames = []

    def wrap(original, name):
        def measured(*args, **kwargs):
            # Drain earlier work before starting the scope. This wait is
            # charged to its parent residual, never to the new child scope.
            _sync(drive.device)
            frame = [time.perf_counter(), 0.]
            frames.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                _sync(drive.device)
                elapsed = time.perf_counter() - frame[0]
                frames.pop()
                row = rows[name]
                row["calls"] += 1
                row["inclusive_seconds"] += elapsed
                row["exclusive_seconds"] += max(0., elapsed - frame[1])
                if frames:
                    frames[-1][1] += elapsed
        return measured

    with ExitStack() as stack:
        for name, owner, attr in SCOPES:
            stack.enter_context(patch.object(owner, attr, wrap(getattr(owner, attr), name)))
        # Parity/restore operates outside the root transaction timers; this
        # also independently checks the instrumented trace, not just final state.
        check = parity(cfg, reference, call, drive, signal, CHUNK)
    if frames or rows["transaction"]["calls"] != STEPS // CHUNK:
        raise AssertionError("incomplete transaction attribution")
    total = rows["transaction"]["inclusive_seconds"]
    exclusive_sum = sum(x["exclusive_seconds"] for x in rows.values())
    if abs(exclusive_sum-total) > max(1e-6, total*1e-6):
        raise AssertionError("nested phase attribution inconsistent")
    return {"scope_timing_kind": "serialized_host_wall_diagnostic",
            "synchronized_transaction_seconds": total,
            "scope_exclusive_sum_seconds": exclusive_sum,
            "scopes": rows, "instrumented_parity": check}


def run(device, *, sizes=(4096, 65536), modes=("fixed", "competitive"), runs=2):
    if not sizes or len(sizes)>2 or len(set(sizes))!=len(sizes) or any(
            type(n) is not int or not 1<=n<=65536 for n in sizes):
        raise ValueError("one or two unique sizes up to 65536")
    if not modes or len(set(modes))!=len(modes) or any(
            m not in ("fixed", "pair", "reward", "competitive") for m in modes):
        raise ValueError("invalid modes")
    if type(runs) is not int or not 1<=runs<=3:
        raise ValueError("invalid runs")
    if (device.type=="mps" and not torch.backends.mps.is_available()) or (
            device.type=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested accelerator unavailable; no CPU fallback")
    report={"benchmark_kind":"prepared_structural_profile_v1","environment":_metadata(device),
            "config":{"sizes":list(sizes),"modes":list(modes),"steps":STEPS,
                      "chunk":CHUNK,"dt_ms":DT_MS,"edges_per_cell":16,"seed":SEED,
                      "dtype":"float32","batch":1,"runs":runs,"substeps":2},
            "results":[],
            "limitations":["Synthetic workload, not cognition or biological fidelity.",
                           "Separate ordinary throughput pass; synchronization-heavy attribution is not normal execution.",
                           "Inclusive scopes nest; only exclusive scopes sum to synchronized transaction time.",
                           "Tensor-chunk residual includes inline projection, ring work, inline validation, trace assembly and synchronization/dispatch overhead; not projection alone.",
                           "CPU/MPS host wall times are not hardware kernel times."]}
    for count in sizes:
        base, drive, rewards, budget=learning_workload(count,STEPS,device)
        for mode in modes:
            cfg,signal=condition(base,rewards,budget,mode)
            reference=_ref(cfg)(drive,modulator=signal)
            call=_prepare(cfg)
            initial_check=parity(cfg,reference,call,drive,signal,CHUNK)
            act=activity(cfg,reference,STEPS)
            timing=_measure(call,drive,signal,CHUNK,runs)
            diagnostic=structural_pass(cfg,reference,call,drive,signal)
            # Neither the diagnostic nor its synchronized times are used to
            # calculate steady-state throughput.
            report["results"].append({"neurons":count,"edges":cfg.connectivity.edge_count,
                "mode":mode,"activity":act,"parity":initial_check,"timing":timing,
                "realtime":realtime_metrics(timing["median_seconds"],STEPS,count,DT_MS),
                "structural":diagnostic})
            del reference, call, cfg
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","mps","cuda"),required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=(4096,65536))
    p.add_argument("--modes",nargs="+",choices=("fixed","pair","reward","competitive"),
                   default=("fixed","competitive"))
    p.add_argument("--runs",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.threads<=8:
        p.error("threads must be between 1 and 8")
    torch.set_num_threads(a.threads)
    r=run(torch.device(a.device),sizes=a.sizes,modes=a.modes,runs=a.runs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    output=json.dumps(r,indent=2,allow_nan=False)
    a.output.write_text(output+"\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    main()
