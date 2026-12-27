"""Opt-in same-horizon CUDA packed-edge screen, strict #527 gates, no allocation."""
import argparse
from pathlib import Path
import time

import torch
from evaluation import native_cuda_learning_chunk as native
from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
from evaluation.native_cuda_learning_scale_benchmark import threshold
from evaluation.native_cuda_scaled_shard import write_report
from evaluation.matched_neural_step_benchmark import _metadata
from evaluation.native_cuda_budget_long_benchmark import (
    Deadline, memory_preflight, validate_trajectory, native_stream,
)
from evaluation.native_cuda_budget_long_plan import deadline_limit
from evaluation.native_cuda_packed_edge_learning_builder import git_blob
from evaluation.native_cuda_packed_edge_learning_circuit import NativeCudaPackedEdgeLearningCircuit
from evaluation.native_cuda_packed_edge_learning_plan import (
    SPEC, KINDS, SOURCE_BLOBS, MODULES, timing_summary, validate_report, encoding_admission,
)


@torch.no_grad()
def run(output, deadline_seconds=None):
    timeout = deadline_limit(SPEC, deadline_seconds)
    if output.exists() or output.with_suffix(output.suffix + ".tmp").exists():
        raise FileExistsError("refusing to overwrite measurement")
    if not torch.cuda.is_available() or torch.version.cuda is None or getattr(torch.version, "hip", None):
        raise RuntimeError("actual NVIDIA CUDA required")
    location = Path(native.__file__).resolve().parent
    if any(git_blob(location / p) != v for p, v in SOURCE_BLOBS.items()):
        raise RuntimeError("checked isolated source blob mismatch")
    n, t, c, edges = (SPEC[k] for k in ("neurons", "steps", "chunk", "edges"))
    device = torch.device("cuda", torch.cuda.current_device())
    report = dict(kind="native_cuda_packed_edge_learning_long_v1", status="in_progress",
                  condition=SPEC, environment=_metadata(device), source_blobs=SOURCE_BLOBS,
                  profile_requested=False, deadline_seconds=timeout,
                  progress={"phase": "preflight"},
                  limitations="One synthetic full-learning condition. Packed local update metadata width; not measured memory traffic or total state reduction. No identity stacking, no automatic promotion.")
    report["environment"]["cuda_device_name"] = torch.cuda.get_device_name(device)
    deadline = Deadline(timeout)
    def publish():
        write_report(output, report)
    publish()
    try:
        report["preflight"] = memory_preflight(SPEC, device)
        report["encoding_admission"]=encoding_admission(report["preflight"]); publish()
        if not report["encoding_admission"]["allowed"]:
            report["status"] = "blocked_memory"
            raise RuntimeError("strict memory admission refused")
        deadline.check("workload construction")
        cfg, drive, reward, budget = learning_workload(n, t, device)
        cfg, signal = condition(cfg, reward, budget, "competitive")
        if cfg.max_delay != 4 or cfg.connectivity.edge_count != edges or tuple(drive.shape) != (t, 1, n):
            raise AssertionError("matched workload shape changed")
        if int((signal > 0).sum()) != t//16 or int((signal < 0).sum()) != t//16:
            raise AssertionError("matched reward schedule changed")
        report["progress"] = {"phase": "native_extension_build"}; publish()
        deadline.check("baseline native construction")
        base = native.NativeCudaChunkLearningCircuit(cfg, skip_inactive_projection=True,
                                                      compact_indices=False, four_delay_projection=False,
                                                      budget_identity=False, budget_identity_profile=False)
        deadline.check("packed-edge native construction")
        cand = NativeCudaPackedEdgeLearningCircuit(cfg)
        circuits = dict(base=base, packed_edge=cand)
        report["native_modules"] = {k: v._native_chunk.__name__ for k, v in circuits.items()}
        if report["native_modules"] != MODULES or any(
                v._four_delay_projection or v._budget_identity or v._budget_identity_profile or v._native_compact_endpoints
                for v in circuits.values()):
            raise AssertionError("wrong or stacked variant")
        deadline.check("threshold")
        # Logical descriptor widths, not hardware transactions. Same private
        # int64 delay slot and clone, so no additional retained metadata.
        report["logical_update_metadata_width"]=dict(
            baseline_bytes_per_edge=25,candidate_bytes_per_edge=8,
            logical_byte_width_difference_over_horizon=17*edges*t,persistent_extra_bytes=0)
        report["threshold"] = threshold(cfg, circuits, device); publish()
        # The #527 validator labels the second circuit's restore result
        # "identity_restore". Here its mechanical two-circuit comparison
        # is reused unchanged with the isolated packed-edge kernel in that slot.
        # Relabel it accurately before publishing any completed evidence.
        validation, _ = validate_trajectory(cfg, drive, signal,
                    {"base": base, "identity": cand}, SPEC, deadline, report, publish)
        validation["packed_edge_restore"] = validation.pop("identity_restore")
        report["validation"] = validation; publish()
        for circuit in circuits.values():
            state = native_stream(circuit, drive, signal, c, deadline); del state
        torch.cuda.synchronize(device)
        counters = {k: (v.native_steps, v.native_chunk_calls) for k, v in circuits.items()}
        report["samples_seconds"] = {k: [] for k in KINDS}; report["sample_orders"] = []
        report["progress"] = {"phase": "paired warm timing"}; publish()
        for rep in range(5):
            order = KINDS if rep % 2 == 0 else KINDS[::-1]
            report["sample_orders"].append(list(order))
            for k in order:
                deadline.check(k + " timed sample"); torch.cuda.synchronize(device)
                start = time.perf_counter()
                state = native_stream(circuits[k], drive, signal, c, deadline)
                torch.cuda.synchronize(device)
                report["samples_seconds"][k].append(time.perf_counter() - start); del state
            publish()
        report["native_calls"] = {k: dict(steps=v.native_steps-counters[k][0],
                chunks=v.native_chunk_calls-counters[k][1], last_dispatches=v.last_native_dispatches,
                host_calls=v.last_native_host_calls) for k, v in circuits.items()}
        report.update(timing_summary(report["samples_seconds"]))
        deadline.check("complete report")
        report.pop("progress", None); report["status"] = "complete"
        validate_report(report); publish()
    except Exception as exc:
        report["status"] = ("blocked_time_budget" if isinstance(exc, TimeoutError) else
                            "blocked_memory" if report.get("status") == "blocked_memory" else "failed")
        report["blocker"] = str(exc); publish()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-seconds", type=int)
    args = parser.parse_args()
    run(args.output, args.deadline_seconds)
