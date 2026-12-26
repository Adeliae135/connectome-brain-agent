"""Bounded stage-level GPU profile; run only on an authorized, free CUDA machine."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import time
from pathlib import Path
from statistics import median

from evaluation.native_cuda_stage_trace import attribute

SIZES = (4096, 65536)
STEPS = 32
REPETITIONS = 3
FIELDS = ("spikes", "voltage_mV", "adaptation_pA", "excitatory_current_pA", "inhibitory_current_pA")
TRACE_LIMIT = 16 * 1024**2


def _exact(a, b, torch):
    """Byte equality distinguishes signed zero; checkpoint metadata must match too."""
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            raise AssertionError("tensor metadata mismatch")
        def raw(v):
            return v.detach().contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(raw(a), raw(b)):
            raise AssertionError("tensor bit pattern mismatch")
    elif isinstance(a, dict):
        if type(a) is not type(b) or a.keys() != b.keys():
            raise AssertionError("state fields mismatch")
        for k in a:
            _exact(a[k], b[k], torch)
    elif isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError("state sequence mismatch")
        for x, y in zip(a, b):
            _exact(x, y, torch)
    elif type(a) is not type(b) or (struct.pack(">d", a) != struct.pack(">d", b) if type(a) is float else a != b):
        raise AssertionError("state metadata mismatch")


class Capture:
    """Wrap the single prebuilt pybind call, never its implementation or inputs."""
    def __init__(self, module, torch, device, flags, edges, budget, tempdir):
        self.module, self.torch, self.device = module, torch, device
        self.flags, self.edges, self.budget = flags, edges, budget
        self.path, self.row = tempdir / "private-trace.json", None

    def native_learning_chunk(self, *args):
        if self.row is not None:
            raise RuntimeError("expected one extension call per profile")
        torch = self.torch
        torch.cuda.synchronize(self.device)
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
        ], record_shapes=False, with_stack=False, profile_memory=False) as prof:
            result = self.module.native_learning_chunk(*args)
            torch.cuda.synchronize(self.device)
        try:
            prof.export_chrome_trace(str(self.path))
            if self.path.stat().st_size > TRACE_LIMIT:
                raise ValueError("trace exceeds bounded input")
            self.row = attribute(json.loads(self.path.read_bytes()), self.flags, edges=self.edges,
                                 budget=self.budget, device=self.device.index)
        finally:
            self.path.unlink(missing_ok=True)
        return result


def run(neurons=4096):
    if type(neurons) is not int or neurons not in SIZES:
        raise ValueError("only bounded 4K and 65K probes are supported")
    import torch
    if not torch.cuda.is_available() or torch.version.cuda is None or getattr(torch.version, "hip", None):
        raise RuntimeError("actual NVIDIA CUDA and CUPTI/Kineto required; no CPU, ROCm or MPS fallback")
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiling is not enabled; do not substitute CPU launch durations")
    from core.heterogeneous_adex_circuit import HeterogeneousCircuitState
    from core.prepared_heterogeneous_circuit import PreparedLearningCircuit
    from evaluation.heterogeneous_circuit_benchmark import psutil
    from evaluation.heterogeneous_learning_benchmark import _check_prepared, condition, learning_workload
    from evaluation import native_cuda_learning_chunk as native

    device = torch.device("cuda", torch.cuda.current_device())
    # The extension build, eager comparison and the profiler need host headroom too.
    host_gib, gpu_gib = (3, 1) if neurons == 4096 else (5, 3)
    if psutil is None or psutil.virtual_memory().available < host_gib * 1024**3:
        raise RuntimeError(f"at least {host_gib} GiB of measured available host memory required")
    if torch.cuda.mem_get_info(device)[0] < gpu_gib * 1024**3:
        raise RuntimeError(f"at least {gpu_gib} GiB of measured free device memory required")
    if shutil.disk_usage(tempfile.gettempdir()).free < 64 * 1024**2:
        raise RuntimeError("insufficient temporary storage for a bounded trace")

    with torch.no_grad(), tempfile.TemporaryDirectory(prefix="adelie-cuda-stage-") as tmp:
        base, drive, mod, limit = learning_workload(neurons, STEPS, device)
        cfg, signal = condition(base, mod, limit, "competitive")
        circuit = native.NativeCudaChunkLearningCircuit(cfg, skip_zero_reward=True, skip_inactive_projection=True)
        module = circuit._native_chunk
        if cfg.connectivity.edge_count != neurons * 16:
            raise AssertionError("bounded workload edge count changed")
        if drive.dtype != torch.float32 or tuple(drive.shape) != (STEPS, 1, neurons):
            raise AssertionError("workload dtype/shape changed")
        flags = [bool(x) for x in signal[:, 0].ne(0).cpu().tolist()]
        if not any(flags) or all(flags) or not circuit._native_budget:
            raise AssertionError("competitive workload must exercise both budget paths")
        kwargs = {"modulator": signal}
        expected = circuit.simulate(drive, **kwargs)  # warm kernels/allocator before sampling
        reference = PreparedLearningCircuit(cfg).simulate(drive, **kwargs)
        errors = _check_prepared(reference, expected, cfg)  # same independent repo gate
        del reference
        spike_count = int(expected.spikes.sum())
        if not spike_count:
            raise AssertionError("benchmark lacks observable spikes")
        end = expected.final_state.to_sections(cfg)
        split = STEPS // 2
        first = circuit.simulate(drive[:split], modulator=signal[:split])
        restored = HeterogeneousCircuitState.from_sections(first.final_state.to_sections(cfg), cfg,
                                                           expected_logical_step=split)
        last = circuit.simulate(drive[split:], modulator=signal[split:], initial_state=restored)
        _exact(end, last.final_state.to_sections(cfg), torch)
        for field in FIELDS:
            _exact(getattr(expected, field), torch.cat([getattr(first, field), getattr(last, field)]), torch)
        del first, last, restored
        rows, controls = [], []
        edges = cfg.connectivity.edge_count
        def sample(profiled):
            capture = Capture(module, torch, device, flags, edges, True, Path(tmp)) if profiled else None
            try:
                if capture is not None:
                    circuit._native_chunk = capture
                torch.cuda.synchronize(device)
                t0 = time.perf_counter_ns()
                value = circuit.simulate(drive, **kwargs)
                torch.cuda.synchronize(device)
                dt = (time.perf_counter_ns() - t0) / 1000
            finally:
                circuit._native_chunk = module
            for field in FIELDS:
                _exact(getattr(expected, field), getattr(value, field), torch)
            _exact(end, value.final_state.to_sections(cfg), torch)
            if circuit.last_native_host_calls != 1:
                raise AssertionError("native host-call count changed")
            if profiled:
                if capture.row is None or capture.row["kernel_count"] != circuit.last_native_dispatches:
                    raise AssertionError("native dispatch count mismatch")
                rows.append(capture.row)
            else:
                controls.append(dt)
        for rep in range(REPETITIONS):
            for profiled in ((False, True) if rep % 2 == 0 else (True, False)):
                sample(profiled)
        return {"kind": "native_cuda_stage_attribution_v1", "neurons": neurons, "edges": edges,
                "steps": STEPS, "dtype": "float32", "activity": "deterministic stress",
                "learning": "competitive", "batch": 1, "cuda_device": torch.cuda.get_device_name(device),
                "torch": str(torch.__version__), "cuda_build": str(torch.version.cuda),
                "native_wrapper_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                "rewarded_steps_0_based": [i for i, x in enumerate(flags) if x],
                "profiled_rows": rows, "unprofiled_full_simulate_wall_us": controls,
                "unprofiled_full_simulate_median_wall_us": median(controls),
                "independent_prepared_max_abs_errors": errors, "observed_spikes_per_run": spike_count,
                "bitwise_profiled_and_unprofiled_outputs_and_checkpoint": True,
                "bitwise_split_checkpoint_continuation": True,
                "limits": "Profiled native device interval only; unprofiled wall controls include full API. "
                          "Do not subtract the two or infer speedup, end-to-end launch overhead, or large-scale timing."}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons", type=int, choices=SIZES, default=SIZES[0])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("refusing to overwrite an existing report")
    report = run(args.neurons)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
