# Free hardware benchmark protocol

For this public repository, the **Free Hardware Neural Benchmarks** workflow uses
only standard GitHub-hosted Linux x86-64, Linux ARM64, Windows x86-64, and
macOS ARM64 runners. It is triggered by changes to its evaluation code or by
manual dispatch; it is not a periodic GPU workload. Standard public runners
are documented at [GitHub hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
If the repository becomes private, the workflow's benchmark job is skipped.
A macOS ARM64 virtual runner is not a dedicated M1 Max workstation.

The benchmark uses the same deterministic synthetic graph and input per device,
float32, two CPU threads, 64 outer steps of 0.2 ms, two AdEx substeps, 16 directed
edges per cell, and 2/3 warmup/measured runs. Latencies include construction of
delay projectors, configuration hashing, integration, traces, and checkpoint
output (not input synthesis). The existing matched dense/sparse LIF benchmark
runs on each CPU with identical settings. Memory measurements are sampled
process RSS in a separate run. GPU memory fields are labeled by distinct
measurement semantics and not directly compared across backends. Accelerator
measurements require the actual device and use synchronization and a bounded
CPU parity test; no implicit fallback is counted as GPU performance.

## Initial Dot cloud CPU measurement

Measured 2026-12-23 on Linux x86-64, Python 3.12.16, PyTorch 2.16.0+cpu,
two torch threads, three repeats (median), batch one. Synthetic fixed-weight
AdEx with four integer event delays, no training or empirical parameter claims:

| Neurons | Edges | 64 steps (ms) | Neuron-steps/s | Peak process RSS (MiB, sampled) |
|---:|---:|---:|---:|---:|
| 128 | 2,048 | 44.94 | 182,297 | 274.8 |
| 1,024 | 16,384 | 128.46 | 510,174 | 280.1 |
| 4,096 | 65,536 | 407.96 | 642,577 | 296.9 |

The checkpoint continuation checks passed in each case. These are software
reference API measurements on shared virtual infrastructure, not whole-brain
simulation or cognitive benchmarks. RSS includes Python/PyTorch and is not
incremental graph storage. No CUDA or MPS device was available in this cloud
measurement.

## Reuse on another permitted free research runtime

After cloning this public repository at the tested commit and installing
PyTorch with the appropriate device support and optional `psutil` and `numpy`:

```bash
python -m evaluation.heterogeneous_circuit_benchmark --device cpu --include-matched --output benchmark-cpu.json
python -m evaluation.heterogeneous_circuit_benchmark --device cuda --output benchmark-cuda.json
python -m evaluation.heterogeneous_circuit_benchmark --device mps --output benchmark-mps.json
```

Do not purchase compute or use an accelerator unless the runtime actually
provides it under its free research terms. Colab and Kaggle GPU availability
is quota-dependent and not asserted by this protocol.
