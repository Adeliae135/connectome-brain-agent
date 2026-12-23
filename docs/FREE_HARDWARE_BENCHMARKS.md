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

## Verified standard runner comparison

[Workflow 51252955925](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51252955925)
(PR #310, 2026-12-23) completed all four CPU runners and an actual MPS run.
Same float32 4,096 neurons / 65,536 edges / 64 integration steps; three timing
repeats after two warmups, two torch CPU threads:

| Runner | 64 steps (ms) | Neuron-steps/s | Sampled process RSS (MiB) |
|---|---:|---:|---:|
| macOS ARM64 CPU | 288.49 | 908,688 | 296.7 |
| Linux x86-64 CPU | 294.14 | 891,218 | 376.8 |
| Linux ARM64 CPU | 398.54 | 657,754 | 364.3 |
| Windows x64 CPU | 512.03 | 511,974 | 285.3 |
| macOS ARM64 MPS | 2,570.85 | 101,968 | 415.6 |

All three sizes (128/1024/4096) passed checkpoint continuation on all five
device runs; all reported matching spike totals for those sizes. The separate
32-neuron CPU/MPS comparison had zero reported voltage, adaptation, E/I
current and spike error. MPS live memory was 6.75 MiB at the sampled boundary,
not a peak. CUDA was not present on these runners. MPS was approximately 8.9x
slower than CPU for the 4096-neuron reference API case. Repeated per-step host
synchronization and validation are plausible contributors, not measured causes;
profile and compare an optimized path against the same benchmark before making
an accelerator recommendation. The M1 runner is virtualized and is not M1 Max.

## Verified Colab free NVIDIA Tesla T4 comparison

Measured 2026-12-23 with the public repository at commit
`943a3f3c4b95be82acfb6a455150c9aacdd26717` (#310), using a legitimately
allocated free T4 runtime. Linux x86-64, Python 3.13.18, PyTorch 2.14.1+cu130,
CUDA 13.0, 2 CPU threads, float32, same 64-step input/graph and 2 warmups/3
measured repetitions as the standard runner protocol. CPU and CUDA were
measured on the same Colab runtime, then the GPU allocation was released.

| Neurons | CPU ms | T4 CUDA ms | CPU neuron-steps/s | CUDA neuron-steps/s | CUDA peak allocated (MiB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 129.81 | 307.19 | 63,105 | 26,668 | 0.42 |
| 1,024 | 277.72 | 365.18 | 235,982 | 179,462 | 3.14 |
| 4,096 | 737.05 | 575.43 | 355,666 | 455,559 | 12.56 |

The isolated 32-neuron CPU/CUDA parity test had zero reported voltage,
adaptation and E/I current errors, and zero spike mismatches. Both backends
passed checkpoint continuation at all three sizes with identical total spikes
(96, 554, and 2142). On this runtime, T4 became faster only at the largest
tested size (1.28x speedup versus its host CPU). Backend and software versions
differ from the standard runners, so cross-host speed ratios are descriptive,
not hardware-only conclusions. GPU allocation is not total device use;
host-process RSS at 4096 cells was approximately 598 MiB CPU and 1,023 MiB CUDA,
including libraries. No claims about RTX-class cards, larger networks, or
real-time whole-brain operation are implied.

## Prepared fixed-weight runtime comparison

`--compare-prepared` adds an opt-in matched comparison to the existing
benchmark. The ordinary reference call remains unchanged in semantics.
The prepared path owns a detached fixed graph, partitions polarity/delay
indexes once, caches neuron parameter vectors and synaptic decays, and
shares the same numerical kernels. It validates current and input checkpoint
before starting and all outer-step trace values (including total current)
and the complete output checkpoint before returning an atomic result. It
rejects nonfinite results and does not publish partial state. Plasticity is
not supported by the prepared fixed path.

The comparison measures both **cold** preparation+execution (fair to the
ordinary full API latency) and **cached** execution (reusing preparation),
with each path synchronized and repeated identically. It checks continuous
trajectory and checkpoint parity against the reference. A CPU-side
operator profile of 32 neurons/16 steps records `aten::item` and
`aten::_local_scalar_dense` calls. Counts are evidence of host scalar
materialization, not a direct GPU synchronization-stall measurement.

Initial Dot cloud CPU comparison on 2026-12-23, 2 threads, same 64-step
workloads and 3 repeats after 2 warmups:

| Neurons | Reference ms | Prepared cold ms | Prepared cached ms | Cold / cached speedup |
|---:|---:|---:|---:|---:|
| 128 | 56.54 | 34.69 | 25.75 | 1.63x / 2.20x |
| 1,024 | 167.84 | 98.42 | 65.71 | 1.71x / 2.55x |
| 4,096 | 658.47 | 382.96 | 228.83 | 1.72x / 2.88x |

Both paths matched all recorded traces (zero error and spike mismatches) and
checkpoint continuation at each size. The separate CPU profile counted
416 scalar materializations in the reference versus 20 with cached
preparation, a 95.2% reduction. This is a controlled engineering comparison,
not proof of GPU acceleration: the same comparison is included in the
free standard-runner CPU/MPS workflow; CUDA may be run with
`--device cuda --compare-prepared` on a legitimately allocated accelerator.

### Verified prepared path, standard runners and Colab

[Workflow 51259225785](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51259225785)
(PR #314) completed all four CPU runners and actual MPS. On the identical
4096-neuron / 65536-edge / 64-step workload:

| Device | Reference ms | Prepared cold ms | Prepared cached ms | Cached speedup |
|---|---:|---:|---:|---:|
| macOS ARM64 CPU | 470.03 | 293.72 | 174.62 | 2.69x |
| macOS ARM64 MPS | 3786.21 | 438.47 | 194.63 | 19.45x |
| Linux x86-64 CPU | 417.07 | 309.07 | 186.88 | 2.23x |
| Linux ARM64 CPU | 407.03 | 292.96 | 180.69 | 2.25x |
| Windows x64 CPU | 520.22 | 353.90 | 218.84 | 2.38x |

All three sizes passed checkpoint continuation and had zero trace error or
spike mismatches. The 32-neuron CPU profile counted 416 to 20 scalar
materializations on all four CPU runners.

Colab free Tesla T4 was retested at merged commit
`5b0fca67336d11eb3092d784155f1fcb3e4b0b20`, Python 3.13.18, PyTorch
2.14.1+cu130, same two CPU threads and timing protocol:

| Neurons | CPU reference / cold / cached (ms) | T4 reference / cold / cached (ms) |
|---:|---:|---:|
| 128 | 112.83 / 70.17 / 53.69 | 280.19 / 116.12 / 105.75 |
| 1,024 | 244.66 / 147.70 / 124.90 | 395.92 / 183.60 / 226.92 |
| 4,096 | 833.26 / 447.26 / 306.95 | 555.77 / 431.75 / 264.88 |

At 4096 cells cached T4 execution is 2.10x faster than its reference and
1.16x faster than its host cached CPU. All reported trace errors and spike
mismatches were zero; checkpoint continuation passed at all three sizes.
The 64 simulated steps cover only 12.8 ms of model time; 264.88 ms wall
time is not real-time simulation. These ratios compare paths within the
same run, not different physical hosts or plasticity-enabled circuits.

## Sparse local-learning runtime benchmark

`python -m evaluation.heterogeneous_learning_benchmark --device cpu --output report.json`
(and actual `mps` or `cuda` where available) compares fixed weights,
arrival-timed pair-STDP, delayed three-factor reward, and three-factor
with the incoming excitatory competition cap. Reuses the heterogeneous
benchmark topology (16 directed edges/cell, 4 delays, 128/1024/4096 cells,
float32, batch1, 64 steps at 0.2 ms and two substeps), with identical
deterministic strong pulses across modes for a nontrivial learning load.
The eight reward pulses alternate sign; competition budget equals the
maximum initial target's incoming excitatory weight sum. This is a
synthetic stress case, not biological firing-rate calibration.
Each measured mode includes validation, allocation, trace and checkpoint
creation. Unmeasured checkpoint roundtrip verifies full trace, spikes
and complete restored state including weights/eligibility/history/pending
events. An independent 32-neuron/16-step comparison checks actual
accelerators against CPU without permitting fallback.

Initial Dot cloud CPU measurements, 2026-12-23, two threads, 2 warmups
and 3 measured repeats (median ms):

| Neurons | Fixed | Pair-STDP | Three-factor | Competitive |
|---:|---:|---:|---:|---:|
| 128 | 66.69 | 105.42 | 98.09 | 114.20 |
| 1024 | 168.84 | 269.45 | 362.03 | 409.23 |
| 4096 | 871.90 | 782.47 | 920.43 | 1134.72 |

At 4096 neurons/65,536 edges, competitive mode produced 30,038 spikes,
updated 52,392 excitatory batch edges, processed about 231,021
neuron-steps/s, and stored 819,200 bytes (0.78125 MiB) in plasticity
checkpoint tensors, excluding neural state and metadata. Pair-STDP
plasticity tensors took 557,056 bytes. Sampled process RSS ranged 298.2
to 304.3 MiB across the four 4096-cell modes. All 12 mode/size checkpoint
continuation checks passed, and all modes emitted the same spike counts
in this particular externally driven case. The competitive circuit
simulated only 12.8ms in 1.135s wall-clock; not real-time.
The pair-mode median was lower than fixed at 4096 in this virtual-host
run; the measurement is not a claim that learning is inherently faster.
The separate CPU 32-neuron/16-step scalar profile counted 416 / 568 /
798 / 896 `aten::item` calls (same counts for `aten::_local_scalar_dense`)
for fixed / pair / reward / competitive. GPU synchronization stalls
are not directly measured; this is a profiling lead for the learning
runtime's next optimization. Prior fixed benchmark values use a
different less-active input and should not be compared as speedups.
