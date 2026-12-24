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

### Verified standard runner and Colab learning results

[Workflow 51270770876](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51270770876)
(PR #321) passed the four standard CPU runners and an actual MPS run.
Same 4096 neurons / 65,536 edges / 64 steps (12.8ms simulated):

| Device | Fixed ms | Pair ms | Reward ms | Competitive ms |
|---|---:|---:|---:|---:|
| Windows x64 CPU | 281.84 | 357.22 | 479.39 | 517.51 |
| Linux x64 CPU | 324.02 | 446.75 | 552.37 | 591.06 |
| Linux ARM64 CPU | 408.27 | 564.57 | 699.22 | 761.05 |
| Mac ARM64 CPU | 416.88 | 662.34 | 909.62 | 885.33 |
| Mac ARM64 MPS | 2462.56 | 3124.97 | 4122.36 | 4187.85 |

All three sizes and four modes passed complete checkpoint continuation
on each device; MPS had zero reported trace errors and spike mismatches
on the independent 32-cell/16-step CPU comparison. All 4096 workloads
emitted 30,038 spikes and learning updated 52,392 edges. CPU scalar
profile counts 416/568/798/896 reproduced across all four CPU runners.
Standard runners are virtualized; differences are not hardware-only.

Measured on a legitimately allocated free Colab Tesla T4 runtime at
merged commit `587abd6a1bc18344b9626a2231b2606e3c1371ef`, Python
3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, two CPU threads, same protocol:

| Neurons | CPU fixed/pair/reward/competitive (ms) | CUDA fixed/pair/reward/competitive (ms) |
|---:|---:|---:|
| 128 | 115.89 / 154.88 / 188.42 / 239.89 | 262.94 / 349.91 / 456.78 / 638.11 |
| 1024 | 244.68 / 375.27 / 479.02 / 550.58 | 333.08 / 423.05 / 697.61 / 588.84 |
| 4096 | 646.62 / 1022.52 / 1327.38 / 1414.18 | 543.36 / 639.81 / 1004.14 / 831.87 |

Competitive T4 at 4096 processed 315,126 neuron-steps/s (1.70x its
host CPU), with 15,107,072 bytes peak CUDA allocation (14.41 MiB).
Every size/mode passed checkpoint continuation on both devices; the
independent 32-cell CPU/CUDA comparison had zero spike mismatches,
max voltage error 7.63e-6 mV, max excitatory-current error 2.14e-4 pA
and full checkpoint parity within declared tolerances. All 4096
workloads matched spike totals and learning edge changes. Runtime
was released after the benchmark. Neither 832ms nor 4,188ms MPS
is real-time for 12.8ms of simulated dynamics.

### Prepared learning runtime

`--compare-prepared-learning` adds a matched comparison of the opt-in
`PreparedLearningCircuit` for pair-STDP, three-factor reward and
competition. It reuses the same arrival/weight-update and neural
integration kernels, owns a detached graph and caches delay/polarity
partitions and neuron vectors. Every intermediate learning state is
checked on device for finite traces, signed eligibility, inhibitory
immutability, weight bounds and the optional excitatory budget; invalid
updates (including overflow later concealed by clamping) accumulate a
device validity flag and cause rejection of the complete chunk. Input
and boundary checkpoints, all outer traces and currents are validated
before returning, with no caller state mutation on failure. Fixed-only
preparation remains a separate API.

Dot CPU comparison, 2026-12-23, same pulsed workload, 2 warmups/3 repeats,
median milliseconds:

| Neurons | Mode | Reference | Prepared cold | Prepared cached | Cached speedup |
|---:|---|---:|---:|---:|---:|
| 128 | Pair | 80.89 | 52.62 | 46.23 | 1.75x |
| 128 | Reward | 103.59 | 59.79 | 57.49 | 1.80x |
| 128 | Competitive | 120.93 | 76.74 | 68.57 | 1.76x |
| 1024 | Pair | 320.19 | 179.07 | 132.83 | 2.41x |
| 1024 | Reward | 395.18 | 236.42 | 172.32 | 2.29x |
| 1024 | Competitive | 443.42 | 256.67 | 281.26 | 1.58x |
| 4096 | Pair | 1000.08 | 554.86 | 524.86 | 1.91x |
| 4096 | Reward | 985.00 | 919.78 | 525.36 | 1.87x |
| 4096 | Competitive | 1091.35 | 1226.48 | 993.89 | 1.10x |

All nine optimized cases matched every reported trace with zero error
and zero spike mismatches and passed complete checkpoint parity and
continuation. The CPU 32-neuron/16-step profile counted pair 568→34,
reward 798→37, and competitive 896→47 scalar materializations
(`aten::item` and `aten::_local_scalar_dense` counts agree).
This reduces host materializations by about 94%, 95%, and 95%;
it does not directly measure accelerator stalls. Cached competitive
CPU gain at 4096 was modest and cold preparation slower than reference;
the variable shared-host results do not establish uniform speedups.
Actual accelerator speedup and workload scaling require the matching
hardware workflow and CUDA measurement.

#### Verified prepared learning on standard runners and free T4

[Workflow 51275294765](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51275294765)
(PR #322) completed all four CPU jobs and actual MPS. At 4096 cells,
65,536 edges / 64 steps, the median reference / cold / cached times in
milliseconds are:

| Device | Pair | Reward | Competitive |
|---|---:|---:|---:|
| Linux x64 CPU | 467.26 / 352.16 / 238.04 | 563.62 / 378.66 / 269.11 | 601.90 / 424.12 / 298.09 |
| Linux ARM64 CPU | 552.70 / 427.29 / 297.31 | 676.56 / 459.00 / 329.26 | 745.99 / 503.17 / 370.23 |
| Windows x64 CPU | 543.66 / 417.09 / 291.97 | 726.64 / 447.75 / 347.67 | 752.88 / 533.62 / 368.36 |
| Mac ARM64 CPU | 459.75 / 326.65 / 246.94 | 593.39 / 487.83 / 393.21 | 1028.28 / 608.29 / 530.59 |
| Mac ARM64 MPS | 3415.73 / 419.96 / 249.65 | 2789.80 / 598.97 / 409.64 | 3619.08 / 449.36 / 274.17 |

The actual MPS cached speedups were 13.68x, 6.81x and 13.20x
respectively; the competitive MPS path processed about 956k neuron-steps/s.
All device/size/mode prepared comparisons had zero spike mismatch and
passed full checkpoint parity and continuation. CPU trace errors were
zero; MPS competitive 4096 had rounding-level max voltage error
1.14e-5 mV and excitatory-current error 3.05e-4 pA. Every CPU runner
reproduced scalar materialization counts 568→34, 798→37 and 896→47.

Actual free Colab Tesla T4 at merged commit
`ae3cdc887fe942b8243caee236d62a38abe027e2`, Python 3.13.18, Torch
2.14.1+cu130, CUDA 13, two CPU threads; same-run CUDA milliseconds:

| Neurons | Pair reference/cold/cached | Reward reference/cold/cached | Competitive reference/cold/cached |
|---:|---:|---:|---:|
| 128 | 364.82 / 289.47 / 267.71 | 458.28 / 231.03 / 208.32 | 530.43 / 267.21 / 262.68 |
| 1024 | 445.44 / 419.60 / 228.07 | 547.28 / 298.96 / 260.63 | 603.88 / 348.22 / 290.20 |
| 4096 | 690.62 / 551.99 / 357.91 | 805.53 / 546.65 / 400.49 | 866.32 / 601.50 / 674.82 |

At 4096 cached T4 speedups were 1.93x, 2.01x and 1.28x; competitive
cold was faster than cached in this shared runtime measurement.
All nine prepared cases passed complete checkpoint parity/continuation
and zero spike mismatch. Max competitive 4096 error was 7.63e-6 mV and
2.44e-4 pA excitatory current, within declared bounds. The independent
small CPU/CUDA parity check passed in every mode. The ephemeral free
GPU allocation was released after successful measurement. GPU and CPU
latencies here are throughput—not energy or biological performance.

### Skip provably inactive reward updates

Prepared three-factor learning now snapshots the finite modulation tensor
and transfers a per-time-step boolean activity schedule to the host once
per chunk (no per-step device synchronization). If every batch item is
zero at that step, arrival/post/eligibility and spike-history updates
still run, but the exact previously checked weight tensor is retained;
proportional budget sums and weight projection are unnecessary. All
intermediate eligibility/delta/conductance/trace validity checks and
complete input/output checkpoint checks remain. Active mixed batches
still use the full update. An unrepresentable learning rate disables
skipping so numerical failures are not concealed. The public
`PreparedLearningCircuit(config, skip_zero_reward=False)` constructor
option runs the same prepared kernel with all-step updates for an ablation;
it does not change the numerical configuration fingerprint.

The existing `--compare-prepared-learning` report now includes this
same-run diagnostic. Local Dot CPU measurement (2026-12-23, 2 warmups,
3 repeats, 64 steps including eight nonzero reward steps):

| Neurons | Reward dense / skip ms | Competitive dense / skip ms |
|---:|---:|---:|
| 128 | 54.74 / 65.54 | 66.57 / 63.70 |
| 1024 | 150.15 / 129.79 | 186.15 / 149.85 |
| 4096 | 704.60 / 468.38 | 555.91 / 527.29 |

At 4096 the incremental cached speedup was 1.50x reward and 1.05x
competitive; small reward case was slower (0.84x). Full same-run
reference / prepared cold / cached was 1174.32/655.11/468.38ms reward
and 1321.06/724.00/527.29ms competitive. CPU 32-cell/16-step profiler
for the competitive mode showed `aten::scatter_add_` calls 163→135
(dense vs skipped), with scalar counts still 47. Exactly 14 of 16
steps have zero modulation; two incoming-weight reductions are avoided
on each of them. Across all sizes and modes, original vs prepared had
zero trace error or spike mismatch with complete checkpoint parity
and continuation; dense vs skipped reward/competitive parity also passed.
The sequential timing and shared-runner variation prevent a claim of
uniform speedup. Actual MPS/CUDA speedup needs device measurements.

#### Verified zero-reward ablation on standard runners

[Workflow 51279629986](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51279629986)
(PR #323) succeeded on all four CPU runners and actual MPS.
For 4096 cells, 65,536 edges, 64 steps including eight reward pulses,
the same-run all-step cached / skipped cached times (ms) were:

| Device | Reward | Competitive |
|---|---:|---:|
| Linux x64 CPU | 273.91 / 248.17 | 311.04 / 253.63 |
| Linux ARM64 CPU | 329.39 / 297.86 | 368.62 / 304.21 |
| Windows x64 CPU | 518.80 / 471.19 | 595.72 / 489.69 |
| Mac ARM64 CPU | 340.53 / 278.23 | 384.23 / 320.28 |
| Mac ARM64 MPS | 206.98 / 214.93 | 252.85 / 212.94 |

Competitive incremental speedup was 1.20–1.23x CPU, 1.19x MPS;
uncapped reward on MPS was slightly slower (0.96x). MPS competitive
reference-to-cached was 2906.65 / 212.94 ms (~1.23M neuron-steps/s,
13.65x); this is not real time (12.8 ms simulated time). All size/mode
checkpoint, continuation, full trace and skip ablation checks passed,
zero spike mismatches; MPS competitive 4096 rounding error at most
7.63e-6 mV and 3.66e-4 pA excitatory current. Every runner recorded
30,038 spikes and 52,392 changed excitatory edges at 4096.
No new CUDA measurement for this small change.

### Bounded streaming learning scale

`python -m evaluation.heterogeneous_learning_scaling --device cpu --sizes 4096 16384 65536 --steps 16 --chunk-steps 8 --runs 1 --output artifacts/scale.json`

This separate benchmark deliberately uses shorter traces and two sequential
chunks, not the 64-step workloads above. Each mode uses the same deterministic
16 edges/cell and pulsed drive, with two signed reward events for competitive
learning. Each chunk returns the checkpoint for the next; all trace fields
and the complete checkpoint are checked against the independent reference
at each boundary. A prepared checkpoint is serialized to sections and
restored after the first chunk before verifying the continuation. Timings
exclude parity/serialization but include the ordinary runtime checks.
Input drive is pre-generated, and the timed stream retains no earlier
trace. Memory is sampled in a separate pass. A single sample is exploratory,
not a robust hardware ranking.

Dot cloud CPU, 2026-12-23, x86_64, Python 3.12.16, PyTorch 2.16.0+cpu,
float32, batch 1, two threads. All times seconds, sampled process RSS MiB:

| Neurons / edges | Rule | Preparation | One fingerprint | Reference stream | Prepared stream | Speedup | Prepared RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| 4096 / 65,536 | Fixed | 0.164 | 0.338 | 0.734 | 0.383 | 1.92x | 295.7 |
| 4096 / 65,536 | Competitive | 0.143 | 0.101 | 0.956 | 0.430 | 2.22x | 298.4 |
| 16384 / 262,144 | Fixed | 0.783 | 0.417 | 3.164 | 1.892 | 1.67x | 349.5 |
| 16384 / 262,144 | Competitive | 0.885 | 0.417 | 4.496 | 2.678 | 1.68x | 366.5 |
| 65536 / 1,048,576 | Fixed | 3.301 | 1.571 | 12.796 | 8.742 | 1.46x | 592.3 |
| 65536 / 1,048,576 | Competitive | 3.220 | 1.601 | 16.322 | 9.851 | 1.66x | 638.5 |

All six cases had exact CPU trace parity (max absolute error zero),
zero spike mismatches, matching complete checkpoint at every boundary
and successful restored continuation. Competitive changed edges were
50,910 / 203,812 / 816,030; spike fraction 0.125 in each case.
At 65,536 neurons, total competitive checkpoint tensors were
16,252,928 bytes (15.50 MiB), one retained 8-step trace 8,912,896 bytes
(8.5 MiB); reference RSS 679.8 MiB and prepared RSS 638.5 MiB.
The prepared path processed ~106,441 neuron-steps/s at this scale,
3.2 ms simulated time in 9.851 s wall-clock. RSS includes runtime,
allocator and Python overhead; it is not a model tensor-size estimate.

The isolated configuration fingerprint takes about 1.6 seconds at
1M edges. The prepared path still verifies the configuration fingerprint
repeatedly at checkpoint boundaries: this is a concrete candidate for
the next profile/optimization (separately measured, not an exclusive
attribution of stream time). Preserve the original fingerprint contract,
private prepared graph ownership, independent validation and checkpoint
rejection of mismatches. Larger-case accelerator latency and memory
are not yet measured.

#### Bound prepared configuration validation

The prepared runtime now takes its own detached graph and copies the
immutable parameter records, binds the original circuit and neuron
fingerprints once at preparation, and checks supplied boundary checkpoint
fingerprints against those exact values. Every state shape, device, dtype,
logical step, neuron order, finite/bounds, inhibition, eligibility,
budget and pending-event check remains. Exact graph tensor guards at the
start and end of the chunk additionally reject changes to the private
graph, including writes bypassing tensor version counters and signed-zero
changes. Public configuration fingerprint calculation, serialization,
restore and reference validation still recompute the full digest.
This is ownership-based optimization, not a security sandbox against
arbitrary in-process modification of private internals. The independent
`recheck_configuration=True` diagnostic keeps the identical graph guards
and numerical kernels but recomputes full configuration digests and
learner checks at the boundaries. No checkpoint schema or hash format
changes.

`python -m evaluation.heterogeneous_learning_scaling --sizes 4096 16384 65536 --modes competitive --runs 2 --compare-rehash --output artifacts/scale-rehash.json`

Dot cloud x86_64 CPU, 2026-12-23, Python 3.12.16, PyTorch 2.16.0+cpu,
two threads. Two eight-step chunks, same #324 workload (16 steps,
two signed reward pulses). Two measured runs per condition following
parity warmup; memory and fingerprint profiling in separate passes.

| Neurons | Preparation seconds | Reference seconds | Full rehash seconds | Bound seconds | Same-kernel speedup |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 0.248 | 1.158 | 0.850 | 0.130 | 6.55x |
| 16,384 | 1.505 | 4.332 | 2.827 | 0.271 | 10.41x |
| 65,536 | 4.927 | 16.748 | 10.513 | 1.263 | 8.32x |

For the 65,536-cell case, one instrumented full-rehash stream took
10.657 s, including 3 circuit-fingerprint calls totaling 5.782 s and
8 neuron-fingerprint calls totaling 5.756 s. The circuit time includes
nested neuron calls; do not add the two durations. The bound stream
made zero calls to either fingerprint calculation after preparation
and took 1.031 s in that separate profile. The measured median bound
throughput was about 830,142 neuron-steps/s; 3.2 ms simulated time in
1.263 s wall time is not real-time operation. Preparation is slower
than the previous uncached static snapshot, so cold end-to-end latency
must include the 4.927 s one-time cost. At this scale, sampled RSS
for the bound stream was 607.3 MiB including runtime and Python/allocator
memory; this is not a hardware-independent memory guarantee. A separate
full-rehash memory measurement keeps both instances alive and is not a
fair memory comparison.

All three sizes matched the reference and full-rehash prepared path at
every checkpoint, including restored continuation; exact CPU trace errors
zero and zero spike mismatch. Changes at 65,536: 816,030 excitatory
synapses and 131,072 spikes, matching #324. Tests also reject altered
circuit/neuron fingerprints, nonfinite pending events, invalid step,
out-of-bound weights, private graph writes and signed-zero changes.
The existing free hardware workflow runs the large competitive case
on Linux x64 CPU and actual MPS only when the scale benchmark changes
or on a manual run; ordinary core changes retain the smaller matrix.
Actual accelerator results require the corresponding successful runs.

#### Cross-platform verification of bound configuration performance

[Workflow 51286807771](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51286807771)
(PR #325) passed the four standard runner jobs and the actual large
65,536-cell / 1,048,576-edge competitive two-chunk workload.
One sample, same guarded kernel:

| Device | Reference (s) | Rehash (s) | Bound (s) | Rehash/Bound | One-time prep (s) |
|---|---:|---:|---:|---:|---:|
| Linux x64 CPU | 9.364 | 5.997 | 0.6345 | 9.45x | 2.915 |
| Mac ARM64 MPS | 9.523 | 6.690 | 0.3126 | 21.40x | 2.920 |

The Mac MPS path measured 3.354M neuron-steps/s, live MPS allocation
129,937,152 bytes (not peak), sampled process RSS 599,277,568 bytes.
Linux CPU measured 1.653M neuron-steps/s and sampled RSS 713,052,160 bytes.
Both had zero trace error, zero spike mismatch, complete checkpoint
and restore/full-rehash parity, 131,072 spikes and 816,030 changed
excitatory edges. Bound profile zero circuit/neuron fingerprint calls
after preparation vs 3/8 in diagnostic. 3.2 ms model time in 312.6 ms
wall time is not real-time. No CUDA scale result asserted here.

For the standard 4096-cell, 64-step learning benchmark, milliseconds
reference / cold / cached:

| Device | Pair | Reward | Competitive |
|---|---:|---:|---:|
| Linux x64 CPU | 456.56 / 341.30 / 135.17 | 569.70 / 315.33 / 135.77 | 608.79 / 324.54 / 138.34 |
| Linux ARM64 CPU | 576.37 / 392.59 / 188.06 | 709.49 / 397.26 / 189.65 | 802.24 / 402.30 / 194.43 |
| Windows CPU | 555.17 / 373.61 / 193.54 | 734.89 / 388.01 / 184.75 | 778.54 / 388.88 / 176.22 |
| Mac CPU | 472.34 / 286.84 / 137.04 | 584.59 / 281.47 / 139.62 | 675.34 / 304.49 / 164.22 |
| Mac MPS | 2096.30 / 277.50 / 109.89 | 2969.07 / 304.56 / 132.29 | 4448.75 / 391.38 / 210.27 |

All standard size/mode prepared comparisons, checkpoint continuation
and zero-reward ablations passed, zero spike mismatch; MPS competitive
4096 rounding max 7.63e-6 mV and 3.05e-4 pA excitatory current.
Fixed-mode comparison exact on every runner and actual MPS.


#### Free CircleCI Apple M4 Pro virtual-machine measurement

On 2026-12-24, the repository's public-only CircleCI connection used the
included free plan and an isolated branch. No payment or private-repo
access. The hardware diagnostic (pipeline 2) identified arm64,
VirtualMac2,1, macOS 15.3.2 build 24D81, Apple M4 Pro (Virtual), 6 vCPU,
30,064,771,072 bytes RAM (28 GiB), and Swift Metal device
`Apple Paravirtual device`. Successful job duration: 4 s.

[Pipeline 3, job 2](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/3/details?useNewPipelines=true&workflowId=ae8851ac-889c-4870-a01e-6914e69f2e77)
ran config commit `ca2f3ba8344b444a3d1c39ddb5d8b404e72cc72b` on
the diagnostic branch, explicitly checking out and asserting exact
validated source `01518bda8f8400acd6dd7ccbbb166e0c5bf92607`.
Python 3.13.3, PyTorch 2.16.0, CPU two threads; MPS actual tensor-device
execution passed with CPU fallback disabled. Same competitive learning
workload as the previous streaming scale benchmark, seed 20261223,
batch one float32, 16 edges per neuron, two 8-step chunks at 0.2 ms
with two substeps. Median of two warm runs, separate parity and memory.

| Neurons | Device | Reference s | Prepared s | Prepared outer steps/s | Neuron-steps/s |
|---:|---|---:|---:|---:|---:|
| 4,096 | CPU | 0.390955 | 0.0384713 | 415.894 | 1,703,502 |
| 4,096 | MPS | 0.762623 | 0.0475635 | 336.392 | 1,377,863 |
| 65,536 | CPU | 5.438658 | 0.354500 | 45.134 | 2,957,903 |
| 65,536 | MPS | 5.372772 | 0.146746 | 109.032 | 7,145,523 |

CPU is faster at the smaller size; the MPS large prepared path is
2.416x faster than same-VM CPU. At 65,536 cells (1,048,576 synapses),
3.2 ms of model time took 146.746 ms wall time, or 21.806 simulated
ms/wall s, about 2.18% real time. The 5,000 outer steps/s target
still requires about 45.86x at this exact workload. This is a virtualized
M4 Pro CPU and virtual Metal device, not a measurement of all cores
or the complete physical GPU in a retail Mac.

All four rows had zero trace errors, zero spike mismatches, complete
checkpoint and restored continuation parity, identical same-size
configuration fingerprints. Spikes 8,192 / 131,072, changed edges
50,910 / 816,030 respectively. Large prepared sampled process RSS
912,097,280 bytes CPU, 724,729,856 bytes MPS; live MPS allocation
129,937,152 bytes (not peak). GPU and CPU independently matched their
same-device reference, not an unqualified cross-device bitwise claim.
The artifact JSON files contain both timing samples and the memory
passes. Job 1m32s, workflow 1m45s; total account free credit usage
323/30,000 (16 initial diagnostic, 307 for the benchmark); 29,677
remaining when checked. No incremental paid cost. No repeat allocation
for marginal unrelated changes.


### CircleCI M4 Pro virtual: exact #376 comparison

[Pipeline 11](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/11/details?useNewPipelines=true&workflowId=6341284c-30c0-4977-83c0-3705898f9a91)
succeeded; job `158a7675-bbe6-4385-9ee3-15d0a1ed507f`, config commit
`a4208eff1f1ac315d4b48c5bd9b9af68f7c099fe` on the isolated hardware branch.
Actual exact source baseline `8192e73ffadb46ffbc065fba5bf98273eb028932`
and merged candidate `730beba95654de2ecda17df1e3abd48d02337b8c`,
both checked and asserted in the job. macOS 15.3.2, arm64 Apple M4 Pro
(Virtual), 6 vCPUs, 28 GiB, Python 3.13.3, PyTorch 2.16.0; actual Apple
Paravirtual Metal device, GPU tensor execution, fallback disabled.
65,536 neurons, 1,048,576 synapses, competitive learning, 16 outer
steps at 0.2 ms, chunk eight, three timing samples, two CPU threads.

| Device | Reference before/after (s) | Prepared before/after (s) | Steps/s before/after | Speed ratio |
|---|---:|---:|---:|---:|
| CPU | 5.53755 / 5.28418 | .376593 / .341266 | 42.486 / 46.884 | 1.1035x |
| MPS | 5.39461 / 5.30873 | .135238 / .127261 | 118.310 / 125.726 | 1.0627x |

MPS candidate 8,239,598 neuron-steps/s, 25.145 simulated ms/wall s,
about 39.77x short of 5,000 outer steps/s. All four actual artifacts:
identical configuration fingerprint, zero trace errors/spike mismatch,
complete checkpoint and restored continuation parity, 131,072 spikes,
816,030 changed edges. CPU sampled RSS 979,484,672→870,645,760 bytes,
MPS 712,556,544→733,200,384; live MPS allocation 129,937,152 bytes
unchanged (not peak). This is virtualized hardware, not a retail
physical M4 Pro result, and not language/cognitive competence.
Job 2m52s, workflow 3m, free account usage 897/30,000 credits total
(574 for this comparison), 29,103 remaining at inspection; no
additional paid cost. No repeated allocation for marginal changes.
