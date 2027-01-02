# Real-time execution: bottleneck baseline

The existing [free hardware benchmarks](FREE_HARDWARE_BENCHMARKS.md)
report the 65,536-neuron, 1,048,576-edge competitive prepared workload
at 312.6 ms on actual Apple M1 MPS for 16 outer steps, 3.2 ms simulated
time. That corresponds to about 51.18 steps/s, not real time. At fixed
0.2 ms outer step, the target is 5,000 steps/s (3.2 ms wall time for
the same 16 steps); interim targets 250 and 1,000 steps/s are engineering
milestones, not promised accelerations.

First profile, rather than assuming a particular bottleneck:
- Same synthetic pulsed workload and reference dynamics, 4,096 and
  65,536 neurons, 16 directed edges per neuron, batch one, float32,
  16 outer steps, two substeps. Fixed, pair STDP, reward, competitive.
- Chunk sizes 1, 4, 8 and 16, each with warm timings and preparation
  cost separate. In every case compare full traces with the uninterrupted
  reference, require zero spike mismatches and final checkpoint parity.
  Serialize/restore one internal chunk boundary whenever one exists.
  No production changes to checks, accuracy, precision or step size.
- Report wall time/step, steps/s, neuron-steps/s, realtime fraction,
  speedup required, separate host RSS and accelerator allocation,
  actual spike activity and potential outgoing edge-event fraction.
  Potential event fraction is not actual skipped computational work.
- Separate instrumented chunk-eight run with inclusive host method
  wall times for static graph guards, checkpoint checks, neuron
  checkpoint capture and plasticity validation. Separate CPU operator
  profiler for scalar reads, index operations, copies/stacks and
  reductions. Host times are not attributable GPU kernel times,
  overlapping categories are not additive, instrumentation is not
  used to report steady-state latency.
- Free standard Linux x64 CPU and Apple ARM64 actual MPS runners;
  no CPU fallback when MPS is requested. CUDA later on a genuinely
  available free device. The same model must retain output and state
  parity before an optimized backend can replace the reference.

Synthetic stress is not equivalent to cognitive throughput, biological
accuracy or energy use. Investigate the measured cost before choosing
kernel fusion/dispatch rework, checkpoint boundary cost, trace
materialization or activity-sparse synapse work. Do not simply drop
validity checks, reduce precision or count batched independent trials
as single-stream real-time latency.

```sh
python -m evaluation.heterogeneous_realtime_profile --device cpu --output artifacts/realtime.json
```

## Profile measured on PR #351 (baseline)

Exact PR head `e8dd26d7559217763f7ea58ddd43bbaa41eebba7`, main merge `9f27c9a952a410911efee1f46e42178999fd446b`, run [51406364603](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51406364603). Linux CPU and actual Apple MPS, PyTorch 2.16.0, 32 conditions each, no spike mismatches; all full trace and checkpoint comparisons passed, and 24/24 internal continuation tests per device passed (8 single-chunk cases not applicable).

65,536 neurons, 1,048,576 edges; batch 1; 16 outer steps at 0.2 ms with two substeps; steps/s by chunk:

| Device / mode | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| CPU fixed | 10.19 | 33.70 | 55.39 | 79.14 |
| CPU pair | 6.59 | 16.71 | 22.52 | 27.24 |
| CPU reward | 6.31 | 16.29 | 22.16 | 26.87 |
| CPU competitive | 6.04 | 15.70 | 21.49 | 26.01 |
| MPS fixed | 9.23 | 35.64 | 77.45 | 145.06 |
| MPS pair | 6.60 | 25.70 | 49.26 | 69.63 |
| MPS reward | 5.47 | 24.86 | 40.64 | 56.17 |
| MPS competitive | 7.22 | 26.09 | 42.42 | 65.83 |

Potential outgoing event fraction: 12.5%, not a claim of skipped work. CPU competitive chunk8: 290 index_select calls, 172.3 ms host self time; checkpoint 148.3 ms inclusive, plasticity validation 105.1 ms inclusive. MPS competitive chunk8: 111 scalar reads, 221.7 ms host self time; checkpoint 151.4 ms inclusive. Host timings may contain device waits; neither additive nor GPU kernel timings. Real-time target remains 5,000 outer steps/s.

## Checkpoint predicate aggregation experiment

Keep shape/device/dtype/identity/step/history/inhibition/bounds/budget and numeric checks. Combine the scalar finite and nonnegative predicates on the same device before reading a result on the host (no concatenation of large state tensors; no deferred invalid checkpoint acceptance). Multiple concurrent malformed fields may now report metadata mismatch before a numeric error; single-field rejects retain their reason. No plasticity update, projection order, trace, state format, fingerprint, or time step changes. Compare unchanged base SHA and candidate in the same runner using the full 32-condition profile, without asserting a wall-time win from noisy samples. Require fewer host scalar reads where the profiler is available, parity and identical activity; report actual wall-time speedups and regressions. Baseline first, candidate second; timing variability remains.

## #352 measured checkpoint validation changes

Same-runner baseline `9f27c9a952a410911efee1f46e42178999fd446b` vs PR #352 merge checkout `de9756656496818f0937d48a5376475b11eb7cd1`, [workflow 51410498193](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51410498193). All 64 conditions passed reference and restore parity. MPS improved 32/32 conditions, geometric-mean 1.3142x. CPU mixed (13/32 improved, geometric mean 0.9827x); largest observed CPU regression was large competitive chunk16 (25.64 to 23.06 steps/s). No claim of CPU speedup. For 65,536 cells chunk16 MPS fixed 184.96 -> 205.14, pair 74.99 -> 87.91, reward 81.92 -> 84.20, competitive 79.16 -> 80.35 outer steps/s. MPS chunk8 competitive scalar reads 111 -> 64 (CPU 76 -> 29); same integrity predicates and trajectory semantics.

## Independent Colab free CUDA baseline (#351)

Exact merged commit `9f27c9a952a410911efee1f46e42178999fd446b`. Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Python 3.13.18, Linux x86_64 2 logical CPU threads. CPU and accelerated device each measured all 32 cases; zero spike mismatches, full trace and checkpoint parity, all 24 internal continuation cases/device passed and 8 single chunk N/A. CUDA small CPU-reference parity verified in all four modes. Results retained in private benchmark notebook, ephemeral GPU runtime released. No cloud cost or paid credits used.

65,536 neurons, 1,048,576 synapses, 16 steps at dt=0.2 ms, batch1. Steps/s per chunk:

| Device/mode | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Colab CPU fixed |4.91|20.98|31.58|35.52|
| Colab CPU pair |2.93|5.23|9.66|6.43|
| Colab CPU reward |2.80|7.30|9.44|10.85|
| Colab CPU competitive |2.67|7.10|5.86|10.29|
| T4 CUDA fixed |10.82|43.74|91.26|180.71|
| T4 CUDA pair |7.13|40.24|77.57|143.25|
| T4 CUDA reward |8.47|39.18|74.99|145.04|
| T4 CUDA competitive |10.21|38.52|76.15|141.21|

Competitive chunk16: 13.7x same-session CPU, about 35.4x slower than target of 5,000 steps/s. CUDA peak allocated competitive chunk8 179.91 MiB and chunk16 172.91 MiB. MPS and T4 measurements used different hosts and PyTorch versions, so comparisons are descriptive, not a controlled hardware-only comparison. 4096-cell chunk16 CPU fixed/pair/reward/competitive: 431.17/133.50/142.92/133.04, T4 511.00/227.90/282.90/201.07 steps/s.

## Active-row CSR projection experiment

The existing prepared recurrent graph partitions stable edges by delay and polarity. Build one CSR outgoing index per group, derived from the same static graph owner. Opt-in `projection_mode="active_csr"` gets active presynaptic IDs once per batch row, expands only their outgoing rows, sorts selected group-local rows back to the original summation order, and reads weight at emission time before plasticity updates. Preserve dense delay ring and exact checkpoint schema, all existing numerical and integrity checks, local learning and update cadence. Default remains dense. This borrows the existing ActiveEventProjector CSR expansion idea without changing the standalone reference projector. Dynamic indices, sorting, and host synchronization are charged inside measured simulation. The candidate does not skip dense neuron or plasticity work. No promised speedup; benchmark 4096/65536, fixed/competitive, silent/sparse pulse/stress and chunks8/16 on free Linux CPU and actual Mac MPS, CUDA only when separately available. Each of 24 rows independently compares dense and candidate against the reference including exact spike counts and full state/restore. Save actual event fractions and preparation/memory/step rates. Keep mode experimental even if some device/input regimes regress.

## #353 CSR measurements (opt-in only)

[Workflow 51414915563](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51414915563), PR head `1b0adeacc5683c7a9952037f04dcb6b5c9eb759f`. CPU and actual MPS each 24 matched cases, both projection modes full trace/state and spike parity across all cases; all applicable internal restore checks passed. 65,536 neurons, 1,048,576 edges, 16 step chunks:

| Device/mode | Silent dense→CSR | Sparse pulse dense→CSR | Stress dense→CSR |
|---|---:|---:|---:|
| CPU fixed |107.22→227.00|105.15→201.05|105.62→104.63|
| CPU competitive |25.67→37.61|26.04→37.43|25.62→30.17|
| MPS fixed |127.14→123.79|122.86→89.69|163.33→100.79|
| MPS competitive |72.21→60.10|79.28→64.81|71.49→50.01|

Rates are outer steps/s, with actual outgoing event fractions 0, 0.00387, 0.125 respectively. CPU 19/24 improved, geomean 1.262x; MPS 1/24 improved, geomean 0.661x. Dynamic selection/sorting and sync are plausible MPS overhead; no exclusive device-time attribution. Keep CSR opt-in, dense remains default on every device.

## Fused dense group reduction experiment

Opt-in `projection_mode="fused_dense"`: precompute one compact group-local flat target for each original edge. Each outer step gathers emitted presynaptic activity once, reads emission-time weights in original edge order, and uses one `index_add_` into a fresh [batch, group_count * neuron_count] tensor. Each delay/polarity group still adds its result into the already existing ring exactly once, in the same group order and slot, never accumulating edges directly into occupied slots. Empty or missing groups do not write slots. No roll or per-step edge matrix copies. Group count ≤ 2*ring slots, hence the fresh tensor is bounded by the existing pending-buffer element limit. Checkpoint format and fingerprint are unchanged, dense learning and checks unchanged; only projection scheduling is changed. No automatic adoption until actual parity and performance prove a benefit. The existing CSR benchmark CLI accepts `--projection-mode fused_dense` and preserves CSR schema by default. Compare same 24 workloads per CPU/MPS, verify reference/dense and candidate full parity and exact spikes. Include two-batch, empty, duplicate edges, mixed delay/polarity, signed zero untouched slots, learned weights and checkpoint restore tests.

## #354 fused dense measurement

[Workflow 51421494264](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51421494264), exact corrected head `86d3c0c1896dfcb7d1dda8fdd39e3ba6ad08801d`. All 48 matched cases passed reference full trace/state and exact spike comparisons; all applicable restore tests passed. 65,536 neurons, 1,048,576 edges, chunk16, outer steps/s:

| Device/mode | Silent dense→fused | Sparse dense→fused | Stress dense→fused |
|---|---:|---:|---:|
| CPU fixed |81.87→175.85|80.23→160.16|82.27→97.74|
| CPU competitive |21.55→27.81|26.40→27.72|26.21→27.58|
| MPS fixed |171.16→139.44|148.96→39.97|147.65→81.58|
| MPS competitive |69.15→74.55|71.66→67.57|75.36→75.27|

CPU 22/24 improved (geomean 1.218x); MPS 8/24 improved (geomean 0.762x). Fused stays opt-in; no default switch and no claim of GPU-wide improvement.

## Intermediate learning range validation experiment

Opt-in `validation_mode="range"` for PreparedLearningCircuit minimizes repeated device predicates, without changing the default/reference or any state update. Finite signed values satisfy abs(x) ≤ largest finite value; finite nonnegative values also satisfy x ≥ 0, and NaN/±Inf are explicitly rejected by these comparisons. Representable finite weight bounds exclude nonfinite values; fixed inhibitory equality is against static finite graph strengths; retain original predicate for unrepresentable bounds rather than changing scalar conversion behavior. Eligibility inhibition, budget subtraction/tolerance, every intermediate delta/conductance validity, zero-reward inherited weight validation, final trace/checkpoint and static graph validation remain. Tests compare scalar extreme values and corruptions to reference, including NaN, infinities, negative zeros, tiny and maximum finite values, oversized bounds, empty states, and injected corruption repaired at a later step that must still cause atomic rejection. Measure actual reference vs candidate in same-runner pairs for 4096/65536 neurons, pair/reward/competitive, chunks8/16, synthetic stress, 12 rows/device, separate host-only profiling at chunk8. No claim of speed improvement until measured.

## #355 learning range validation measurement

[Workflow 51425848340](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51425848340), head `e8d4a60ca1fa3bc2994c3670dc95a9841750d109`. Both CPU/MPS 12 matched rows passed full reference/checkpoint and exact spike parity; all applicable restores passed. CPU geometric mean 1.0684x (11/12 gains), MPS 1.0422x (9/12 gains). Large 65k competitive chunk8 reference→range CPU 34.46→35.61 and MPS 44.23→50.83 outer steps/s; chunk16 CPU 41.28→44.57, MPS 69.97→71.46. MPS reward chunk16 regressed 69.81→60.97. Host profiler competitive 65k/chunk8 isfinite calls 155→55 both, all calls CPU247→181, MPS270→204. Inclusive validation phase CPU64.33→47.55ms, MPS4.34→2.57ms (host measurement, not GPU kernel time). Range path remains experimental/opt-in.

## Compiled pure tensor dynamics probe

This probe invokes exactly the existing shared AdEx and conductance integration kernels inside one tensor-in/tensor-out wrapper. It explicitly requests TorchInductor (fullgraph=True, dynamic=False, suppress_errors=False), counts actual backend invocation, and separates first call including compilation/cache loading from warm repeated execution. Compare eager against compiler trajectory and near-threshold current perturbations (exact spikes, finite/nonnegative conductance, existing numerical tolerances). Report a typed compiler error or rejected parity without substituting eager as a measured compiled result. If compiler recompiles during warm timing, no speed claim. Run 4096 and 65536 neurons for 16 steps dt 0.2 ms/substeps2, batch1, matched synthetic drive and conductance events. It does not measure recurrent projection, local plasticity, checkpoint overhead, or whole-brain cognition, and makes no production changes. Only a passed backend and numerical probe can become a candidate for subsequent full circuit verification. See [PyTorch fullgraph guidance](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.fullgraph_true.html).

## #356 actual compiled pure-kernel probe

[Workflow 51430030939](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51430030939), PR head `49631ea44544c7698285b8f404c1543d22d6504c`. Linux CPU and actual Apple MPS PyTorch 2.16.0, one backend compilation per case and no timed recompilation. All seven numeric trace fields exactly matched (zero max absolute error), zero spike mismatches both trajectory and deliberately near-threshold probe (4096: 8192/1820 spikes, 65536: 131072/29126 spikes).

| Device | Neurons | Eager 16-step ms | Warm compiled ms | Kernel-only ratio | Cold first call s |
|---|---:|---:|---:|---:|---:|
| Linux CPU |4096|3.326|1.133|2.935x|11.333|
| Linux CPU |65536|12.778|8.982|1.423x|1.410|
| MPS |4096|14.001|1.812|7.728x|3.509|
| MPS |65536|17.358|2.442|7.109x|0.397|

MPS 65536 pure neuron/conductance kernel reaches about 429.46 million neuron-steps/s (~6553 outer steps/s), over the numerical 5000-step target for this isolated operation only. **Does not include recurrent projection, learning, trace materialization or checkpoint validation.** No whole circuit real-time or cognitive claim.

## Integrating compiled dynamics into prepared recurrent circuit

Opt-in `dynamics_mode="compiled"` for prepared fixed/learning runtime. Reuse the same shared pure tensor wrapper in core and probe. Inductor fullgraph, explicit backend invocation count, suppress_errors=False, no CPU fallback in actual MPS workflow; errors propagate, never silently select eager. Normal eager default unchanged. Compiled operation consumes old pending event slot and returns fresh neural/conductance/current tensors before clearing due events. All surrounding recurrent projection, emission-time learning and local plasticity, accumulated finite/state checks, static graph and checkpoint validation stay intact. No schema/fingerprint or trace interface change. Test actual two-batch all four modes, checkpoint cross-mode and invalid checkpoint rejection; dedicated benchmark workflow sets explicit compile test flag, ordinary tests continue testing default/invalid mode. Independent reference, exact spikes, all trace/state and restored continuation parity before timing. Same-runner CPU/MPS 16 conditions/device, 4096/65536, fixed/pair/reward/competitive, chunk8/16. Cold one-step call includes compiler and normal runtime checks; warm full prepared timing includes all checks and no timed recompilation. Do not extrapolate these ratios to whole human connectome or cognition.


## #357 measured full circuit and CUDA precision boundary

Exact merged commit `44eeb6ccda3e72493e000bdfdafca04740ed525c`; [CPU/MPS PR workflow](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51433432343) on the identical PR merge tree and free Colab Tesla T4 on the detached merged commit. CPU/MPS PyTorch 2.16.0; T4 PyTorch 2.14.1+cu130, CUDA 13.0. All 16 cases per device met independent reference trace, exact outer spike mask, final checkpoint and applicable restored-continuation criteria, one backend invocation, no warm recompilation. Same-runner comparisons, synthetic 65,536 cells, 1,048,576 edges, 16-step chunk, dt=0.2 ms:

| Device | Fixed eager→compiled steps/s | Pair | Reward | Competitive |
|---|---:|---:|---:|---:|
| Linux CPU |104.98→110.56|25.73→25.98|26.62→27.02|26.34→26.07|
| MPS |136.46→177.74|62.86→63.94|65.37→67.32|55.14→61.79|
| T4 |180.03→201.10|144.17→149.53|142.47→155.88|83.19→87.66|

Geometric mean speed ratios over 16 conditions: CPU 1.0483 (15 improves), MPS 1.1065 (11), T4 1.1241 (13). T4 allocated peak 262.21 MiB, cold first call 0.219–4.338 s. CPU/MPS and CUDA use different PyTorch versions; cross-device timings are descriptive, not controlled equipment rankings.

**CUDA threshold rejection:** the separate pure-kernel probe rejected both 4096 and 65536 cases, despite ordinary trajectory parity (max voltage error 7.629e-6 mV), zero outer spike mismatches in the near-threshold probe (1820 and 29126 reference spikes). Max threshold voltage discrepancy 0.512000322 mV exceeded existing tolerance in both sizes. No validated CUDA pure-kernel warm speed available. Matching outer spike masks alone does not establish substep timing or voltage-state parity; the full-circuit benchmark passes only the tested ordinary input workloads. CUDA compiled mode remains experimental and is not recommended for production. No default changes.

New diagnostic: `python -m evaluation.compiled_dynamics_probe --device cuda --cuda-no-fp-fusion --output artifacts/compiled-dynamics-cuda-no-fp-fusion.json`. Run a matched default probe on the same device separately. The optional flag scopes Triton FP multiply-add contraction off inside the actual Inductor backend call ([upstream configuration](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)); missing support produces a compiler error, never a silent substitution. This is a hypothesis, not a demonstrated cause or fix. Preserve the existing trajectory/threshold pass conditions and withhold warm speed for a rejected case. Record voltage tolerance violation counts even when spike flags match, worst-case neuron/input/voltages and, on threshold failure, separately compile the first Euler substep (same original conductance decay). Diagnostic compile count/timing is separate from the full kernel. No production numerical path or tolerance changes. Actual CUDA rerun required before any claim of correction.


## #358 CUDA precision diagnosis and integration candidate

Free T4, exact main `d8d9e52c707b8a808469ab2356b0d368bfe3d32f` (PyTorch 2.14.1+cu130). Default re-reproduced 0.512000322 mV threshold error: 547/4096 and 8739/65536 outside tolerance even with identical outer spike masks. Worst neuron 20 with artificial cancellation input -4,851,652,608 pA, eager -2.14800024 mV vs compiled -1.63599992 mV, both nonspiking. A separately compiled first substep passes at 1.1921e-7 mV maximum voltage difference; deviation manifests in the full two-substep update. The artificial perturbation is an arithmetic stress probe, not physiologic stimulation. Requested `triton.enable_fp_fusion` was unavailable in the installed build; explicit compiler error, no result for that option. An independent scoped `emulate_precision_casts=True` experiment (original False, same detached commit, 1 host Torch thread rather than CLI 2) **passed** both sizes: maximum threshold voltage error 2.3841858e-7 mV, no out-of-tolerance voltages or spike mismatches. Trajectory max voltage 7.6294e-6 mV, max current 3.0518e-5 pA. One actual backend invocation per size, no warm recompilation; 4096 eager 15.985→5.262 ms (3.038x), 65536 eager 11.877→2.144 ms (5.540x, 489.12M neuron-steps/s or ~7463 outer steps/s). Cold 6.157/1.391s. This is **pure kernel only**; no validated end-to-end precision-mode speed yet. The measured option effect does not establish a specific internal rounding cause.

Experimental `dynamics_mode="compiled_precise"` shares the same numerical kernel and compiler precision-option guard with `--emulate-precision-casts` in the pure probe; explicit config patch restored even on error, no silent fallback if missing option. Compiler flag scopes both compile and chunk execution; eager and original compiled defaults/behavior unchanged. Existing integrity/learning/checkpoint rules unchanged. Compare with eager using `python -m evaluation.compiled_circuit_benchmark --device cuda --dynamics-mode compiled_precise --output artifacts/compiled-precise-cuda.json` and separately run the pure probe with `--emulate-precision-casts`. CPU/MPS CI exercises both modes and all 16 precise workloads; an actual CUDA full-circuit validation remains necessary before claiming a complete correction.


## #359 integrated precision mode: actual devices

Exact merged commit `4f066872b52af0083fe7a21c023c585008c9ce91`, [CPU/MPS workflow](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51502424020) and free Tesla T4 actual detached commit PyTorch 2.14.1+cu130 CUDA 13.0; CPU/MPS PyTorch 2.16.0. All 48 full circuit conditions passed trace/final-state and applicable restore checks, exact outer spikes, actual backend count 1 and no warm recompilation. Matched 65,536 neurons, 1,048,576 edges, 16-step chunk, dt 0.2 ms:

| Device | Fixed eager→precise steps/s | Pair | Reward | Competitive |
|---|---:|---:|---:|---:|
| Linux CPU |122.28→149.21|43.09→45.29|41.41→42.05|38.96→40.64|
| MPS |136.16→158.33|56.35→65.01|71.10→65.75|64.05→64.76|
| T4 |194.78→218.47|147.75→159.78|141.36→155.78|144.92→159.83|

T4 14/16 gains, geomean 1.1615, peak 262.21 MiB, cold 0.213–4.720s; CPU geo1.0311, MPS geo1.1373. T4 pure precise both sizes accepted (threshold max 2.3842e-7 mV, zero outside tolerance, exact spike mask). 65K eager 12.346→2.027 ms (6.091x, 517.36M neuron-steps/s, ~7894 outer steps/s pure only). Full 65K T4 learning remains ~31x below 5000 steps/s target. No real-time whole-circuit claim. CPU/MPS CUDA versions differ and runtime allocations vary; compare within the same runner. Eager remains default.

## Compiled recurrent projection candidate (isolated probe)

Use the actual stable dense prepared grouping, per-step fixed or changing emission-time weights and boolean spike tensors with periods 256 and 8. Each compiled tensor-only function returns fresh separate delay/polarity group sums. No ring mutation, no production path change. Exact group layout and shape/dtype/device guard, finite/nonnegative and existing numerical tolerance against independent same-device reference, inputs stress sparse/dense active ratios, two sizes 4096 and 65536 (16 edges per cell), 16 steps. Warm comparison requires actual Inductor backend invocation and no recompilation; preserve rejected results without speed claims. CPU/MPS runner scope only; no claims of downstream recurrent state or learned weight equivalence until a future integration test. Group reductions alone are not end-to-end rate.

### Compiled group projection: isolated result and full-circuit gate

On PR #360's actual free runners (PyTorch 2.16.0, 16 steps, eight stable
delay/polarity groups), every CPU and MPS projection-only case had zero
maximum group-sum error and one compiler invocation, with no warm recompile.
The periods 256/8 correspond to 0.39%/12.5% synthetic spike masks.

| Neurons | Weight input | CPU speedup (256/8) | MPS speedup (256/8) |
| --- | --- | --- | --- |
| 4,096 | fixed | 0.868 / 0.845 | 2.412 / 1.851 |
| 4,096 | changing | 1.095 / 1.012 | 2.924 / 2.314 |
| 65,536 | fixed | 1.223 / 1.049 | 1.805 / 2.011 |
| 65,536 | changing | 1.387 / 1.369 | 2.104 / 2.077 |

These are isolated fresh reductions, not full simulation throughput.
The prepared circuit now offers opt-in `projection_mode="compiled_group"`
with either eager or `compiled_precise` dynamics. Both compiled kernels use
explicit precision casts; non-precise compiled dynamics cannot be silently
changed by combining modes. Fresh per-group sums are added separately to the
original pending slots before any learning update. Emission weights are
passed anew on every step, and empty graphs skip projection. Default dense
projection, checkpoint fingerprints, due-event clearing and intermediate
state validation remain unchanged. The dedicated full-circuit benchmark
compares precise compiled dynamics with dense versus compiled group
projection, requiring identical spikes, full trace and checkpoint parity
against an independent reference, restored continuation, actual compilation
and no warm recompilation on each device. Results must be measured before
claiming a full-circuit gain or changing any default.

### Full compiled group projection result (PR #361)

Exact matched runs, both using precise compiled neuron dynamics, 65,536
neurons, 1,048,576 edges, 16-step chunks, measured whole-circuit steps/s:

| Device | Fixed dense→compiled | Pair | Reward | Competitive |
| --- | ---: | ---: | ---: | ---: |
| Linux CPU | 82.41→91.55 | 27.94→30.49 | 27.18→29.99 | 25.97→28.71 |
| Mac MPS | 209.94→214.27 | 83.77→93.93 | 83.36→87.99 | 87.02→86.34 |
| NVIDIA Tesla T4 | 200.13→228.48 | 147.36→143.27 | 143.61→147.52 | 146.95→151.35 |

All 48 cases (16 per device) passed independent trace, exact spikes,
full final checkpoint and applicable restored continuation; baseline
compiler counts [1,0], candidate [1,1], no warm recompilation. Geometric
mean speedup CPU 1.080 (16/16 faster), MPS 1.135 (15/16), T4 1.101 (14/16).
The T4 4,096 fixed/chunk8 case slowed to 0.508×; 65K pair/chunk16
also slowed to 0.972×. T4 tested exact merged commit
`85a3a3f849a05bfa999d5c4f232d83d95f6539a7`, PyTorch 2.14.1+cu130,
CUDA 13.0, peak allocated 263.94 MiB, max voltage error 1.1444e-5 mV,
max excitatory-current error 6.1035e-5 pA; runtime returned after test.
CPU/MPS PyTorch 2.16.0. These are paired within-device comparisons, not
controlled hardware rankings. 151.35 full learning steps/s is still about
33× below the 5,000 steps/s real-time target at 0.2 ms. Defaults unchanged.

### Isolated plasticity compiler probe

The next probe tests fresh arrival/post traces, edge-specific delayed
arrivals, signed eligibility, weight updates, fixed inhibitory weights,
budget overflow flags and boolean history. Slot tensors are explicit
fixed-shape inputs; no mutation of incoming state. The zero-reward branch
is separated from active signed rewards, matching the existing skip
semantics. Every step of the trajectory is compared to the original
learner and validated before timing; no speed is reported for rejected
parity, compiler error or timed recompilation. No production runtime,
checkpoint format, precision tolerance or validity policy changes.

### Isolated learning result (PR #362) and split ablation

All 40 CPU/MPS pure learning-state trajectories passed independent
per-step state validation and output comparison. CPU all outputs had
zero max absolute difference; MPS max 7.45e-8 in competitive learning;
history exact, one compiler invocation, no warm recompile. CPU geometric
mean speedup 2.466 (20/20 faster), MPS 0.423 (0/20 faster). At 65,536
neurons / 1,048,576 edges / 12.5% synthetic spike masks:

| Learning step | CPU eager→compiled steps/s | MPS eager→compiled steps/s |
| --- | ---: | ---: |
| Pair | 95.40→238.60 | 238.65→85.45 |
| Reward zero | 96.35→239.69 | 238.40→85.20 |
| Reward active | 74.46→222.99 | 203.66→72.28 |
| Competition zero | 95.63→232.54 | 250.48→85.41 |
| Competition active | 52.61→140.83 | 148.63→47.44 |

Actual active 65K stress cases changed 839,325 batch edges; zero reward
did not change weights. CPU cold 0.072–17.427 seconds, MPS 0.147–2.342.
This is not whole-circuit performance. No default changes; do not enable
the slower MPS whole learning compiler.

The split ablation measures the full isolated update including history
gather and write: existing eager, actual compiled whole,
eager flattened-index, and compiled math following eager advanced or
flattened gather. A static flattened index per ring slot uses additional
storage (reported) but reads the current history every step; never
precompute arrivals. The separate math compiler takes real emission,
arrival, weight, trace, eligibility, history and reward tensors. Keep
pre-clipping finite flags and independent original learner trajectory
checks unchanged. Distinguish actual matched performance from possible
kernel-only speedup before considering runtime integration.

### Learning split ablation result (PR #363)

All 160 isolated complete learning-step cases passed numerical checks
and original learner trajectory validation. CPU max error zero, MPS
max 8.94e-8, exact boolean state. Matched geometric mean speedups:

| Variant | CPU | MPS |
| --- | ---: | ---: |
| Whole compiled | 2.310 | 0.493 |
| Eager flat gather | 0.955 | 1.051 |
| Compiled math + advanced gather | 1.869 | 0.537 |
| Compiled math + flat gather | 1.770 | 0.593 |

Flattened slot indexes use 32 MiB additional storage at the 65K workload.
MPS 65K stress active competition eager/whole 134.89/47.23 steps/s,
math advanced 143.56/52.10, math flat 154.31/52.43, eager flat
144.13/143.76. The slowdown persists even when history gather/write
are outside the compiler, so the whole-learning MPS path should not be
recommended. CPU 65K active competition whole 47.03→109.09 steps/s.
These are isolated learning steps, not full circuit rates.

Opt-in `PreparedLearningCircuit(..., learning_mode="compiled_whole")`
reuses the precise verified kernel with distinct pair and zero/active
reward branches, O(edges + ring slots) static indexes and live slot
calculation. It preserves old history, emission-time weights, zero-reward
skip proof, pre-clipping finite flags, all existing intermediate/boundary
validation, and checkpoint format. Non-precise compiled dynamics cannot
be combined with this precise mode. Defaults remain eager; integrated
CPU/MPS comparison uses identical compiled_precise dynamics and
compiled_group projection in both paths, verifies complete traces,
spikes, checkpoints, restore and actual compilation for all used
learning branches. MPS remains diagnostic, not a recommended default.

### Integrated compiled learning result (PR #364)

Actual matched full recurrent learning with identical precise compiled
dynamics and compiled group projection. At 65,536 neurons, 1,048,576
synapses, 16-step chunks:

| Device | Pair eager→compiled | Reward | Competition |
| --- | ---: | ---: | ---: |
| Linux CPU | 22.66→26.40 | 22.32→27.22 | 22.01→26.33 |
| Mac MPS | 67.49→46.84 | 84.71→47.29 | 86.40→46.56 |
| NVIDIA T4 | 96.57→168.86 | 164.19→171.63 | 151.02→177.38 |

All 36 full workload cases passed exact spikes, trace and final
checkpoint parity, applicable restored continuation, actual branch
compilation, no warm recompile. CPU geo 1.1384 (12/12 faster), MPS
0.8576 (3/12), T4 1.0831 (10/12). T4 actual merged
`0873c9c0ff91ddce0964ef619377002778729c78`, PyTorch 2.14.1+cu130,
CUDA13.0, peak 256.85 MiB, max voltage 1.1444e-5 mV, excitatory
current 6.1035e-5 pA; released runtime. T4 65K competition +17.45%
but still ~28.2× short of 5,000 full steps/s. MPS stays eager for
learning, CPU/T4 compiled learning is optional, not a universal gain.

### CUDA graph replay learning probe

A bounded experimental capture of 16 pure learning steps with fixed
shape, ring offset and zero/nonzero reward schedule. Change actual live
spikes, signed rewards and initial state on each replay; explicitly
verify reward schedule before execution, copy input buffers, read live
history, retain all intermediate outputs and clone snapshots after
replay. Validate the first and second (continuation) outputs against the
original learner including all validity flags and checkpoint-state
fields, rechecking the first result after the second replay to detect
aliasing. Warm timing includes input checks, copies, replay and output
clones. Record cold graph capture and peak allocation separately. No
runtime/checkpoint changes and no claim of CUDA performance from CPU CI;
actual CUDA hardware is required. This probe deliberately does not
capture full recurrent dynamics, projection or boundary validation.

### Actual CUDA graph result (PR #365)

Free NVIDIA Tesla T4, exact merged
`53d8abcbefcc3a1f194c9b9d5510822d8671bb8d`, PyTorch 2.14.1+cu130,
CUDA 13.0. All 12 graph captures passed first and changed-input
continuation parity, eight actual replays per case, max error 5.96e-8.
Geometric mean speedups (eager full snapshot versus graph full clone):

| Neurons | Pair sparse/active | Reward sparse/active | Competitive sparse/active |
| --- | ---: | ---: | ---: |
| 4,096 | 1.958 / 2.232 | 2.291 / 2.464 | 2.460 / 2.476 |
| 65,536 | 0.917 / 0.867 | 0.853 / 0.828 | 0.842 / 0.843 |

All six small cases faster (geo 2.306); all six large cases slower
(geo 0.858). Largest competitive pure-learning case 1,103.57→930.60
steps/s, peak allocation 883.57 MiB including retained intermediate
snapshots; cold capture 0.030–0.081 s. Actual free runtime released.
No production change and no improvement in the verified full circuit
rate of 177.38 steps/s. Large output materialization is a plausible
bottleneck, not proven by the original experiment.

### Validated compact graph output ablation

Compare full and compact capture with identical seven per-step
device-side flags (pre-clipping delta, weight change and budget, plus
trace, weight, eligibility and incoming-budget state checks).
Compact capture retains only final native state and all ordered flags,
not all previous state/edge deltas. Full trace independently compared
against original learner; compact first and changed continuation
compared to the full trace final state and flags, with snapshot alias
checks and explicit boundary validation. Full and compact timings both
include schedule validation, input copies, replay, independent output
clones and host flag check. Report per-variant peak allocation increment,
snapshot bytes and same-run compact eager comparison. History metadata
and future-spike constraints checked in the independent full trajectory
and boundary validations; not a substitute for production validation.
CPU prereq only until actual CUDA run. No production modifications.

### Actual validated compact CUDA graph result (PR #366)

Free Tesla T4, exact merged `d1f2c1800f9dec8b09cec7f394cac5b4746ab2a1`,
PyTorch 2.14.1+cu130, CUDA 13.0. All twelve full and compact graph
cases passed first and changed-input continuation final state, exact
ordered validation flags, independent full trace, eight replays per
variant, max numerical error 5.96e-8.

| Neurons | Compact/full graph geometric mean | Compact/eager geometric mean |
| --- | ---: | ---: |
| 4,096 | 1.0965 | 3.2689 |
| 65,536 | 1.1052 | 1.0242 |

65K pair snapshot bytes 200.0002→8.5001 MiB; reward and competition
264.0002→12.5001 MiB. Stress competition peak allocation increment
783.066→67.759 MiB (−91.35%); throughput 559.86→615.76 steps/s
(compact eager 622.53). Compact faster than full graph all twelve,
but large reward/competition slightly slower than validated eager.
This is isolated learning and includes more per-step checks than #365;
do not compare the raw rates across experiments. Runtime released.
No new full circuit throughput claim.

### Full recurrent graph experiment

Extract the existing prepared numerical body as a private method.
Public preparation and transaction validation are unchanged, including
finite current, signal schedule, bound graph and checkpoint guards,
every step's validity accumulation, final trace checks, exact logical
step and output validation. No second implementation of learning,
projection or integration. The experimental evaluation-only subclass
captures eager dense tensor computation with fixed current and native
state shapes, fixed reward zero/nonzero schedule and both ring offsets.
Input state and live drive/signed reward copied; pending rings freshly
cloned inside capture, full neural trace, native final state and scalar
validity flag independently copied on replay. Public transaction wrapper
still rejects invalid flag and validates checkpoint before return. Only
CUDA; bounded graph cache, no fallback. Compare independent reference,
eager same body and existing best compiled path. Changed input and
reward signs, restored continuation, and retained first snapshot after
next replay required before timing; report cold capture/replay counts and
no graph timing on error. CPU prerequisite tests do not imply CUDA success.

### Actual full recurrent graph result (PR #367)

Tesla T4 free allocation, exact merged
`38de6b49a29e53d2f425929d017a07b810e2e8e5`, PyTorch 2.14.1+cu130,
CUDA 13.0. All twelve full recurrent cases passed original and changed
inputs with exact spikes, traces, validated checkpoint and applicable
serialized continuation, retained snapshot and changed continuation.
One actual graph capture per row, 3 or 6 warm replays, no warm recapture.
Maximum graph current error 1.8311e-4 pA within established tolerance.
Original graph traces were exact. No production graph mode.

| Neurons | Chunk | Mode | Eager | Precise compiled | Eager graph |
| --- | ---: | --- | ---: | ---: | ---: |
| 4,096 | 8 | Pair | 247.22 | 347.64 | 422.63 |
| 4,096 | 8 | Reward | 244.73 | 325.51 | 314.93 |
| 4,096 | 8 | Competitive | 222.62 | 309.82 | 398.05 |
| 4,096 | 16 | Pair | 195.19 | 334.75 | 576.03 |
| 4,096 | 16 | Reward | 221.73 | 292.49 | 574.72 |
| 4,096 | 16 | Competitive | 286.46 | 426.02 | 561.07 |
| 65,536 | 8 | Pair | 75.90 | 82.21 | 77.41 |
| 65,536 | 8 | Reward | 73.17 | 84.45 | 44.82 |
| 65,536 | 8 | Competitive | 73.58 | 83.04 | 77.24 |
| 65,536 | 16 | Pair | 139.56 | 161.82 | 142.64 |
| 65,536 | 16 | Reward | 135.83 | 156.18 | 143.77 |
| 65,536 | 16 | Competitive | 139.92 | 168.43 | 139.87 |

All rates full outer steps/s, same-run comparison. Small graph geo
1.973 vs eager and 1.374 vs compiled, large 0.944 and 0.824.
Large compiled remains faster all six cases. Prior #364 competitive
177.38 steps/s still best measured at that size, far below 5,000.
Peak graph 444.10 MiB, capture 0.0785–0.2705 s; free runtime released.

### Precise compiled recurrent CUDA graph capture

Evaluation-only switch `--capture-compiled` combines the existing
precise dynamics, group projection and whole learning compiler with
CUDA replay of the same validated recurrent body. Explicitly disable
nested Inductor CUDA graphs for both compiled baseline and candidate.
Side-stream warmup must exercise every scheduled compiled branch;
snapshot compiler calls before capture and reject any compilation
during capture or warm timing. Public transaction checks unchanged.
Both reward signs and changed drive, full trace/checkpoint, retained
snapshot and a serialized restored changed continuation (including
single-chunk benchmark) are verified. Persist each completed row
atomically so a time-limited free session can retain already verified
evidence; an incomplete result is never a full matrix success.
First actual run target 65,536 neurons, three learning modes,
16-step chunks, no provider fallback. No production mode or hardware
claim until measured.

### Actual precise compiled recurrent graph result (PR #368)

Free Tesla T4, exact merged `e6abfdd98db75a909603e57ff2d020ce3c8ddeb2`,
PyTorch 2.14.1+cu130/CUDA 13.0. 65,536 neurons/1,048,576 edges,
16-step chunks, full matched learning rates (outer steps/s):

| Mode | Eager | Precise compiled | Compiled graph |
| --- | ---: | ---: | ---: |
| Pair | 93.95 | 102.07 | 162.13 |
| Reward | 139.93 | 163.58 | 169.12 |
| Competitive | 137.36 | 166.67 | 168.40 |

All three passed exact spikes, original and changed traces, validated
checkpoint, retained snapshot and serialized changed continuation.
One capture and three warm replays in every row, every required compiler
branch actually compiled once before capture, no warm recompilation.
Max original and changed excitatory current error 6.10352e-5 pA; changed
continuation pair error 0.00192261 pA / 0.000175476 mV, within tolerance.
Geo graph/compiled 1.18384; competitive only 1.01039, prior 177.38 still
highest verified. Peak graph 442.11 MiB, cold 0.538–0.967 s, runtime
returned. No promotion; large circuit is not launch-bound enough for
graph reuse alone to close the real-time gap.

### Factor shared delayed arrival traces (experimental)

All outgoing edges with identical presynaptic neuron and delay have
identical arrival trace evolution from identical initial values, regardless
of target or polarity. Store this trace once per source/delay group inside
the numerical chunk, gather the decayed trace and current arriving event to
each edge for its original local update. Edge-specific eligibility, weight,
post-trace lookup, inhibitory constraints, budget, history ordering and
validation are unchanged. At the native checkpoint boundary expand to the
original edge order/shape. Native input state is fully validated first and
compression rejects unequal group values (including signed zero), rather
than approximating arbitrary valid native checkpoints. No new checkpoint
schema; eager and existing compiled modes retain their original behavior.

Opt-in `compiled_factored` and `--factor-arrival` benchmark compare
the same precise compiled whole-circuit paths (only the arrival trace
representation differs). Report actual group count, dynamic trace bytes
and additional layout index bytes, full trace/restore parity, actual
compiler counts, timing including conversion and checks. A reduction
in dynamic trace storage is not a claim of reduced total memory or a
speedup; indexes and compression/gather overhead may offset gains.


### Actual factor-arrival experiment (PR #369)

Exact merged `ad774af6c471b4f0bb433f0562d5ba771581feb8`.
CPU and Apple M1 MPS passed all 12 full circuit cases each; geomean
candidate/baseline speed 0.9092 and 0.9248 respectively. On free T4
(PyTorch 2.14.1+cu130/CUDA 13.0), all six 65,536-neuron/1,048,576-edge cases
passed trace, exact spikes, checkpoint and applicable serialized restore
checks with actual compiler calls and no warm recompilation.

| Chunk | Mode | Baseline steps/s | Factored steps/s | Peak allocated MiB baseline → candidate |
|---:|---|---:|---:|---:|
| 8 | Pair | 86.32 | 81.47 | 251.31 → 242.81 |
| 16 | Pair | 175.09 | 171.71 | 265.31 → 259.27 |
| 8 | Reward | 80.59 | 86.85 | 258.09 → 249.59 |
| 16 | Reward | 163.35 | 164.53 | 272.09 → 266.06 |
| 8 | Competitive | 84.88 | 79.64 | 258.63 → 250.13 |
| 16 | Competitive | 166.91 | 168.98 | 272.63 → 266.59 |

Geo speed 0.99224. 257,316 groups reduced the arrival trace from
4,194,304 to 1,029,264 bytes, but supporting layout indexes use
14,564,192 bytes. The measured peak allocation decrease was only
6–8.5 MiB, not a total memory reduction equal to the trace ratio.
Free runtime released. No default promotion.

### Fuse per-step learning validation (experimental)

Opt-in `compiled_validated` specializes the same shared reference/range
state predicates into the precise learning kernel. The full edge delta
is only a kernel intermediate; return one scalar delta/state validity flag
instead, retaining separate finite change/pre-clipping and budget flags.
The outer transaction still checks synaptic conductances, aggregate
trace and full native checkpoint. No changed weight update, numerical
mode, reward zero proof, or checkpoint schema. Both validation modes
are tested with actual compilation and native continuation; compare
with `compiled_whole` via `--fuse-validation`. No performance claim
until measured.


### Actual fused-validation experiment (PR #370)

Exact merged `f10709b47529f0093219447659628c726645c1d6`.
CPU and Apple M1 MPS each passed 44 tests and 12 full circuit comparisons
(geomean 1.28273 and 1.06241, 12/12 and 11/12 faster).
Free Tesla T4 (PyTorch 2.14.1+cu130/CUDA 13.0) at 65,536 neurons,
1,048,576 synapses, all six workloads passed exact spike, full trace,
checkpoint and applicable restore parity and actual compiler counts without
warm recompilation.

| Chunk | Mode | Baseline steps/s | Fused steps/s | Peak allocated MiB baseline → fused |
|---:|---|---:|---:|---:|
| 8 | Pair | 88.02 | 92.11 | 245.35 → 237.35 |
| 16 | Pair | 178.47 | 179.20 | 259.35 → 255.35 |
| 8 | Reward | 82.68 | 93.87 | 254.95 → 246.95 |
| 16 | Reward | 178.23 | 190.96 | 268.95 → 264.95 |
| 8 | Competitive | 86.91 | 61.65 | 255.76 → 247.26 |
| 16 | Competitive | 97.64 | 109.26 | 269.76 → 265.76 |

T4 geomean 1.00243, 5/6 faster; competitive eight-step samples varied
substantially. No meaningful general CUDA speedup and no default change.
4–8.5 MiB allocation reduction. Reward 190.96 steps/s is not competitive
performance; prior best competitive 177.38 remains the relevant reference.
Free GPU released.

### Exact event-selected learning delta diagnostic

Test whether arithmetic can scale with the union of arrival events and
postsynaptic spikes instead of all edge pairs. The reference multiplies
the coefficient and decayed trace before the event mask, so skipping a
zero event unconditionally would hide overflow and signed zero. Only
select the sparse path when coefficients are nonnegative and <=1 and
all decayed trace values are finite with no negative sign bit; otherwise
compute the original dense expression exactly. Each inactive edge then
has +0 - +0 = +0. Select batch/edge pairs, gather their exact old history
and post events, use the original operand order, and scatter to a full
zero delta. All downstream learning arithmetic, eligibility decay and
budget constraints remain unchanged. Compare every state/delta/flag and
floating sign bit to the independent eager learner over each trajectory,
then time selection/guard/updates against dense eager and actual precise
compiled learning using both sparse and active masks. Count selected and
nonzero delta edges; no extrapolation to end-to-end cognition or speed.
Evaluation only: dynamic support indexing and host proof may outweigh
the smaller arithmetic cost. No default or checkpoint changes.


### Actual event-selected delta result (PR #371)

Exact merged `b266be97f0de9e403ccac2ae4f01b48ecdc7850c`.
CPU 20/20 and M1 MPS 19/20 exact signed-bit full learning trajectories;
both 12 unit tests passed. One MPS 4,096-neuron competitive active
period-8 case differed at step 11 and was rejected, with no sparse speed
reported; cause not established. Actual dense compiled baselines passed
all 20 rows on each platform within the existing numerical tolerance.

At 65,536 neurons, the period-256 mask selected 0.718% of edge visits,
with 3,299 nonzero deltas over 16,777,216 visits; period-8 selected
21.733% with 2,556,789 nonzero deltas. CPU sparse/eager geomean 0.67958,
sparse/compiled 0.27423 (zero faster of 20). MPS sparse/eager 0.32826,
sparse/compiled 0.89669 (10/19 faster than compiled, zero faster than
eager). Even highly sparse support was not enough to compensate for
selection/proof/scatter and dense remainder. No production promotion,
no additional GPU run for this failed isolated experiment.

### Compact excitatory eligibility diagnostic

Three-factor learning holds inhibitory eligibility fixed at zero.
Store only excitatory entries internally, while retaining exact edge
order, full weights, arrival traces, delta and history. Validate native
checkpoint shape and exact positive-zero inhibited eligibility prior to
compression; expand at native output. A native checkpoint with negative
inhibited zero is legal yet nonrepresentable and is explicitly rejected,
not silently normalized. Preserve full delta finite check, including
inhibited edges. During reward work compute change on excitatory
eligibility and also explicitly check the dense inhibited zero change
`factor * 0` when inhibitory edges exist; inf*0 remains a failure.
Use original full-weight target budget reduction/order. Test empty,
all excitatory, all inhibitory, mixed polarity, signed zero, overflow
and multi-batch trajectories. Time native-to-native learning chunks
including conversion, same dense eager and actual precise compiler
baselines; report compact eligibility and index bytes separately.
No default change; no claim of total memory decrease or throughput until
measured.


### Actual compact eligibility diagnostic (PR #372)

Exact merged `01518bda8f8400acd6dd7ccbbb166e0c5bf92607`.
Each CPU/MPS job passed 12 tests and all 16 eager/compiled isolated
trajectory cases within the existing tolerance with actual compiler and
no warm recompilation. CPU all bit-sign exact; MPS 14/16 eager and
15/16 compiled exact (all eight large cases exact). The 65,536-neuron
graph had 839,325 excitatory of 1,048,576 edges; eligibility bytes
4,194,304 → 3,357,300 (−19.96%), with 8,388,608 layout index bytes.
CPU eager geo 0.90373, compiled 1.04389; MPS eager 0.87029, compiled
1.13845. Large competitive active compiled speedup CPU
0.89676/0.98613 versus MPS 1.48300/1.46224 (period 256/8).
These are isolated learning rates, not full circuit performance.

### Opt-in complete recurrent compact eligibility

Reuse the validated compact numerical kernel and static layout in core.
`compiled_compact_eligibility` requires three-factor reward or competitive
learning and the same precise compiled reference/range validation;
fixed and pair are not candidates. Full delta finite, exact inhibited
factor-times-zero overflow, state and unchanged target budget checks are
inside the same compiled kernel, with exact native boundary conversion
after input validation and before output validation. Full graph weights,
trace/history and emission order unchanged; native checkpoints with
nonrepresentable inhibited negative zero reject. Compare against
`compiled_validated` in 8 full matched workloads per CPU/MPS, 2 sizes,
2 modes, 2 chunks; retain original regression and existing compact
kernel unit tests. Default unchanged.


### Actual full compact eligibility result (PR #373)

Validated main `49ad66292526e4d2663439a986ec61370b94840d`,
[compiled circuit CI](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51548787518).
Linux x64 CPU and actual Apple M1 MPS passed 65 tests each, all eight
full compact workloads per device, and the existing 12-row regression.
Every compact workload had zero spike mismatches, full trace/checkpoint
parity, applicable resumed continuation and actual compiler calls with
no warm recompile. CPU geometric mean speedup 1.01723 (6/8 faster),
MPS 0.94984 (1/8 faster).

65,536 neurons, 1,048,576 synapses; 16 steps at 0.2 ms:

| Device | Mode | Chunk | Validated steps/s | Compact steps/s |
|---|---|---:|---:|---:|
| CPU | Reward | 8 | 38.48 | 40.39 |
| CPU | Reward | 16 | 55.99 | 57.68 |
| CPU | Competitive | 8 | 38.80 | 38.70 |
| CPU | Competitive | 16 | 53.53 | 54.87 |
| MPS | Reward | 8 | 36.25 | 36.01 |
| MPS | Reward | 16 | 49.99 | 47.55 |
| MPS | Competitive | 8 | 33.32 | 32.39 |
| MPS | Competitive | 16 | 44.60 | 39.49 |

MPS live allocation was exactly unchanged within each matched row:
231,300,352 bytes reward and 228,024,064 bytes competitive at the
large scale. Compact eligibility does not establish a total memory
decrease. Maximum candidate voltage error on CPU was 3.815e-6 mV;
MPS voltage was exact, maximum excitatory current error 6.104e-5 pA
in competitive chunk eight. The compact path stays opt-in; no T4
allocation or production promotion for marginal/negative results.

### Structural attribution before further optimization

The current eager prepared circuit already outperforms several compiled
candidates on MPS, including the full compact-eligibility experiment.
Use a bounded separate diagnostic to identify where time remains:
transaction and numerical-chunk scopes; exact static graph and checkpoint
checks; conductance and AdEx integration; local delta, zero/active reward
updates, target budget and intermediate plasticity checks. Nested exclusive
durations sum to measured synchronized transaction wall time. Remaining
tensor-chunk exclusive time covers inline projection, ring handling,
intermediate predicates, trace assembly and synchronization/dispatch; it
must not be labeled projection alone. Synchronizing around scopes changes
execution behavior, so report ordinary warmed throughput separately and
do not compare attribution timings to normal throughput. Require the
ordinary and instrumented full trace/checkpoint plus restored continuation
to independently match the reference. No production runtime change.

```sh
python -m evaluation.prepared_structural_profile --device cpu --output artifacts/structural-cpu.json
```

Report real hardware measurements before selecting another optimization.
The 5,000 outer steps/s target remains unmet. Continue Phase 2 held-out
biophysical validation rather than declaring neural or cognitive fidelity
from synthetic throughput.


### Actual structural attribution (PR #374)

Exact merged `adb6d2a29219e339ca8d3a2d0fca84b68042bc66`,
[structural profile CI](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51552692569).
CPU and actual M1 MPS each passed five tests, four measured workloads,
and independent full ordinary/instrumented trace and restored checkpoint
comparisons. All trace errors and spike mismatches were zero. Exclusive
scope sums matched the synchronized transaction wall times.

| Device | Neurons | Fixed steps/s | Competitive steps/s |
|---|---:|---:|---:|
| CPU | 4,096 | 657.53 | 265.49 |
| CPU | 65,536 | 52.29 | 18.52 |
| MPS | 4,096 | 262.00 | 125.32 |
| MPS | 65,536 | 64.90 | 34.57 |

Large competitive synchronized/ordinary wall seconds CPU 0.87865/0.86416,
MPS 0.55048/0.46283. Selected exclusive shares of the synchronized
measurement (not ordinary throughput):

| Scope | CPU % | MPS % |
|---|---:|---:|
| Tensor chunk residual | 27.28 | 24.40 |
| Local delayed delta | 25.37 | 14.74 |
| Checkpoint validation | 17.25 | 22.54 |
| Plasticity validation | 13.66 | 6.93 |
| Body residual | 6.14 | 9.23 |
| Static graph guard | 1.56 | 6.84 |
| AdEx | 1.97 | 5.74 |
| Zero reward update | 3.35 | 3.94 |
| Budget | 1.67 | 1.09 |
| Active reward update | 1.33 | 1.00 |
| Conductance | 0.36 | 2.86 |
| Neuron capture | 0.07 | 0.67 |

Residual includes inline projection, ring operations, intermediate
predicates and trace assembly plus synchronization/dispatch, not
projection alone. Hardware utilization and actual GPU kernel times
were not measured. Do not compare the synchronized scopes directly
against the separate M4 Pro measurements.

### Flat native history lookup candidate

Focus on the measured local-delta scope without changing training.
Native history is delay-major `[delay, batch, neuron]`. For each edge at
the same old ring slot and presynaptic index, calculate the exact
flattened linear index `(slot * batch + batch_id) * neurons + pre`
and use a single `index_select` on the native logical history. Batch one
omits redundant batch offsets. The default continues to use the original
learner. The eager-only opt-in `flat_history=True` retains the native
checkpoint, original history write order, native arithmetic order, full
delta and all numeric, budget, static graph and checkpoint checks.
No sparse-event, learning rule, precision or default change. Multi-batch,
noncontiguous history and signed-bit local parity tests, plus complete
pair/reward/competitive reference and restore tests. Compare the complete
prepared eager baseline and candidate on actual CPU/MPS, 4,096/65,536
neurons, reward/competitive, chunks 8/16. Flat indexing creates an
O(batch*edges) int64 temporary, and noncontiguous reshape can copy;
no speed or total memory claim before measurements.


### Actual flattened arrival lookup (PR #375)

Exact merged `8192e73ffadb46ffbc065fba5bf98273eb028932`,
[structural and flat arrival CI](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51554999192).
CPU 12 passed (five actual-MPS tests skipped); MPS runner 17 passed.
All 16 full matched workloads had zero spike mismatch, complete
reference/restore parity (where applicable), CPU trace errors zero and
MPS maximum excitatory current error 6.104e-5 pA in large competitive
cases. CPU geometric mean 1.03263 (8/8 faster), MPS 0.95865 (3/8 faster).
At 65,536 neurons and 1,048,576 edges:

| Device | Mode | Chunk | Default steps/s | Flat steps/s |
|---|---|---:|---:|---:|
| CPU | Reward | 8 | 26.06 | 26.87 |
| CPU | Reward | 16 | 30.94 | 31.79 |
| CPU | Competitive | 8 | 24.84 | 25.15 |
| CPU | Competitive | 16 | 31.02 | 31.88 |
| MPS | Reward | 8 | 40.90 | 40.85 |
| MPS | Reward | 16 | 60.36 | 57.79 |
| MPS | Competitive | 8 | 41.47 | 38.08 |
| MPS | Competitive | 16 | 55.76 | 59.94 |

MPS live allocations unchanged within every matched row, no meaningful
general speedup or production promotion. Preserve exact default and
native state. No T4 allocation for marginal mixed results.

### Checkpoint polarity predicate aggregation

The structural profile attributes 17.25% CPU and 22.54% MPS of
synchronized large competitive transaction time to checkpoint validation.
Evaluate replacement of variable-length boolean-indexed polarity gathers
with equivalent native-layout predicates: exact inhibitory weight equality
(with original floating-point equality semantics), excitatory lower and
upper weight bounds, finite/nonnegative numeric state, future-spike
restriction and finite signed eligibility with zero inhibited entries.
Keep all shape/device/dtype and logical-step checks, and the unchanged
budget reduction. Aggregate valid numeric/polarity/history predicates on
device and read one success scalar in pair validation; check metadata
before reading malformed history, preserve exact rejection reason/order
on invalid input, including simultaneous failures. Separate three-factor
eligibility metadata and combine existing finite/zero checks. No numerical
model changes, new checkpoint schema or relaxed checks. Empty, all
excitatory, all inhibitory, mixed edges, batch three, signed zero, NaN,
future history and simultaneous fault regression tests on CPU and actual
MPS. Existing full benchmark compares unchanged base SHA with candidate
same-runner across all 32 workload conditions. Strict host scalar-read
reduction is required for the three affected learning modes, and
nonincrease for unaffected fixed mode; generic comparator defaults still
require strict reduction in all modes. Measure actual wall time; do not
claim a general acceleration from fewer host reads alone.


### Actual native checkpoint aggregation (PR #376)

Exact merged `730beba95654de2ecda17df1e3abd48d02337b8c`; same-runner
baseline checkout `8192e73ffadb46ffbc065fba5bf98273eb028932`, candidate
merge checkout `a269f239a050b0d3a4b592ba3647d43e9499e2c0`.
The [profile workflow](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51558340803)
verified both checkouts in git, 32 matched cases per device, zero spike
mismatch and full trace/checkpoint plus applicable restore parity.
CPU 95 passed/8 actual-MPS cases skipped; actual MPS 103 passed;
four subtests each.

| Device | All 32 geomean | Learning-only 24 geomean | Learning faster |
|---|---:|---:|---:|
| Linux x64 CPU | 1.0142x | 1.0226x | 22/24 |
| Apple M1 MPS | 1.5029x | 1.6105x | 24/24 |

Large 65,536-neuron, 1,048,576-edge case, chunk eight, host
`aten::item` scalar reads (not GPU kernel events):

| Mode | CPU before → after | MPS before → after |
|---|---:|---:|
| Fixed | 12 → 12 | 32 → 32 |
| Pair | 18 → 15 | 50 → 35 |
| Reward | 26 → 20 | 61 → 40 |
| Competitive | 29 → 23 | 64 → 43 |

Large chunk-sixteen outer steps/s CPU pair 27.52 → 26.96, reward
26.70 → 26.77, competitive 26.21 → 25.91; MPS pair 70.21 → 92.83,
reward 74.38 → 79.15, competitive 67.51 → 81.44. For unchanged
fixed mode, MPS 182.43 → 173.12 at chunk 16, 100.33 → 92.85 at
chunk eight; timing variability matters even with identical code.
No material CPU regression in this comparison (minimum ratio 0.9768).
MPS learning improved in every matched case. The preserved predicates
and full validation tests justify the shared default change, not a
claim of general realtime performance or biological equivalence.

### Cross-rule checkpoint success decision

Build pair-checkpoint predicates in the shared implementation, preserving
every original metadata and numeric check. Pair validation still checks
its own aggregate exactly as before. For three-factor validation reuse
those same device-side predicates with native eligibility finite/zero
checks and the exact original incoming excitatory budget reduction.
On valid three-factor checkpoints, one final host decision replaces
separate pair, eligibility and budget decisions. If eligibility metadata
is invalid, never evaluate it; check pair validity first to preserve
failure order. On invalid numeric state, read individual predicates in
the original order: pair, eligibility finite, inhibited zero, budget.
No relaxation, state/schema changes, training arithmetic changes or
missing failure checks. Budget helper still validates independently for
construction and direct checks. Include competing faults and a finite
within-edge-bounds but over-budget checkpoint on CPU/MPS. Same-run full
profile baseline/candidate strict host scalar-read reduction for affected
reward/competitive, no increase for unchanged fixed/pair, generic strict
comparator default intact. Report measured results before promotion.


### Actual cross-rule aggregation experiment (PR #377 — not merged)

The isolated branch `adelie/aggregate-three-factor-checkpoint` and
corrected commit `8f989c13b9dd67aad516915bdbe74a1f7dc040a5` are retained.
[Profile run 51561941178](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51561941178)
used baseline checkout `730beba95654de2ecda17df1e3abd48d02337b8c` and
synthetic merge `b33c3b2b7a88164a3d472ea10ff34a2ebd3b2946`.
All six PR CI workflows succeeded, CPU 97 passed/9 skipped and actual
MPS 106 passed (four subtests each). All 32 matched conditions on each
device retained full trace/checkpoint parity, zero spike mismatches and
applicable restored continuation. No failure was hidden.

| Device | All 32 geomean | Reward/competitive 16 geomean | Affected faster |
|---|---:|---:|---:|
| Linux CPU | 1.0190x | 1.0250x | 14/16 |
| Apple MPS | 1.1213x | 1.0132x | 9/16 |

Large chunk-eight host scalar decisions reward CPU 20→17, MPS 40→37;
competitive CPU 23→17, MPS 43→37. But 4,096-neuron MPS competitive
speed ratios at chunks 1/4/8/16 were 0.570/0.724/0.776/0.872.
At 65,536 neurons and chunk sixteen, competitive CPU 28.12→29.15
steps/s while MPS 80.73→74.40. Reward MPS 74.10→84.29.
Unchanged modes also varied, so timing cannot be attributed solely to
the optimization. The consistent small-competitive regression and
negligible geometric mean improvement of affected MPS workloads do
not justify adoption. PR #377 closed without merging; main retained
#376, no experimental branch deletion, no additional GPU allocation.
Return to empirical model validation rather than promoting a scalar
read reduction on its own.


### Equal incoming-degree destination bucket projection (experimental)

After #398's negative spike-timing candidate, focus on full-circuit execution. Test an opt-in `degree_bucket` projection: prepartition each existing delay/polarity group by nonzero incoming degree, exact original edge inventory and stable per-destination row order. Gather spike and fixed or emission-time learned weight vectors, reshape without padding, reduce across incoming edges, and index-copy unique destinations into fresh sums. Original ring addition/clear order, all numerical, static graph and checkpoint checks remain. No active-edge pruning: this reduces scatter conflicts rather than edge arithmetic. When more than eight degrees exist, explicitly use the original dense group. Record bucket coverage and additional static tensor bytes; no claim of memory savings. Floating reduction may reassociate; existing tolerances and exact spike parity apply, including duplicates, multiple batches, variable degree, signed zero, learned weights and restored continuation. Compare full 4,096 and 65,536 circuits fixed/competitive, chunks 8/16 on actual CPU/MPS (no fallback), separate preparation and warm timings, no default promotion without meaningful measured benefit. CUDA later only if free and worthwhile.


### Actual degree bucket experiment (PR #399, not merged)

[Workflow 51609692860](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51609692860), artifacts 17778127592 CPU and 17777084186 MPS, branch `adelie/degree-bucket-projection` retained at `d9825f7ec58dbfdc810ca0cdf01ed188972ce583`. All eight PR checks passed. Complete trace differences zero, all checkpoints and restored continuation passed. CPU geometric mean 0.90036x, MPS 0.90296x; CPU 0/8 faster, MPS 3/8 faster. 65,536 chunk 16 fixed CPU 96.91→89.33, MPS108.45→115.75; competitive CPU31.15→29.98 and MPS67.56→61.00 steps/s. Four groups of eight fell back, 209,251/1,048,576 bucketed edges, added 5,339,468 static tensor bytes. No candidate adoption; exact printed reports pinned in evaluation/results/degree_bucket_cpu_qc.json and degree_bucket_mps_qc.json.

### Globally fused active CSR projection (experimental)

Expand outgoing CSR once per batch after emitted spikes, instead of each delay/polarity group. Sort selected original rows, gather only selected edge weights at emission time, map to flat group/destination offsets, one index-add per batch. Preserve existing separate group-to-ring updates, delays/polarities, exact state and validation. No lost edges or active truncation; dynamic sizing still requires a host decision. Unlike degree buckets, projection skips inactive weights/edges. Learning traces still require existing per-edge checks. Global outgoing layout removes per-group CSR pointers and duplicated group-local fixed weights, but flat temporary has group_count*batch*neurons elements. Compare dense, active_csr and fused_active_csr full circuits at 4096/65536 with sparse and stress drives, same data and parity/checkpoints, actual CPU/MPS; report actual event fraction, static layout bytes and warm timings. Default remains dense until meaningful verified benefit; CUDA test only on free available resources after evidence.


### Actual globally fused active CSR (#400)

[Workflow 51612452362](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51612452362), CPU artifact 17779680532 (6 pass,5 actual-MPS skip); MPS artifact 17778707319 (11 pass). 16 full matched CPU/MPS cases, all three modes passed trace/checkpoint/restored continuation and exact spike flags; MPS maximum current error 6.1035e-5 pA. CPU geometric mean 1.19735x vs dense, 1.06328x vs per-group active; MPS 0.96229x vs dense, 1.41609x vs per-group active. At 65,536 neurons, explicit projection layout bytes dense 29,360,128, per-group 41,943,104, fused 17,301,512. This is not the entire model's memory. #400 merged opt-in, default dense unchanged. Exact printed CPU/MPS reports in evaluation/results/fused_active_cpu_qc.json and fused_active_mps_qc.json.

Actual free Colab Tesla T4, exact merged source `5e8ffbc434907e86571b90f7fc39f359aed31a2a`, tree `ad3215fc1dbe75161ee15280560c885178742b0c`, PyTorch 2.14.1+cu130, CUDA 13.0, same current code 65,536 / 1,048,576, 16 steps dt0.2 ms chunk8, two warm runs. All 12 variant checks exact zero trace/spike error and restored checkpoint. Saved notebook [cell 18](https://colab.research.google.com/drive/1bwol5kPcaES-fn_OLW47tz9OBqdSHTtV); selected exact printed statistics in evaluation/results/fused_active_cuda_qc.json (compact snapshot, not original byte-identical report). No subscription/compute units, no paid resource, runtime deleted, no active sessions.

| Rule | Activity | Dense steps/s | Per-group active | Global active | Global CUDA peak vs dense bytes |
|---|---|---:|---:|---:|---:|
| Fixed | .003719 | 82.30 | 78.97 | 47.24 | 146,018,816 vs 160,224,256 |
| Fixed | .125 | 83.63 | 43.44 | 89.96 | 152,285,696 vs 155,186,176 |
| Competitive | .003719 | 46.64 | 69.84 | 78.22 | 214,176,256 vs 226,923,520 |
| Competitive | .125 | 72.85 | 41.34 | 73.91 | 209,981,952 vs 222,729,216 |

Overall CUDA geometric mean 1.01239x vs dense; 1.25503x vs per-group active. Peak allocator differences include live reference and full circuit; only observed matched cases, not universal. Low-activity fixed CUDA was slower, thus no global default change. Dynamic selection host decision still present; future CUDA kernel should avoid host sizing and preserve validation. No repeated marginal Colab allocation.

### Compact global projection indices (experimental)

The global active layout is entirely integer projection metadata: original row order, outgoing CSR pointer, and flat group/destination index. If every zero-based index/terminal pointer fits signed 32 bits, narrow only those three privately owned tensors. Compute domain bound before conversion with Python integers; reject oversized domains, do not overflow or silently fallback. Original graph, checkpoint, learning edge/weights and delay semantics remain unchanged. New opt-in fused_active_csr_i32; exact comparison with existing int64 global active on actual CPU/MPS sparse/stress 4k/65k fixed/competitive under all original numerical and restore gates. Report actual static layout and warm speed; no default promotion until evidence, no new GPU allocation unless material gain. These indices are not the entire model memory; expected exactly half logical index bytes, verify actual runtime.


### Actual compact global projection (#401)

[Workflow 51617444934](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51617444934), CPU artifact 17779984850 (12 pass, 9 actual-MPS skip), MPS artifact 17781491413 (21 pass). All 16 full conditions exact zero trace and spike errors, complete checkpoint and restoration. CPU speed geometric mean 1.00401x, MPS 1.07313x, 7/8 MPS cases faster. Large sparse fixed MPS 83.893→105.036 steps/s, stress fixed 81.639→88.520, sparse competitive 54.240→59.108, stress competitive 51.015→54.174. Layout bytes 17,301,512→8,650,756 (-50%, -70.54% vs prior dense layout 29,360,128). CPU/MPS actual int32 private metadata, no canonical graph or weights/checkpoint change. Default not changed; exact logged reports evaluation/results/compact_global_cpu_qc.json and compact_global_mps_qc.json. No new CUDA allocation.

### Fourfold circuit scaling diagnostic

The current measured 65,536 / 1,048,576 graph is not a capacity limit. Measure a separate 262,144 / 4,194,304 synthetic graph at fixed mean degree 16 and 16 steps with chunk eight, 0.2 ms timestep. Compare dense versus compact active CSR, fixed and competitive learning, sparse and stress input. Independent full trace and exact spike, checkpoint and restored continuation parity against the reference. Release reference traces before timed runs; each size runs as its own process. Record preparation, logical projection/trace/checkpoint tensor bytes, separate sampled host RSS and live MPS bytes (not peak); preflight insufficient runner memory explicitly skips rather than treating it as performance evidence. No change to production circuit, learning or precision; no cognition claim. Only free CPU and MPS tests, no new CUDA allocation for this diagnostic.

Initial [run 51627080918](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51627080918) had a valid 65,536 full-circuit result on both devices (10 passed/4 skip CPU, 14 passed MPS). CPU compact sparse fixed 66.70→97.41 steps/s, competitive 25.96→31.85. All eight measured conditions exact trace, zero spike mismatches, restore passed. At 262,144 the existing reference competitive eligibility element limit refused the workload (13,893,632 > 10,000,000), not an OOM; MPS preflight rejected host available 3,589,308,416 < 3,670,016,000 planning threshold. No large-scale result from this run. Preserve exact printed reports; test intermediate 131,072 for both rules and 262,144 for fixed only without changing the existing native limit or reducing the memory headroom. General CI does not install optional psutil; import the existing optional dependency and fail closed on its absence, while the dedicated workflow requires it.

### Actual expanded scale (#404)

[Workflow 51628674126](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51628674126), CPU artifact 17786457309 and MPS artifact 17787140244. CPU 12 tests passed/4 actual-MPS skipped; MPS 16 passed. All 20 matched workloads, 40 variants, passed full trace, zero spike mismatches, and exact restored continuation within the original gates. Compact global layout and actual throughputs:

| Device | Neurons | Fixed sparse dense → compact steps/s | Competitive sparse dense → compact steps/s |
|---|---:|---:|---:|
| CPU | 65,536 | 66.15 → 97.39 | 26.00 → 31.77 |
| CPU | 131,072 | 33.25 → 50.66 | 12.31 → 14.84 |
| CPU | 262,144 | 16.68 → 25.26 | blocked by native eligibility bound |
| M1 MPS | 65,536 | 93.23 → 51.39 | 54.38 → 53.70 |
| M1 MPS | 131,072 | 54.61 → 40.63 | 27.38 → 31.22 |
| M1 MPS | 262,144 | 26.03 → 30.61 | blocked by native eligibility bound |

At 262,144/4,194,304 edges fixed weights, explicit projection layout
117,440,512 → 34,603,012 bytes, MPS live sparse 447,555,840 →
360,317,696 bytes; CPU sparse RSS sampled 1,268,244,480 →
1,420,369,920 bytes (not a broad whole-runtime memory saving).
131,072 competitive native checkpoint 32,505,856 bytes. Current
native three-factor guard 10M elements, 262k asks 13,893,632 elements;
no claim of 262k learning. Six exact reports saved in
evaluation/results/large_scaling_{cpu,mps}_{65536,131072,262144}.json.
No production mode changes or extra GPU allocation.

### Implicit packed three-factor state (isolated diagnostic)

Individual factored-arrival and compact-excitatory-eligibility candidates
did not establish general speed gains. Combine them differently:
use a dense delay/source arrival table (D*N, not E), with per-edge
lookups derived from shared native delay and presynaptic indices
instead of persistent additional group maps. Keep only excitatory
eligibility and an int32 stable excitatory index, widening transiently
only where required. All weights, history, post trace, full edge delta,
pre-clipping overflow flags, inhibitory zero/sign and budget semantics
remain. Reject nonfactorable native arrival including signed zero,
and inhibited negative zero. Check each native-expanded step against
the unchanged original learner, all native predicates plus compact
predicates, and an explicit native tensor boundary round-trip.
This diagnostic changes no production code, guard or checkpoint schema.

At 65k and 131k native-bounded graphs, compare matched native and
packed eager kernel chunks including conversion and validity checks,
both zero and signed reward, sparse and high activity. Report mutable
state bytes, additional static index bytes, shared delay cache;
temporary gather/allocator costs excluded from byte counts. Net bytes
and speed are experimental, not whole-circuit claims. An extrapolated
262k packed element count uses the observed excitatory ratio; it does
not authorize native guard bypass or establish large-state correctness.
If net bytes are smaller, evaluate actual end-to-end memory/throughput
at the existing 131k native ceiling before designing a separately
resource-bounded new state format.

### Actual implicit packed state (#405)

[Workflow 51632999450](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51632999450)
CPU artifact 17788030460 (18 tests passed, 4 actual-MPS skip) and MPS artifact
17786094148 (22 passed). All 32 trajectories passed native roundtrip
and existing numerical acceptance. CPU all 16 exact bit/sign;
MPS 15/16 exact, maximum error 4.47e-8. At 131,072 neurons, native
state 6,946,816 elements / 26,214,400 bytes → 4,955,300 elements /
18,248,336 bytes; added index 6,714,032 bytes, combined 24,962,368
bytes (4.78% saved). Geometric mean speed ratios CPU 0.92412,
MPS 0.86235; 0/16 and 1/16 faster, respectively. The estimate at
262,144 from observed excitatory ratio is 9,910,600 packed elements;
not a verified 262k runtime and no guard change. Exact reports in
evaluation/results/packed_state_cpu_qc.json and packed_state_mps_qc.json.
No production promotion or GPU allocation.

### Mask-based packed state variant

Avoid storing even the int32 excitatory index: use the existing graph
polarity mask with stable row-major masked select/scatter. Dynamic
selection and transient mask inversion may cost more, and are timed.
Use a single aggregate device predicate for exact arrival values,
sign and inhibited positive zero at native input conversion, preserving
the original failure order and full native validation. No new state
schema or capacity guard relaxation. Compare native, indexed, and
masked variants for 65k/131k isolated trajectories, both activity
periods and reward branches. Test all excitatory, all inhibitory,
empty and mixed graphs, independent batches and invalid checkpoints.
Logical extra static index savings exclude temporaries; any speed
regression remains opt-in diagnostic, no whole-circuit or cognitive claim.

### Actual mask packed state (#406)

[Workflow 51635417043](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51635417043),
CPU artifact 17787434697 (24 passed/8 actual-MPS skips) and MPS
artifact 17789185322 (32 passed). All 64 matched candidate trajectories
passed native round-trip and numerical limits; CPU 32/32 signed-bit
exact, MPS mask 16/16 and index 15/16 exact, maximum index error 4.47e-8.
131k mask extra static bytes only 32 (vs int32 index 6,714,032).
Mutable+static mask 18,248,368 vs native 26,214,400 bytes, 30.39%
logical reduction, excluding transient mask/gather/allocator.
CPU geometric means index/native 0.85484, mask/native 0.74240;
MPS 0.90808 and 0.62919. Mask/index 0.86847 and 0.69289;
zero faster on either hardware. No production promotion. Exact
reports evaluation/results/masked_packed_cpu_qc.json and
masked_packed_mps_qc.json. No repeated GPU allocation.

### Fixed-shape relative eligibility index and precision compilation

Dynamic mask selection had a substantial throughput penalty. Try
block-relative eligibility indices: each group of 64 sorted
excitatory edge positions has one signed-int32 base and uint8
offsets. Explicitly validate strict ordering, nonnegative and
representable input, each offset <= 255, and exact roundtrip before
use. Pad the last block with its last valid index. A large gap
rejects rather than silently truncating or falling back. Decode
once per kernel call and reuse the transient index for gather and
index-copy; do not persist the full index. Report encoded static
bytes and decoded temporary bytes separately.

Compare same native, int32-index packed and relative packed
state in 65k/131k competitive zero and signed-active modes:
eager and actual Inductor precision-compiled full graph kernels,
full edge delta, native validation, native boundary roundtrip
and actual compilation calls, no warm recompiles. A compiler
failure is explicitly reported without compiled throughput; no
fallback is counted as successful. This is a bounded isolated
experiment, not a new production checkpoint or capacity guard.

### Actual relative packed index and compiled comparison (#407)

[Workflow 51637375359](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51637375359),
CPU artifact 17787654996 (30 tests passed, 12 actual-MPS skip), MPS artifact
17787559859 (42 passed). All 16 actual compiled rows passed and no warm
recompiles. Eager CPU/MPS exact signed-bit trajectories for both packed
variants; compiled CPU exact 8/8 each, MPS 7/8 each with max error 5.960464477539063e-8.
131k added index bytes 6,714,032 → 1,783,468 (-73.44%), actual
temporary decoded index 6,714,000 bytes separately; packed state+static
20,031,804 vs native 26,214,400 (-23.59%). Eager geo CPU native-relative
0.81672 vs int32 0.81423, MPS 0.84880 vs 0.80689. Compiled CPU
relative/native 0.60099, MPS 1.03749; MPS native eager was still
faster than packed compiled. 131k competitive active period8 CPU
relative eager 10.69 → compiled 23.82 isolated steps/s, but native
compiled 33.16. MPS relative eager 37.70 vs compiled 20.13, native
eager 47.61. No production promotion. Exact reports
evaluation/results/relative_packed_cpu_qc.json and relative_packed_mps_qc.json.

### Bounded target-sharded reference for 262k packed learning

The existing native three-factor state would require 13,893,632
elements at 262,144 neurons and 4,194,304 synapses, above its
10,000,000 guard. Keep that guard. A separate packed isolated learning
test applies the same element budget to actual mutable packed state;
verify count before allocation, conservative host/MPS planning
preflight and separate aggregate reference-state planning limit.
No full native initialization, validation or checkpoint at this size.

To verify learning independently, split native reference edges by
disjoint contiguous **postsynaptic target** ranges, retaining original
edge order and all inputs to each target so the competitive
reduction is unchanged. Both references retain the same full emitted
history/post trace. Every shard separately obeys the original state
guard. Compare the packed output against all shard traces, weights,
eligibility, deltas, finite and budget flags at every step. Reconstruct
a fresh packed state from native shard tensors midway, requiring exact
factorability and identical post/history including signed zeros.
At 65k and small tests also require direct monolithic native parity.
At 262k only the bounded native shards may be used. The timed pass
releases reference shard graphs and performs state-resident packed
learning with complete state checks on externally generated spikes.
This is isolated plasticity, not whole recurrent learning or a new
production checkpoint. Any unsupported or over-budget condition stays
unmeasured; no limit override or promotion.

### Actual 262k sharded packed learning (#408)

[Workflow 51639180096](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51639180096),
CPU artifact 17789766513 (9 passed/5 skips), MPS artifact 17788199924
(14 passed). CPU 262,144 neurons, 4,194,304 edges, exactly
9,910,050 packed elements (native 13,893,632 above its unchanged guard),
36,494,472 mutable bytes, 3,566,292 extra static index bytes and
13,425,800 decoded temporary bytes. Native reference shards
7,603,460 and 7,600,892 elements; all isolated traces, deltas, weights,
eligibility and tensor boundary restore exact. Sparse/high activity
changed 10,405/3,356,450 excitatory edges; 4.392/4.380 isolated CPU
steps/s. MPS 262k explicitly skipped (host available 3,493,249,024
below planning 3,670,016,000); 65k both devices direct and shard checks
passed, CPU exact and MPS max error 5.96e-8. Exact reports in
evaluation/results/sharded_packed_{cpu,mps}_{65536,262144}.json.
This is actual isolated learning, not a full recurrent 262k
model or production checkpoint, no new default.

### Historical peak regression check

Recent 65k/131k/262k diagnostic conditions differ from the historical
205.14 steps/s MPS fixed result (#352: 65k, original stress, chunk16).
Reproduce the exact #352 main merge 12a9b6b8a041d5c2ffc2e244b44926ab8f53eec7
and current pre-check main efd923cd5680d6f34add9689894744f889315d80
on the same free CPU and MPS runners with the original identical
profile/workload source, 65k/1.05M, fixed and competitive, chunks8/16,
16 outer steps, dt0.2ms, two substeps, three warm samples, order
old/current/current/old. Verify immutable SHA, source blob matches,
same software/hardware/session configuration, reference/restore checks
and identical activity, and report per-pair ratios and six-sample
medians. No claim that a different chunk or projection mode's speed is
a regression; prioritize fixing a consistent measured loss before
further active-circuit work. No CUDA allocation, no production change.

### Actual historical peak comparison (#409)

[Workflow 51640891684](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51640891684),
CPU artifact 17790528779 and MPS artifact 17791081930, six tests
each. Exact identical workload/profile blobs and checkout SHAs,
same runner PyTorch, 0.125 spike and outgoing event fraction, all
independent reference/checkpoint gates passed. M1 (Virtual) results
steps/s six-sample medians:

| Condition | Historical | Current |
|---|---:|---:|
| Fixed chunk8 |84.70|73.88|
| Fixed chunk16 |170.44|188.74|
| Competitive chunk8 |47.40|52.91|
| Competitive chunk16 |76.54|81.51|

Fixed chunk8 showed consistent losses in both counterbalanced pairs
(ratios .7135/.8909), median -12.77%. Fixed chunk16 median improved
but pair ratios .7829/1.3195 show timing variability. CPU all four
ratios ~1; no consistent regression. This is the historical default
path comparison, not CUDA or every mode. Exact results in
evaluation/results/historical_peak_cpu_qc.json and
historical_peak_mps_qc.json.

Source audit: old and current adaptive_dynamics, heterogeneous_adex,
heterogeneous_adex_runtime_state, heterogeneous_adex_circuit and
sparse_connectivity file blobs are identical. Default fixed eager
dense step uses same tensor math with added optional dispatch branches
and private wrapper; static graph, checkpoint and capture guard
method source is identical. No causal attribution to a code change
from timing alone. Test a targeted smaller-chunk synchronization
optimization instead of disabling validation.

### Aggregate static graph guard (isolated fixed-circuit experiment)

Exact graph guards each read five host booleans (four tensor equal
checks plus weight sign bits). Keep configuration identity, dimensions,
shape/dtype/device, exact equality and signed zero; aggregate device
predicates before one host decision. No guard removal, no production
code change. Test private tensor mutation and configuration replacement
on CPU and actual MPS. Measure native versus subclass on fixed dense
eager 4096/65536, sparse/stress chunks8/16 with six alternating warm
runs, reference and restore parity. Separate guard wall times and host
operator counts (not GPU attribution); compare six paired ratios.
If no meaningful improvement, keep original defaults and prioritize
actual activation-aware circuit design.

### Actual aggregate fixed guard experiment (#410)

[Workflow 51642782345](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51642782345),
CPU artifact 17791034084 (9 tests passed/8 actual-MPS skipped);
MPS artifact 17790553821 (17 passed). All sixteen full matched
conditions exact trace and spike parity plus applicable restored
continuation. MPS 8/8 gains, geometric mean 1.19260; 65k stress
chunk8 73.53→84.20 steps/s (+14.52%, five of six pairs faster),
sparse chunk8 72.40→88.25 (+21.90%, six of six). MPS isolated
65k guard native 16.71→3.53 ms, host aten::equal 5→0 and item
5→1. CPU geo 0.99166, isolated guard 2.26→2.82 ms; no CPU
promotion. Exact reports evaluation/results/aggregate_static_guard_cpu_qc.json
and aggregate_static_guard_mps_qc.json.

Apply only to default fixed eager dense MPS, subject to full actual
verification. CPU, all learning and opt-in modes retain the original
guard. Both implementations retain exact graph/config identity,
metadata, tensor value and signed-zero checks. The same diagnostic
workflow now compares current default against explicit native guard
control on identical numerical code, including actual dispatch tests,
tamper failures and full reference/restore parity.

### Applied fixed eager dense MPS guard (#411)

[Workflow 51644420881](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51644420881), CPU artifact 17791887423 (10 passed/9 MPS skips), MPS artifact 17790654292 (19 passed). All 16 matched conditions had zero trace error and zero spike mismatches, with reference checkpoint and restored continuation checks passed where applicable. CPU native/default geometric mean 1.00312. MPS default/native geometric mean 1.16612, seven of eight conditions improved. At 65,536 nodes and 1,048,576 edges, sparse chunk8 82.93→96.44 steps/s (six of six pairs faster), stress chunk8 82.78→91.00 (four of six); sparse chunk16 163.86→183.47, stress 162.07→160.74 (−0.82%, four of six pairs faster). No material regression; all eight PR workflows passed. This is fixed-weight eager dense MPS only; not a new learning or CUDA speed result. Applied reports in evaluation/results/aggregate_static_guard_applied_cpu_qc.json and aggregate_static_guard_applied_mps_qc.json.

### Exact shared background and active AdEx evaluations (candidate)

The earlier projections already visit only emitted source edges in the sparse mode, but still integrate all neurons. This isolated fixed-weight batch-one experiment shares the full discrete Euler trajectory for neurons with identical parameter records and canonical state receiving a declared common current and zero synaptic current. It retains all substeps, including the exponential current and adaptation; it does not treat silence as stationary. A different signed input/state promotes a cell before its next update, and it remains individual for the chunk. Background spikes are replicated, not suppressed. Each chunk reconstructs membership from the native checkpoint; no added hidden checkpoint state is required. If sharing cannot reduce actual integration count, the original dense integration resumes until the chunk ends.

Measure both paths with the same fused active CSR projection and full native trace/checkpoint contract, using 4,096 and 65,536 neurons, sparse/stress drives (50 pA shared baseline declared), 8/16-step chunks and four alternating paired timings. Count every actual neuron integration including background representatives, and measure separate memory passes. Test exact small trace/state parity, arbitrary native restore, negative input, autonomous firing, dense fallback and invalid batch. Native checkpoint/trace and spike checks remain mandatory. Realized integration count is not end-to-end FLOPs; dense input scans, conductance, output and checkpoint still scale with population size. No default promotion or extrapolation to a complete human brain. Next, only after validating the candidate, explicitly separate sparse input, event mailbox and lazy state/trace materialization, and evaluate learning independently.

### Measured shared-cohort candidate results (#412)

[Workflow 51646960971](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51646960971), CPU artifact 17793171603 (6 passed, 6 accelerator skips), MPS artifact 17791998639 (12 passed). All sixteen reference comparisons reported zero spike/trace errors and native checkpoint parity, including applicable restored continuation. At 65,536 neurons, 1,048,576 edges, sparse 16-step chunk used 31.1121% of dense neuron evaluations (68.8879% fewer); sparse chunk8 47.0532%, stress 95.5112%. This is arithmetic evaluator count, not total work. Overall end-to-end performance regressed across all 16 conditions: CPU geometric ratio 0.86659 and MPS 0.81062. Sparse16 CPU 191.06→158.56 steps/s, MPS 169.28→117.46; sparse8 CPU 101.48→89.48, MPS 82.73→76.50. Dense trace materialization and dynamic selection are plausible overhead sources; not separately attributed. No default change. Results saved in evaluation/results/cohort_adex_cpu_qc.json and cohort_adex_mps_qc.json.

### Actual sparse state and delayed mailbox (candidate)

Keep ordered active neuron IDs with compact voltage/adaptation/conductance, common cohort trajectories, and sparse delay slots; advance only the union of previously active cells, sparse current overrides and arriving target IDs. No dense neuron state/trace materialization inside ordinary steps. Precomputed graph CSR provides emitted-source outgoing rows; sum into unique group/destination keys then merge each group into its due sparse slot in original addition order. Background spikes explicitly enumerate their members if needed. A checked native checkpoint is constructed only at the request boundary. Import native state once; reject unsupported negative-zero conductance/queue checkpoints explicitly. Dense debug trace is opt-in and used to compare all four reference fields exactly; no default or learning change. 

Compare the same requested spike IDs and final native checkpoint against dense reference API, with identical current overrides (conversion time printed separately), 4K/65K sparse/stress and both chunk sizes. The dense public API internally materializes traces; sparse debug timing is separately reported, not conflated with sparse-only timing. Check exact reference and restored continuation, actual active+cohort evaluations and visited outgoing edges. Native import/export and owned static graph still scale with N/E, even though per-step state/queue activity does not require full population scans in the ordinary sparse case. Highly active random topology can wake almost every cell; do not extrapolate to biological or cognitive capability. Measure actual CPU/MPS; fail rather than silently falling back on unsupported operations.

### Measured sparse state and mailbox candidate (#413)

[Workflow 51648617435](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51648617435): CPU artifact 17793297226 (10 passed, 10 MPS skips), MPS artifact 17794081906 (20 passed). Exact spikes, full debug traces, checkpoint parity, and edge visitation across all 16 conditions. At 65k sparse chunk16, evaluated fraction 31.1121%, CPU 155.07→113.44 steps/s (debug 105.84), MPS 165.55→74.17 (debug 70.64). Stress chunk16 CPU 122.88→40.49, MPS 121.39→45.25. Sparse-only geometric ratio CPU 0.52829 and MPS 0.37947; full debug 0.51029 and 0.37446. All sixteen matched conditions slower. Dynamic tensor indexing and mailbox operations likely impose substantial overhead; no profiler attribution claimed. No default promotion. Exact results in evaluation/results/sparse_cohort_cpu_qc.json and sparse_cohort_mps_qc.json.

### Native Metal recurrent step fusion candidate

The target is fewer device launches and less Python orchestration, rather than another dynamic sparse Python structure. Build incoming CSR once, group each target's edges by descending delay and polarity with stable original order. At each step gather source spikes from the earlier chunk's spike history, add them to any initial pending slot in chronological arrival order, integrate conductance and the original AdEx Euler substeps, and write all four full trace channels and spikes in one native Metal dispatch. Reconstruct the exact native pending rings in one final dispatch so ordinary checkpoint restore still works (including chunks shorter than the delay). No missed events, no larger timestep, and no reduced precision. Batch-one FP32 fixed weights, Metal only, reject unsupported hardware and signed negative-zero queues; no CPU fallback, no default or learning changes. See [PyTorch compile_shader](https://docs.pytorch.org/docs/main/generated/torch.mps.compile_shader.html) and [upstream Metal kernel dispatch guidance](https://github.com/pytorch/pytorch/blob/main/.agents/skills/metal-kernel/SKILL.md).

Disable fast math and FP contraction in the shader; compare against the existing near-cutoff cancellation workload before reporting speed. The previously measured CUDA threshold defect demonstrates why ordinary trace parity alone is inadequate. Compare 4k/65k sparse/stress, chunks8/16, four alternating runs vs default dense, fused active and compiled-precise fixed paths on the same actual M1 runner. Preserve full trace fields and native checkpoint, verify actual shader dispatch count (one per step plus pending reconstruction), report native constructor separately and require exact spikes plus existing numeric tolerances. No peak throughput claim before actual CI; next CUDA and CPU native variants should share incoming-history semantics only if validated. User's current priority is maximizing actual full-circuit step/s while preserving accuracy and integrity.

### Native Metal incoming recurrent result (#414)

[Workflow 51650281843](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51650281843) actual MPS job 159654296435, artifact 17792834692, 5 tests passed, all 8 native matched rows zero full trace errors, zero spike mismatches and checkpoint/restore parity. Near-threshold cancellation: 1,820/4,096 and 29,126/65,536 outer spikes exactly reproduced, all four trace fields zero error and no out-of-tolerance voltage. Native geometric ratio vs fastest of dense/active/compiled-precise 1.237646; 7/8 wins. At 4K, sparse8 443.32→640.08, sparse16 555.74→797.69, stress16 488.71→829.50 steps/s. 65K sparse8 83.62→87.48, sparse16 156.52→168.21, stress8 97.38→94.25, stress16 181.02→186.52. This exceeds matched alternatives in most cases but not all, and still falls below the 5,000 step/s real-time target at 65K. Full report evaluation/results/native_metal_incoming_qc.json. Isolated fixed-weight candidate; no default or learning change.

### Coalesced SELL-C32 packed incoming and longer numerical chunks

The native CSR shader uses one thread per destination; consecutive threads may load their next input edge at strided positions. Candidate SELL layout pads each consecutive block of 32 destinations to that block's maximum incoming degree, storing edge rank-major so same-rank loads across targets are adjacent. Source identity (20 bits) and delay/polarity key (11 bits) are checked and packed into one positive int32; original edge order within each target is unchanged, unvisited pad slots are never used. Compare actual layout slots/bytes: padding may counteract packing, no unmeasured memory claim. Only replace incoming memory traversal in the verified shader, retaining original arithmetic, full trace, native checkpoint and threshold checks. CSR native baseline remains unchanged. Compare 64 outer steps with chunks8/16/64, same dt and substeps, so larger chunk only changes validation/checkpoint amortization. Control against dense, fused active, compiled-precise and original CSR native on the same MPS runner; record actual dispatches, exact threshold and spike/checkpoint parity, four paired timings at 4K/65K with sparse and stress. No automatic default promotion; if useful, port validated incoming scheme to CUDA and native CPU next.

### Coalesced Metal and chunk scaling measured (#415)

[Workflow 51651946167](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51651946167), actual job 159659881476, artifact 17794074127 (9 passed). CSR and SELL near-threshold exact (1,820/29,126 spikes, zero out-of-tolerance voltages), 12 matched SELL full traces all zero error and checkpoint/restored parity. SELL/CSR geometric mean 1.141256, 11 of 12 gains. At 65,536 neurons, 1,048,576 synapses, chunk64 sparse CSR 356.45→SELL 537.41 outer steps/s (+50.77%), stress 348.68→534.80 (+53.38%), stock compiled 297.17/301.91. Chunk16 sparse 123.41→137.05, stress 142.78→162.07. 4,096 chunk64 sparse 2274.17→2871.62 (+26.27%), stress 2424.63→2832.28 (+16.81%). 4K stress16 regression 739.86→650.32, so no blanket default. Incoming layout at 65K 12,845,060→13,288,452 bytes (+3.45%, padding outweighs pack), but memory access improves throughput on long chunks. 64-step full trace at 65K is 71,303,168 bytes, dt still 0.2 ms. Not real-time 5,000 steps/s yet; no learning throughput or cognition claim. Report evaluation/results/native_metal_sell_qc.json.

### Native CPU/CUDA incoming history port candidate

Port both validated incoming layouts to an isolated C++/CUDA implementation. Native C++ parallel target loop or one CUDA kernel per outer step issued by a single native host call per chunk, plus pending reconstruction. Same stable group sums, exact numerical equations, packed source/group domain checks, safe pointer sizes/devices and per-edge bounds, checked native checkpoints and full trace. Compile with FP contraction/fast math disabled, and test near-threshold cancellation with current acceptance criteria before speed; any actual rejection must be diagnosed, not hidden. Existing backends unchanged. Explicit Linux native CPU job on free public runner; CUDA actual hardware must be separately tested on verified free GPU, and released. Compare CSR/SELL native against same-run stock dense/active/compiled precise at 4K/65K, 64-step horizon and chunks8/16/64; record one native host invocation per chunk and all true kernel/loop dispatches. JIT build time separately reported. No fallback on unsupported toolchain, no native default or learning claims. PyTorch official [native extension API](https://docs.pytorch.org/docs/stable/utils/cpp_extension.html).

### Native CPU/CUDA port measured (#416)

[CPU workflow 51654289298](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51654289298), job 159667697885, artifact 17796162353, 7 passed/6 CUDA skips. Both CSR/SELL thresholds exact, all 12 native full trace/reference/checkpoint/restore rows zero spike and trace errors. Native best vs fastest stock geometric ratio 0.70205; 2/12 wins. 65K chunk64 sparse stock active 285.13 vs CSR 101.29, SELL 85.58; stress stock active 171.95 vs CSR 98.55, SELL 84.14. CPU default stays unchanged. 4K stress64 CSR 1774.78 vs stock compiled 1474.42. Report evaluation/results/native_incoming_cpu_qc.json.

Separate actual free Tesla T4 (PyTorch 2.14.1+cu130, CUDA 13.0), exact source head 524e78eb4914fe9306184f93419d81cbdd606b83 tree 7603d1abe35cc380b8880a97fd195fb3ebdd6546, 7 passed/6 CPU skips, benchmark exit 0. Both layouts' threshold 1,820/29,126 spike counts reproduced exactly, no voltage tolerance violations; all twelve native full trace rows report zero voltage/adaptation/current error, exact spikes and verified full checkpoint/restore. Best native vs stock geometric ratio 1.59588, 11/12 faster. 4K chunk64 sparse CSR 6851.16 vs stock compiled 1679.52; stress CSR 6926.96 vs 1683.81. 65K sparse64 SELL 839.34 vs stock compiled 691.87 and native CSR 648.98; stress SELL 811.83 vs stock 641.53 and CSR 577.88. Native best at stress16 147.88 vs stock 154.86, no universal default. Explicitly returned free T4 runtime after results, no paid allocation. Exact JSON recovered from saved notebook cell output and byte-for-byte source digest 8137d3f3b3bf83f60be747bbba8c7d7dffd2256524dc2a967eb4eb43825e9439 verified, evaluation/results/native_incoming_cuda_qc.json. Fixed-weight synthetic full circuit only; not comparable cognition or proof of real-time human brain scaling. Current 65K target 5,000 steps/s remains about 5.96x from 839.34.

### Byte spike history and extended fixed-weight native Metal chunks (candidate)

A spike history entry is binary, so a physical uint8/Metal uchar is sufficient. Only the stored spike representation changes from int32 to byte; firing, conversion to canonical Boolean trace, delayed delivery, original equations and validation are identical. Keep original SELL int32 and stock compiled-precise baselines; measure actual history bytes and native dispatches. Compare 256 outer steps with 64/128/256-step chunks, dt/substeps unchanged, full trace/checkpoint still retained. Boundary frequency decreases while memory and observation latency increase. A capped 32-step streaming dense reference checks every full candidate trace field, spikes, final native checkpoint at each chunk boundary and actual restored continuation across boundaries without holding a full dense 256-step reference. Conservative host/MPS headroom estimate before larger chunks; report explicit insufficient-memory skips, do not invent unmeasured speeds. Near-threshold parity required. No default or learning changes; separate event-only output mode would be a different observable contract and must be benchmarked separately.


### Native Metal byte spike history and extended chunks (#417)

Actual free macOS-15 MPS runner, 256 fixed full-circuit outer steps, FP32, 0.2 ms dt, batch one. Candidate raw report: [native_metal_byte_qc.json](../evaluation/results/native_metal_byte_qc.json). PR head `bcdafe2d667fe52dfd893a3f4c1d510182d2547b`, tested merge `16aa72439c31b307ba95d2ed9418e3ee5ead2776`; run [51657710216](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51657710216), artifact 17796144739, SHA256 `0ba97d565c4f10377f416c21f1f02aed2c70de544e6eaf333bc15b943a4ae4b8` (archive digest).

| neurons | regime | chunk | stock compiled steps/s | native SELL int32 | native SELL byte |
|---:|---|---:|---:|---:|---:|
| 4096 | sparse | 64 | 1181.30 | 1934.83 | 1983.27 |
| 4096 | sparse | 128 | 1961.40 | 4812.18 | 4852.87 |
| 4096 | sparse | 256 | 1599.51 | 7814.37 | 8048.53 |
| 4096 | stress | 64 | 955.27 | 1101.11 | 1791.30 |
| 4096 | stress | 128 | 1062.67 | 3850.92 | 4734.81 |
| 4096 | stress | 256 | 3616.94 | 10542.75 | 11984.29 |
| 65536 | sparse | 64 | 287.99 | 490.60 | 487.83 |
| 65536 | sparse | 128 | 343.19 | 798.11 | 883.86 |
| 65536 | sparse | 256 | 436.18 | 1052.89 | 1282.65 |
| 65536 | stress | 64 | 284.87 | 567.16 | 630.31 |
| 65536 | stress | 128 | 400.28 | 768.42 | 858.44 |
| 65536 | stress | 256 | 417.83 | 987.33 | 1253.17 |

All 12 matched rows validated, no skipped memory conditions. Near-threshold 4,096/65,536 cases had 1,820/29,126 identical spikes and zero trace error. Streaming full trace comparisons, native checkpoint and restored continuation passed; 12 dedicated tests passed. Byte history is 75% smaller (16 MiB vs 64 MiB at 65,536 × 256); not total memory. Geometric mean byte/int32 1.1457, 11/12 faster; the 65K sparse 64-step chunk was 0.56% slower. At 256, sparse 1282.65 and stress 1253.17 steps/s, 1.218×/1.269× vs matched native int32. Chunk size amortizes boundary costs; no timestep change. Still fixed-weight synthetic benchmark, not learning or human cognition, and no production default switch. Longer chunks increase latency and trace memory.

Next candidate: direct CUDA/CPU byte history preserving the existing checked native arithmetic/ordering. Compare native CSR/SELL int32 and byte plus stock compiled, same 256 steps, exact checkpoint validation, free real GPU only if accessible. No paid allocation or unverified backend promotion.


### Native CUDA byte history and extended chunks (#418)

Actual free Colab Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0. Tested exact head `ccb1912b88f9a539bcacb3fa5a84677b1d14d38e` tree `ac95f40f21a04126fa471a06e31669e009dfb799`. GPU tests 10 passed, 8 CPU-specific skips. Benchmark exit 0; a subsequent notebook wrapper accessed a missing cuda_device_name report field (actual GPU independently printed at cell start); raw result recovered directly from runtime file editor, copied and verified unchanged (51,680 bytes, SHA256 `cd0bcebc28cabf97c7dc5513c9c237f8cc00146402e62818dd8d817ed1ee4bd9`). See [CUDA raw report](../evaluation/results/native_cuda_byte_qc.json). Final result metadata is not retroactively altered. Added device name to future reports only. No new runtime allocation and free GPU was returned.

| neurons | activity | chunk | compiled stock | CSR int32 | CSR byte | SELL int32 | SELL byte |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | sparse | 64 | 1484.82 | 5351.08 | 5587.29 | 5368.04 | 5414.45 |
| 4096 | sparse | 128 | 1665.31 | 9440.34 | 10026.76 | 8430.18 | 8693.09 |
| 4096 | sparse | 256 | 1812.98 | 12498.87 | 13288.21 | 11837.76 | 12355.82 |
| 4096 | stress | 64 | 1072.60 | 3635.43 | 3788.54 | 3765.79 | 3727.14 |
| 4096 | stress | 128 | 1719.76 | 8651.61 | 9331.55 | 8432.81 | 8775.58 |
| 4096 | stress | 256 | 1849.17 | 12033.52 | 13372.77 | 11831.37 | 12342.81 |
| 65536 | sparse | 64 | 518.73 | 499.50 | 524.30 | 580.27 | 614.52 |
| 65536 | sparse | 128 | 819.57 | 816.59 | 770.16 | 722.39 | 715.47 |
| 65536 | sparse | 256 | 819.67 | 919.73 | 1005.49 | 1518.67 | 1543.68 |
| 65536 | stress | 64 | 524.63 | 505.73 | 542.64 | 632.00 | 642.69 |
| 65536 | stress | 128 | 854.70 | 816.43 | 875.99 | 1250.37 | 1250.19 |
| 65536 | stress | 256 | 1248.69 | 1212.16 | 1329.90 | 2232.42 | 2353.09 |

All 12 rows, no skips; exact native spikes and analog trace values, all checkpoints and restored continuation checked; 4K and 65K threshold spike counts 1,820 and 29,126 exact. Byte/32-bit geometric mean CSR 1.0600, SELL 1.0242. Largest 65K 256-step stress result 2353.09 steps/s (SELL byte) against matched int32 2232.42, stock 1248.69; sparse 1543.68. 4K 256-step stress CSR byte 13372.77. Longer chunks amortize boundary overhead, not dt changes. No default promotion. CPU build and test also independently passed 10 tests; [CPU raw report](../evaluation/results/native_cuda_byte_cpu_regression_qc.json) retains old int32 performance regression measurement, not measured byte throughput. CI run [51660094717](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51660094717), archive SHA256 c5b81ae9acfffc78399ca89f114e8925380006abc9a4e1332decb5fa09b6bce2.

### Spike/checkpoint-only output experiment

Explicit opt-in fixed-weight output contract: all neural dynamics, recurrent delivery and per-step finite checks are unchanged; the analog time series is deliberately unreturned. Returns every boolean spike and fully validated canonical checkpoint. Compare matched full native analog path separately with exact spikes and final states at every chunk boundary and with dense streaming reference on every step. Must reject use of the full-trace entry point and invalid inputs. Full trace/default remain available; no speed or fidelity claim before actual benchmarks. Larger 512-step horizon and chunks256/512 bound memory with existing explicit preflight. Distinguish lightweight readout timings from full trace.


### Actual spike/checkpoint-only Metal readout (#419)

Actual MPS runner [51664030410](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51664030410), artifact 17800293400 SHA256 archive `fc6e15b8f0b33ec60fd0b9b636744a3f72e218edace2a05f270491d3e866c4bc`. Head `10200b98bb1a1faaaf59d77c245d8d57668428d6`, synthetic `cdb58183fbedff5646ee46f6f95f1293311e8b75`. [Full result](../evaluation/results/native_metal_spike_only_qc.json).

| neurons | activity | chunk | full analog steps/s | spike+checkpoint steps/s |
|---:|---|---:|---:|---:|
| 4096 | sparse | 256 | 8382.28 | 8484.44 |
| 4096 | sparse | 512 | 12431.75 | 9486.66 |
| 4096 | stress | 256 | 9877.31 | 9842.72 |
| 4096 | stress | 512 | 13334.43 | 11841.74 |
| 65536 | sparse | 256 | 1144.53 | 1136.98 |
| 65536 | sparse | 512 | 1369.15 | 1486.34 |
| 65536 | stress | 256 | 984.81 | 1087.41 |
| 65536 | stress | 512 | 1320.82 | 1435.26 |

All eight rows and five tests passed, no skips; reference analog errors zero, exact spike traces/final checkpoints and restored continuation. Threshold counts 1,820 and 29,126 exact. 65K at chunk512 spike+checkpoint 1486.34 sparse/1435.26 stress, full analog 1369.15/1320.82 (+8.56%/+8.66%). At 65K 512, analog output buffer removed 512 MiB (one 4-byte dummy), not total memory saved. Across 8 rows geo ratio 0.98477, 4/8 faster; this is not a general throughput win and no full trace equivalence claim for the different output contract. No default change. Prefer subsequent full-trace optimizations for speed.

### Inactive binary event load elision experiment

Native byte SELL visits incoming entries in the same target/delay order and uses the same active weight multiplication and accumulation. For an absent spike, skip only the weight read and exact zero add; finite nonnegative weights and the +0 group accumulator make this neutral in round-to-nearest, including signed zeros. Always execute group-to-seed addition, delay reconstruction, analog trace and validity. Precisely compare to original byte SELL, both low and high activity, 512 steps with matched 256/512 chunks. No sparse speed claim until actual tests; no default switch.


### Actual inactive-weight Metal candidate (#420)

Actual MPS run [51666692467](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51666692467), job159708778052, artifact17801646862 SHA256 `52ec779cfcf1dca80d428f03e2995e0825f433c11cc1382a7055abb6ee31fd9d` (archive). Head `3c30ac40c6a159ebcdb9b2bb6d05f933c5def4c4`, tested synthetic `d490b939470cb3a9348916dd46cacb7399524419`. [Raw MPS report](../evaluation/results/native_metal_skip_inactive_qc.json). Complete analog traces and unchanged fixed-FP32 simulation.

| neurons | activity | chunk | byte SELL steps/s | skip inactive steps/s |
|---:|---|---:|---:|---:|
| 4096 | sparse | 256 | 8333.83 | 7694.61 |
| 4096 | sparse | 512 | 17148.81 | 18555.32 |
| 4096 | stress | 256 | 7747.75 | 7092.58 |
| 4096 | stress | 512 | 12264.92 | 16171.38 |
| 65536 | sparse | 256 | 1193.93 | 1346.20 |
| 65536 | sparse | 512 | 1459.98 | 1720.98 |
| 65536 | stress | 256 | 1200.52 | 1239.94 |
| 65536 | stress | 512 | 1421.69 | 1599.55 |

All eight rows and three dedicated tests passed, no skips, threshold 1,820/29,126 identical spikes, all trace errors zero, checkpoint and restored continuation validated. Actual event fraction approximately 0.331% sparse, 11.133% stress. Geo 1.08083 (6/8 faster), 65K all four improved; chunk512 1720.98 sparse (+17.88%) and 1599.55 stress (+12.51%). 4K chunk512 sparse 18555.32, stress 16171.38, both chunk256 regress. No default promotion. Next native CUDA byte CSR/SELL skip-inactive candidate preserves the checked source bounds and per-step numerical predicates, with separate JIT build, matched 512-step full trace, 256/512 chunks, CPU precision tests and actual CUDA only on free hardware if available.

### CUDA native inactive-load validation environment

An initial free Tesla T4 run of `bbd901b35523c44f0fa7e8e464133d79b8c32552` stopped before benchmarking: all ten CUDA native test cases (including the previous int32 and byte paths) failed, and a direct runtime prerequisite check confirmed `ninja` was absent while `nvcc` and `g++` were present. This is not a performance measurement or evidence of numerical failure in the candidate. The runtime was released. For reproducible subsequent validation, install the free `ninja` package in the ephemeral runtime, then invoke `python -m evaluation.native_cuda_skip_runner --output artifacts/native-cuda-skip.json`. The runner checks the actual device and all compiler prerequisites, gates benchmarking on successful CUDA tests, captures both subprocess logs, and emits the original report SHA-256. No production default change.

### Actual CUDA inactive-load candidate (#421)

Free Tesla T4, PyTorch 2.14.1+cu130, actual corrected head `aa3f62bd91ce8fb465c0ad9a3cf38f475b93e9e5` tree `37a37220f60b956f71163a73a84109b8769d3f6e`. All 13 applicable tests passed, 10 CPU-only cases skipped, benchmark and runner exit 0. [Raw report](../evaluation/results/native_cuda_skip_inactive_qc.json), SHA256 `b347646fd71af300a643c881602c3a0f8846451272f69364bc307efcf4dce812`, 35,836 bytes. Retrieved from the saved notebook and verified against runtime's reported digest. GPU returned. No default promotion.

| neurons | activity | chunk | byte CSR | skip CSR | byte SELL | skip SELL |
|---:|---|---:|---:|---:|---:|---:|
| 4096 | sparse | 256 | 16228.53 | 16147.32 | 14923.90 | 12655.76 |
| 4096 | sparse | 512 | 19429.35 | 20760.14 | 18411.81 | 19761.97 |
| 4096 | stress | 256 | 17079.80 | 13899.16 | 11872.36 | 11653.37 |
| 4096 | stress | 512 | 15561.18 | 14308.96 | 14138.13 | 14218.49 |
| 65536 | sparse | 256 | 1224.40 | 1881.57 | 2081.53 | 2245.29 |
| 65536 | sparse | 512 | 1360.80 | 2338.51 | 3119.39 | 3803.64 |
| 65536 | stress | 256 | 1241.54 | 1649.01 | 2084.83 | 2180.01 |
| 65536 | stress | 512 | 1436.01 | 1836.69 | 2358.68 | 2501.26 |

Eight matched conditions, all native spike and analog errors zero, exact checkpoint, restored continuation for two chunks, threshold 1,820/29,126 same spikes. 65K chunk512 low activity 3803.64 steps/s (+21.94%) and stress 2501.26 (+6.04%). Thus the prior 5,000 target remains 1.31×/2.00× away. Fixed weights, full traces; not learning or cognition throughput. CSR geometric mean +17.24%, SELL +3.44%, with mixed 4K results; no default selection.

### Single-pass packed group traversal and longer chunks

Evaluate Metal first, using the existing validated skip-inactive layout and full analog traces. Iterate each packed incoming entry once, flushing the previous nonnegative group to the corresponding seed in original order and checking the active event at the unchanged emitted timestep. Hoist emitted base computation until the group changes. Empty incoming rows never flush. Use matched 1024-step horizons with 512 and 1024 chunk lengths, bounded dense reference, measured memory-headroom checks, no default selection until actual evidence. Preserve all failure and skipped-condition evidence.

### Actual Metal single-pass candidate (#422)

Actual MPS [run 51674395871](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51674395871), job159734355717, artifact17804535824 archive SHA256 `d3279b186cad3d1d5120110e7e6762cafa60747f1372266eb2ec74bdd92c1c`, head `635615594d633d7faee00a2190a8ed0186a8b3f7` tested synthetic `56c60c1d6e6a678cd6b7fedd0833717f6b65d37d`. [Raw report](../evaluation/results/native_metal_single_pass_qc.json), 4 actual tests passed. Full analog fixed-weight trace.

| neurons | activity | chunk | skip baseline steps/s | single-pass steps/s |
|---:|---|---:|---:|---:|
| 4096 | sparse | 512 | 17491.99 | 25223.02 |
| 4096 | sparse | 1024 | 20319.61 | 31892.32 |
| 4096 | stress | 512 | 15460.89 | 19944.10 |
| 4096 | stress | 1024 | 19872.53 | 26664.50 |
| 65536 | sparse | 512 | 1793.18 | 2327.93 |
| 65536 | stress | 512 | 1576.92 | 2008.34 |

All six measured conditions exact spike and analog errors zero, threshold 1,820/29,126 identical, checkpoint and restore validated where multi-chunk. Two 65K/1024 cases explicitly skipped for measured host memory headroom (2.32–2.37 GB vs 3.59 GB conservative estimate). Geomean 1.36530, all six faster. 65K512 sparse 2327.93 (+29.82%), stress 2008.34 (+27.36%); 4K1024 sparse 31892.32 (+56.95%) and stress 26664.50 (+34.18%). No default promotion. Port to CUDA with validation of packed group and source on every edge, exact seed addition, unchanged history and trace, 1024 horizon at 512/1024 chunks, independent reference and actual free T4 only.

### Actual CUDA single-pass real-time result (#423)

Free Tesla T4, PyTorch 2.14.1+cu130, exact head `50fab6dc92dc7e7c7be7e5d8366f05296a6fd6a0`, tree `6cc80b1e04912eba5a33844252d9c7a641c09b56`. 16 applicable tests passed, 12 CPU-only skipped, benchmark/runner exit 0. [Raw report](../evaluation/results/native_cuda_single_pass_qc.json), runtime SHA256 `78d2c2293770ac2759d14e540a35e0686836fa19f2d7849c9335c048a6fb126c`, 24,187 bytes verified against saved notebook. GPU returned.

| neurons | activity | chunk | skip SELL steps/s | single-pass SELL steps/s |
|---:|---|---:|---:|---:|
| 4096 | sparse | 512 | 14495.82 | 17248.72 |
| 4096 | sparse | 1024 | 17143.88 | 22297.12 |
| 4096 | stress | 512 | 19089.77 | 20577.54 |
| 4096 | stress | 1024 | 18475.11 | 23204.17 |
| 65536 | sparse | 512 | 2414.40 | 2725.66 |
| 65536 | sparse | 1024 | 4662.17 | 5950.14 |
| 65536 | stress | 512 | 3019.59 | 3800.75 |
| 65536 | stress | 1024 | 4188.29 | 5401.67 |

Eight of eight conditions improved, geomean 1.21978, no skips. Exact native spikes/analog, checkpoint and multi-chunk restore, threshold 1,820/29,126. At 65,536 neurons and 1,048,576 synapses, both 1024-chunk measured full-analog fixed-weight rates exceed the 5,000 steps/s real-time target: 5,950.14 (+27.63%, low activity) and 5,401.67 (+28.97%, stress), equivalent to 1.190× and 1.080× real-time at 0.2 ms per step. Single-neuron counts, learning, and general cognition are distinct. No production default promotion.

### CUDA scale and launch tuning

Compare unchanged native single-pass baseline (128 threads) against optional validated 64/128/256-thread launch sizes in one compiled CUDA variant. Keep exact arithmetic, source/shape bounds, and full trace/checkpoint outputs; one dense reference per condition, then exact tuned-versus-validated-native comparisons. Measure 65K, 131K, and 262K neurons (up to 4.19M edges), explicit construction/chunk memory headroom. Compare same size, horizon, and chunk only. No untested resource estimates as throughput; no production default change.


Initial free Tesla T4 trial, exact head `c9d459579f14c4ca90c2d5655e90f6c364e21364` / tree `2cdd44d716bd022e6ad8a56abac76194a9733745`: 18 native tests passed, 13 skipped in 516.06 s; the monolithic benchmark timed out after 1500 s without a completed report. No scaled throughput or capacity claim from this attempt; runtime returned. Preserved notebook cell 26 records the failure and tests. The follow-up runner requires one explicit size, activity, and chunk per invocation, atomically writes in-progress versus complete reports, refuses overwriting existing evidence, emits per-stage progress and prints partial evidence on a timeout. Each measured row still uses the same dense reference, exact native parity, full checkpoint/restore and three matched timing repeats; disjoint shards are not combined into same-run speed comparisons. No additional allocation for the original failed attempt.


### Actual CUDA scaled shard (#424)

Free Tesla T4, exact tested head `d7813913e7328f118c873cadef4284aee623808a`, tree `7168d4ce31db647c346056d2392974a9456a14c5`. 19 tests passed, 13 skipped, 499.85s; test and benchmark/runner exit 0. [Raw report](../evaluation/results/native_cuda_131k_sparse512_qc.json), SHA256 `22181df7007d88b380131fbced62b43be272c6595acb14be9877e053458bff62` (6315 bytes) verified against saved notebook; runtime returned.

131072 neurons / 2097152 edges, sparse activity, 512 steps and chunk512: original baseline 2402.72 steps/s (314.929M neuron-steps/s), tuned 64 2218.64, tuned128 2335.04, tuned256 2370.97. Baseline fastest; do not promote tuning. All 4 exact analog/spike and full checkpoints, threshold 58252 spikes each. Single chunk at this scale; separate small tests exercised restore. Other sizes/regimes not measured here. 48.1% of 5000 steps/s target for this synthetic fixed-weight circuit, not learning/cognition.

### CUDA packed private event history

Evaluate a separate CUDA variant using exact warp ballots (including padded tail lanes) to store 1-bit recurrence lookup, with the public byte spike trace unchanged. For 131072 neurons and 512 steps the private read footprint is 8 MiB instead of 64 MiB; the original byte output remains, so this adds 8 MiB storage rather than reducing total memory. No changes to floating-point arithmetic, delay order, graph, validation, or checkpoint. Preserve actual full traces and same workload/chunk comparisons; measure rather than assume speedup. New CUDA exact tail/empty/threshold/restore tests and one bounded actual free T4 shard, no default promotion.


### Actual CUDA private bitset (#425)

Free Tesla T4, exact head `490f65ef3c0be5ebbdeb7e09726e701ded2569b4`, tree `48f6dc05c9ecaff52b821bc96be79c2e46592d11`. 7 targeted tests passed, 6 skipped, 32 deselected, 218.11s; all runner exits zero. [Raw report](../evaluation/results/native_cuda_bits_131k_sparse512_qc.json), SHA256 `23bcd537f4486e6afb0a67d00f8f9aaaa370bc365a462566725063a8a8e3f8b9` (4566 bytes), saved notebook verified, GPU returned.

Same-run 131072 neurons / 2097152 edges, sparse horizon512 chunk512: 2179.94→2321.48 steps/s (+6.49%), all spikes and analog errors zero, full checkpoint, 58252 threshold spikes per variant. Actual small tail/empty tests verified restore. Private bitset adds 8 MiB while lowering recurrence lookup footprint from 64 MiB to 8 MiB. Prior independent-run 2402.72 remains the absolute maximum for 131K full analog; no default promotion.

### CUDA explicit spike/checkpoint readout

Port the previously verified Metal lightweight readout contract to the native bitpacked CUDA circuit. Retain every step's spike and exact complete canonical checkpoint, all FP32 integration, synaptic delivery, per-step validity checks, input/graph integrity, and restore. Only intermediate analog output writes and their allocation are omitted. At 131K chunk512, the analog buffer is 1 GiB → 4-byte dummy; public spikes and private bitset still allocated. Benchmark against identical bitpacked full-analog path and independently checked dense reference. No default change; separate throughput contract, not a faster full-trace claim or proof of cognition. 


### Actual CUDA lightweight readout (#426)

Free Tesla T4, exact head `bd4585f337031bbc05f0373be8c66348dd386266`, tree `5b041815a379b138f95b2a762c306ebc40559faf`. 5 selected tests passed, 4 skipped, 45 deselected, 209.01s. Runner/test/benchmark exit 0. [Raw report](../evaluation/results/native_cuda_spikes_131k_sparse512_qc.json), SHA256 `38184dfb313316e27b235872c9777d930e73f766c61eacdc54a392f3c4cd8129` (3525 bytes), verified saved notebook, GPU returned.

131K neurons / 2.097M synapses, sparse horizon512 chunk512: full analog 2396.01 vs spike/checkpoint 2373.14 steps/s (-0.95% same-run). Analog output allocation 1 GiB→4B dummy, all spikes/final canonical checkpoint exact, dense full analog errors zero, threshold 58252. Small tail/empty/restore/invalid tests passed. No claim of faster full circuit; memory saving can support scaling. No default change.

### CUDA degree-balanced local SELL rows

Sort target rows stably by in-degree within 256-neuron windows, preserving per-target stable group/edge order and canonical source IDs. Both forward/inverse mapping checks in kernels, canonical trace/state/checkpoint output and fail-closed validity. Candidate keeps byte history, separate from warp bitset (which assumes canonical lane groups), adds mapping arrays and initialized invalid-output sentinels. Compare actual padding and throughput versus exact native single-pass byte baseline on identical full analog 131K sparse workload. No default promotion; no speed estimate from padding. 


### Actual CUDA degree-balanced rows (#427)

Free Tesla T4, exact head `d82fc04a5e940ed6bb86d71a25f2bbff1998d07c`, tree `3af12c78348ae9663912a751fc576fc3b8dc3c76`. 9 selected tests passed, 4 skipped, 54 deselected, 211.86s. All exits 0, [raw report](../evaluation/results/native_cuda_degree_131k_sparse512_qc.json) SHA256 `f358c7e6a2d77c9d22e18a9a49a93aeba3650d57ab474b46920da60affd25dea` (4574 bytes), independently verified saved notebook, GPU returned.

131K / 2.097M edges, sparse horizon/chunk512: 1546.14→1488.45 steps/s (-3.73% same-run); SELL slots 3,257,856→2,289,536 (-29.72%) plus 1MiB mapping. Exact analog/spikes and native checkpoints, both threshold counts 58,252 exact, small restored continuation and corrupted mapping rejection passed. No speed gain; do not promote. Historical 2402.72 steps/s remains the 131K peak.

### Native CUDA local learning (candidate)

Fixed-weight throughput reached the 65K real-time target, but complete learning
remains a different and much slower workload. Fuse arrival history lookup,
per-edge decay, local delta, signed eligibility and pre-budget weight update
in native FP32 CUDA, retaining old-ring read before emitted write, original
ordered edge IDs and emission-time weights, no FMA or FTZ. Preserve delta
and pre-clipping finite-change checks and the original per-target budget
reduction, state/graph/checkpoint validation, inhibitory weights, and native
checkpoint schema. The candidate is opt-in, with no production default change.
Check direct signed-bit parity on pair and reward, mixed batch, empty graph,
zero reward, overflow, full competitive circuit, restore and private delay
corruption. Compare complete 65K/1.05M competitive stress, 32 steps, chunk16,
signed/zero modulation, same-run compiled_precise dynamics and compiled_group
projection with compiled_validated baseline versus native local fusion.
Actual compiler invocation and no warm recompile, full trace and restored
checkpoint acceptance, three counterbalanced samples. No fixed-weight or
cognition claim.


### Actual native CUDA local learning (#428)

Free Tesla T4, exact head `08589f396e6f93bb7fa7202655c806c2df4a3069`, tree `736efa44dba9dcc867dc1c605fb6a4d52048d9db`. All nine targeted tests passed (118.68s), tests/benchmark/runner exit0; [raw report](../evaluation/results/native_cuda_learning_65k_stress32_qc.json) SHA256 `8c4e5942900621fb147905d52709598bc6aa622ec700e0af5e5db40090802074` (5344 bytes), independently verified notebook and returned GPU.

65K / 1.05M edges, competitive stress horizon32 chunk16. Compiled159.30→native155.08 steps/s (-2.65%). Both full trace/reference checkpoint and restored continuation passed, zero spike mismatches (240299 spikes), 839325 changed weights, native maximum voltage error 1.1444e-5mV, exc current 1.2207e-4 pA. Four nonzero, two negative modulation steps; compiler counts unchanged during warm samples, 128 native calls. Small exact signed-bit, mixed batch, empty, restore and invalid/overflow gates passed. No speed gain/default change; full learning is distinct from fixed-only 5950 steps/s.

### Native dynamic emission-time projection (candidate)

Do not use static-weight arrival-time lookup for mutable learning weights:
the original rule captures weights at emission. Create target-owned SELL-C32
rows with exact canonical edge IDs, stable order within delay/polarity, and
explicit globally-present groups. One CUDA kernel adds freshly summed
group events to original delayed queues, using the current learned weight
at emission and retaining +0 additions to targets without local edges in
present groups. Full original multiplication (including signed-zero and
nonfinite behavior), no FMA/FTZ; bound checks, immutable derived-layout
guard and per-step validity folded into the existing transaction; no default
or checkpoint/guard changes. Verify mapping, old queue signed zero, multiple
emissions with changed weights, batch and empty graph, full local learning
and restored boundary, bad map rejection with unchanged input state.
Compare 65K/1.05M competitive stress horizon32 chunk16, same
compiled_precise dynamics and compiled_validated learner on both paths,
compiled_group projection vs native emission projection. Require actual
compiler invocation and native 128 calls, unchanged warm compilation,
independent full reference/checkpoint parity and three counterbalanced
samples. No inference from fixed-weight results.


### Actual native dynamic projection (#429)

Free Tesla T4, head `1332bbe33df764ce1ea2eb41a212cb97bfa890d0`, tree `ba5ce022f940b07752d9ea85f4b37bf75df5577b`. All 8 tests passed, no skips, 115.16s; runner/test/benchmark exit0. [Raw report](../evaluation/results/native_cuda_projection_65k_stress32_qc.json) SHA256 `782d0bd118957443a6e4f21efedfb3e3fd9e418e789a63cd65278f87ba9ff0b4` (5569 bytes), saved and independently verified, GPU returned. 65K/1.05M competitive stress horizon32/chunk16: compiled151.71→native149.30 steps/s (-1.59%). Both checkpoint/restore passed, zero spike mismatch (240299), 839325 changed weights, identical max reference trace errors. Actual compiler branches, 128 native calls, no warm recompile. No speed gain or default promotion.

### Native complete learning chunk (candidate)

Individual native learning and projection replacements did not materially
improve full recurrent speed (#428/#429). Integrate the verified FP32 AdEx
arithmetic, emission-time delayed queue update, arrival-timed local rule,
post/history advance and per-target competition into ordered native CUDA
kernel launches inside a single host call per complete chunk. Batch-one
only, no state-cap or checkpoint-format changes. Mutable state is privately
copied; original pending weights captured at emission and history read
before update. Stable budget CSR in original target-edge order, finite
pre-budget and post-budget sums, finite pre-clipping delta/change,
individual weight/inhibited eligibility/trace validity and full
intermediate neural/current/queue checks, cumulative device validity and
outer native checkpoint validation; no validation suppression. FP32
no FMA/FTZ, explicit layout/index and launch bounds. Candidate only:
test pair, signed reward, competitive, empty, near-threshold, split/restore,
corrupt index, overflow and invalid-batch gates. Compare actual 65K/1.05M
competitive stress horizon32 chunk16 against prior compiled_precise,
compiled_group, compiled_validated baseline with complete independent
reference/restore/threshold, native chunk/step counters, three matched
samples, no warm recompile, no fixed-weight or cognition claim.


### Actual native complete learning chunk (#430)

Free Tesla T4, head `70d689db046ba326fd2ddfc536ab1b0e7b6c4907`, tree `7a4e98b666d1f6f28d69479c854f465e0eb12746`. All12 tests passed (107.55s), no skip, all exits0. [Raw report](../evaluation/results/native_cuda_chunk_65k_stress32_qc.json) SHA256 `0d3f39a9e746a5d60dc415d55e8fe2f10d1bebf7180772233ab9808a842fd03e` (5541 bytes), independently saved notebook verified, GPU returned.

65K/1.05M competitive stress horizon32 chunk16, median compiled96.413→native171.277 steps/s (1.7765x same-run), paired ratios 1.045, 1.777, 1.057. All three pairs favor native, but baseline timing variability substantial; do not claim stable 77% gain or absolute historical best. Complete reference checkpoint/restore passed, zero spike mismatch (240299), 839325 changed weights. Native max voltage/adaptation/inhibitory current error zero, excitatory current1.8311e-4pA. Threshold29126 spikes exact, zero voltage error, checkpoint passed. 128 actual native steps in 8 warm/measured chunks, one native host call per chunk (66 launches in the final16-step chunk), all baseline compiler branches invoked, no warm recompilation. No default change.

### Native learning scale and inactive-projection ablation (candidate)

Reproduce and expand the full native approach to 65K and 131K circuits,
128-step competitive stress horizon, chunks16 and64. Preserve the original
10M learner state cap, with actual host/VRAM preflight including staging and
layout estimates; unmeasured rows explicitly skipped. Compare compiled
baseline, native full chunk unchanged, and opt-in native skip of inactive
projection weight loads. Edge mapping/bounds remain checked; initial
checkpoint and every changed weight are checked, cumulative invalid flag
never clears, zero reward inherits checked unchanged weights. For valid
nonnegative finite weights, an inactive product is signed zero and addition
to the fresh positive-zero/nonnegative group sum is unchanged. No validity
check is removed and invalid prior state must reject the transaction.
Run old and new native paths on pair/reward/competitive, empty, signed-zero
and all-inactive, threshold, corruption/overflow and restored boundaries;
compare actual full checkpoint/reference and restored continuation on each
measured row, both 65K and 131K threshold parity. Five counterbalanced
timings per path, retain individual paired ratios and medians to expose
runner variability; no default promotion until replicated sustained gain.


### Native CUDA learning scale: three completed conditions; fourth isolated after timeout

Actual free Tesla T4, exact candidate commit `58d7ded610592640f40fa59c03e8f8fbae70a2bb`: all 27 selected tests passed (218.40 s, zero skips), full competitive FP32 horizon 128. The matrix runner hit its 1500 s benchmark timeout while validating the final 131,072 / chunk64 active candidate. Three completed rows are preserved verbatim in `evaluation/results/native_cuda_learning_scale_128_partial_qc.json` (SHA-256 `03b2b35b637ce6853a5456cb555f8e8a36743bd0bbbaec4dfa66dbbb045c6e5e`, 23,178 bytes; recovered from a separate saved notebook copy). The report's status remains in_progress and is not a complete matrix pass.

| Neurons | Chunk | Compiled steps/s | Native steps/s | Active steps/s | Active / compiled (paired median) | Faster paired runs |
|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 16 | 133.04 | 141.14 | 147.73 | 1.1099 | 5/5 |
| 65,536 | 64 | 355.49 | 436.12 | 507.91 | 1.4288 | 5/5 |
| 131,072 | 16 | 70.32 | 68.90 | 74.56 | 1.0603 | 5/5 |

All completed rows have exact spike counts and zero mismatches in all three methods, full checkpoint and restored continuation passed, positive changed weights, correct native counters, no warm compile. Both sizes passed threshold parity for native and active. Single-condition runner selection now allows the missing 131K/chunk64 test to be independently completed without rerunning finished rows. No execution kernel, validity tolerance, learning rule, trace, repetition or state cap changed; no default promotion. Absolute timings across chunk sizes are not paired speedup measurements.


### Completed 131K learning scale shard (PR #431)

Corrected selection-only head `a7b4bffbeb89a15652ebd521b7e8ffbbff6a5db8`: actual Tesla T4 30 tests passed, 221.40 s, zero skips. Remaining 131,072-neuron / 2,097,152-edge competitive stress horizon128/chunk64: compiled **240.082 steps/s**, native 195.273, active 239.538. Active is +22.67% vs native (5/5 paired), but −0.23% against compiled by median throughput (3/5 pairs, paired median 1.0071). 1,878,699 spikes exactly match, 1,678,500 changed edges, both threshold paths exact 58,252 spikes and zero voltage difference, full checkpoint/restore and compiler/call-count validation passed. All four planned conditions now have validated evidence across two runs, not one uninterrupted matrix. Raw `evaluation/results/native_cuda_learning_scale_131k64_qc.json` SHA-256 `680dade21ac367a68bad6a97db2eb0480759cf9160999d6b98b0f8a81e73505f` (8670 bytes). No default promotion.

### Compact canonical index load experiment (opt-in)

The native FP32 learning edge update currently reads three int64 index arrays; a checked int32 private representation halves the logical index load footprint from 24 to 12 bytes per edge per step. The original graph and checkpoints are unchanged; all shape, range, guard, intermediate, cumulative validity and restore checks remain. This is not a claim of whole-model memory reduction: private copies and guards have construction/storage cost. The original unmodified default remains. Compare compiled, active (int64), and compact active (int32) in a single bounded 131K/chunk64 horizon128 run with five counterbalanced samples and full reference/restore/threshold validation. Actual benchmark pending.


Actual free T4 result for compact index ablation (#432 exact HEAD 449d9e412c7ba2960f0b2b9bd178892a02109919): 43 tests passed in 310.02s, no skips. 131K full competitive learning horizon128 chunk64 compiled239.139, active234.945, compact246.861 steps/s. Compact +5.07% median vs active, paired median +5.21%, 4/5 faster; +3.23% median vs compiled but paired median +0.12%, 3/5 faster; substantial variability. Index read footprint halved 50,331,648 to 25,165,824 bytes, guard25,165,824 bytes additional; canonical graph retained exactly. All 3 paths spike mismatches0/1,878,699 spikes, full checkpoints/restored continuation passed, changed edges1,678,500, both thresholds58,252 spikes with 0 voltage error. Raw `evaluation/results/native_cuda_learning_compact_131k64_qc.json` SHA256 `3dfb474cb349d8cfde993bf39e281b06650c7d5adc65ee314dfeb2e62be0a136` (9013 bytes). Opt-in, no robust gain over compiled.

### Longer recurrent-learning chunks

A separate matched 65,536-neuron full competitive learning horizon256 experiment compares compiled128, active64 and active128 using the same drive/reward, five counterbalanced repetitions, checked host and VRAM headroom, independent full checkpoint and restored continuation for every path (at least two chunks). No native kernel, FP32 arithmetic, validity predicate or default has changed. This isolates chunk length without confusing different horizons. Record all actual speed, parity, compiler and host-dispatch counters. Actual free T4 result pending.


Actual free Tesla T4 result (#433 exact HEAD `1029ae465f04a7c24bbc54bef67a0215d3cf8866`): 6 targeted CUDA tests passed (136.65s, no skips); same 65,536 neurons/1,048,576 edges, FP32 competitive stress horizon256. Compiled128 499.653, active64 494.347, active128 736.160 steps/s (48.245M neuron-steps/s). Paired median +48.51% vs active64, +46.53% vs compiled128, five of five faster vs both. All three independent full checkpoints and restored continuation passed; each 1,878,699 spikes, zero disagreement, 839,325 changed edges. Native thresholds each 29,126 exact spikes and zero voltage error; same native kernel, warm compiler unchanged, 24 versus 12 native calls for 1536 steps. Raw `evaluation/results/native_cuda_learning_long_65k256_qc.json` SHA256 `2465966ddeab179e1c1e5c7f8de9cf94824b0eb96bc553e15e2f0436fc073baf` (7001 bytes), independently verified. Opt-in, single hardware run, not cognition or biological fidelity.

### Extended 512-step learning chunk experiment

Preserve the existing 256-step experiment as the default. Explicit `--steps 512` compares matched compiled256, active128, and active256 on the same deterministic drive and signed reward. Both native variants use the identical existing active kernel; all full analog and checkpoint/reference/restore validation retained. Preflight guards include larger trace sizes and unchanged 10M learning state cap. Five paired timings, at least two chunks per method. Actual free CUDA result pending. Defaults and kernels unchanged.


Actual free Tesla T4 #434 exact HEAD `8b87ab0ad5e96e9a09eb60f4d9cd55ca2d9a73a8`: six extended CUDA tests passed in 146.69s (six previous tests deselected, no skips), same 65,536 neurons/1,048,576 edges full FP32 competitive stress horizon512. Compiled256 602.625; active128 725.024; active256 **970.107 steps/s** (63.577M neuron-steps/s). Paired median +34.23% vs active128 and +62.46% vs compiled256, 5/5 faster vs both; identical native module, same warm compilation counters, 24 vs 12 native calls over 3072 steps. All three full checkpoint/reference/restore paths passed, 3,735,552 spikes, zero mismatches, 839,325 changed edges. Native threshold each 29,126 spikes with zero voltage error. Signed reward 64/32. Raw `evaluation/results/native_cuda_learning_extended_65k512_qc.json` SHA256 `3015a01423a845be5e31693aee3193e717eb39ebc155b8ad6a1dad0e768ff152` (7009 bytes), independently verified. No runtime default change or cognition claim.

### 1024-step matched extension

Explicit `--steps 1024` extends the same harness: compiled512, active256, active512, identical deterministic stress drive and competitive reward, same existing native module, all analog/reference/restore predicates unchanged. Previous 256 and 512 experiments remain selectable. Conservative memory and state guard, five matched samples, at least two chunks. Actual T4 gate pending.


Actual free Tesla T4 #435 exact HEAD `56365358593e03d16855055e5b56f4aa6d77d8c7`: six targeted CUDA tests passed (157.58s, twelve prior deselected, no skips). 65,536 neurons/1,048,576 edges, FP32 competitive stress horizon1024. Compiled512 611.652, active256 906.264, active512 **1062.686 steps/s** (69.644M neuron-steps/s). Paired median +18.46% vs active256, +71.01% vs compiled512, both 5/5 faster. All three full reference/checkpoint/restore passed, 7,471,104 spikes each, zero mismatch, 839,325 changed edges; thresholds each 29,126 exact spikes and zero voltage error. Active module identical, 24 vs12 native calls across 6144 steps, unchanged compiler counts. Raw `evaluation/results/native_cuda_learning_long_65k1024_qc.json` SHA256 `cbe71f3821a4cf69984b62ac26a9fe6f6e10dd3409045b6cc47d5b8ab81bcff0` (7002 bytes), independently verified. This is a tested throughput milestone, not cognition or general biological fidelity.

### 131K longer learning chunk scale validation

Explicit `--neurons 131072 --steps 512` uses the same bounded harness and native module with 2,097,152 edges. Compare compiled256, active128 and active256 over one common signed-reward workload. Maintain full analog/reference/checkpoint/restore parity, no tolerance or 10M state guard relaxation, conservative memory preflight and five paired timings. Previous 65K configurations remain selectable. Actual free T4 result pending.


Actual free Tesla T4 #436 exact HEAD `08961d2bfe86da730ebed0f62b72f5bb0c48be2f` six targeted CUDA tests passed in 153.61s (18 prior deselected, zero skip). 131,072 neurons/2,097,152 edges, full competitive FP32 stress horizon512: compiled256 **428.334**, active128 **321.179**, active256 **433.358 steps/s** (56.801M neuron-steps/s). Paired median +31.48% vs active128 (5/5 faster), +1.32% vs compiled256 (3/5 faster); not robustly superior to compiled. Median throughput ratios 1.3493 and 1.0117. All three full reference/checkpoint/restored continuation passed with 7,471,104 spikes each, no mismatch and 1,678,500 changed edges; native thresholds 58,252 spikes exact, zero voltage error. Same kernel, 24 vs12 calls per 3072 measured/warm steps and unchanged compiler counters. Raw `evaluation/results/native_cuda_learning_large_131k512_qc.json` SHA256 `15fde208cdbb70e548ed474b28ff70dda92aa2454cfe62525bea376f560ddff2` (7006 bytes) independently verified. No default promoted or cognition claim.

### 131K horizon 1024 final chunk-length extension

Explicit `--neurons 131072 --steps 1024` compares compiled512, active256, active512 with signed reward and the same native module. Full independent reference, analog traces and checkpoint/restoration retained. Larger conservative memory estimate before execution, unchanged 10M state cap. Prior 65K/131K experiments remain selectable. Five matched samples. If gain stalls, prioritize memory traffic and kernel engineering rather than indefinitely extending horizon. Actual free CUDA gate pending.

The 131K/1024 candidate is now isolated in `evaluation.native_cuda_learning_131k1024_runner` (with its matching additive plan, benchmark and tests). The previously measured and pinned long-chunk implementation, test module and original native kernel remain unchanged. The archived 512-step evidence is historical; it does not qualify the new checkout or the 1024-step candidate. Only the existing external actual-GPU protocol can qualify the new candidate.
