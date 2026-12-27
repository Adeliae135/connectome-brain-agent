# Stable active-row mask compaction (isolated CPU experiment)

## Scope and motivation

No quiet-span replay, time skipping, new neuron/learning formula,
Metal shader variant, CUDA variant, default or automatic dispatch
threshold. This candidate concerns only row selection for the
existing eager prepared fixed/competitive **full recurrent circuit**,
with the original complete analog output and checkpoint contract.

Exact source baseline #552 main
`a815f95eea764206be98bd0edefc26538930a90c`:

- `core/execution/prepared_heterogeneous_circuit.py` blob
  `8445756e0846bda7d20be29759bc52af1ca4f2ed`,
  `_project_fused_active` and `_active_group_rows`.
- `evaluation/heterogeneous_circuit_benchmark.py` blob
  `13702ea72861458b448cb37d8a41f476b9314a1e`; actual
  benchmark topology uses randomly ordered original pre/post rows.
- `evaluation/fused_active_projection_benchmark.py` blob
  `94883ddf5702c17d7683a2f129dff5ace3b085ca`.
- Existing #400 actual CPU/MPS matched whole-circuit reports,
  `fused_active_cpu_qc.json` blob `ba8226cd17cf8c0f7a7614f128df6b481cda33de`
  and `fused_active_mps_qc.json` blob `643dbb8efa1d65e9bf7cb48008e91b6833854fba`.
  At 65K / 1.05M, measured sparse outgoing event fraction 0.003719,
  stress 0.125. CPU global active/dense ratio varies by case;
  MPS is mixed. Neither report independently attributes time to sort.
- Existing actual T4 native learning stage profiler #520,
  `native_cuda_stage_65k_qc.json` blob `0028b03827278bec68fe672d80500634b1c1d4ce`;
  65K competitive native interval emission/projection ~34.4%,
  edge update ~35.4%, budget ~24.7%. This shows projection can be a
  material stage on a distinct **native CUDA** backend, not the
  CPU prepared selection profile and not a Metal stage estimate.

Current global outgoing CSR expands the active source row ranges,
materializes one host total, repeat-interleaves owners, computes
offsets, gathers canonical edge IDs, then sorts the selected IDs
to retain original summation order. This makes sense at very low
activity, when scanning the whole edge array would waste work.
For moderate/high activity on arbitrary canonical row order, a
one-byte active mask gathered in that order followed by **1D
nonzero compaction** yields the same ascending active rows without
source CSR expansion or sort. It does visit every edge's boolean
activity (not every inactive weight). This is distinct from previous
packed index or fused outgoing layout, Metal SELL group flag,
register-bin, conditional store and inactive-weight variants.
No order assumption about source-major graph; no graph reorder.

## Frozen host-only protocol and observed result

Predeclared before timing in the independent local protocol:
N256/E4096 and N1024/E16384 random original edge arrays, degree
mean 16, deterministic 16 emitted masks at target active source
fractions .0037/.125/.5, seed 20261227 + N for topology and
heterogeneous nonnegative including ±0 weights, independent mask
seed 20261227 + 3*N + round(100000*fraction). No actual learned
or spiking model state substituted. The host proxy uses NumPy
expression-order equivalents, not PyTorch; both algorithms select
the same ascending original edge rows and perform identical fresh
FP32 group sums via ordered indexed additions, then identical
separate chronological group-to-pending-ring additions. Dynamic
emission-time weights are supplied explicitly in the fixture,
not inferred by a learner. Equal 16-step sweeps, 4 sweeps per
sample, one warm pair and five counterbalanced alternating pairs;
exact output checks outside timing. Primary gate fixed in advance:
N1024/E16384 / target .125, BOTH selection and full ordered host
projection must attain ratio of medians and paired median >=1.05
and >=4/5 wins. Other rows diagnostic without post-result tuning.

Executed three NumPy tests (160 randomized graph cases ×5 projection
steps, independent canonical-row/dense-stage oracle and exact
signed-zero/missing-group/duplicate/empty cases). All passed and
all six matched timing rows preserved. The exact raw timings and
graph/activity/weights hashes are in
`benchmarks/results/active_mask_compaction_host_cpu.json`.

| Edge slots / target activity | Observed edge fraction | Selection CSR → mask median ms (ratio, wins) | Full host projection CSR → mask median ms (ratio, wins) |
|---|---:|---:|---:|
| 4,096 / 0.0037 | 0.004120 | 0.734 → 0.581 (1.263×, 4/5) | 2.705 → 1.570 (1.723×, 4/5) |
| 4,096 / 0.125 | 0.125305 | 1.202 → 0.980 (1.226×, 3/5) | 4.816 → 2.931 (1.643×, 4/5) |
| 4,096 / 0.5 | 0.499512 | 3.147 → 0.752 (4.187×, 5/5) | 3.369 → 2.276 (1.480×, 4/5) |
| 16,384 / 0.0037 | 0.003971 | 0.867 → 2.698 (0.321×, 1/5) | 3.170 → 3.934 (0.806×, 0/5) |
| 16,384 / 0.125 | 0.124729 | 2.786 → 2.430 (1.146×, 4/5) | 6.216 → 3.028 (2.053×, 4/5) |
| 16,384 / 0.5 | 0.499607 | 8.001 → 2.005 (3.990×, 5/5) | 11.297 → 4.242 (2.663×, 5/5) |

The primary host plausibility gate passed both parts: selection 1.1465× (paired median 1.1644, 4/5), full host stage 2.0530× (paired median 2.4648, 4/5). Timing variability is visible in raw pairs. **Do not infer actual Torch CPU or MPS speed from these host proxy ratios.** The 16,384-edge low-activity selection regressed to 0.3214× and full host stage to 0.8058× (0/5 faster pairs for stage). The 4,096-edge .125 selection did not meet the 4/5 consistency gate. All negative evidence stays; no heuristic workload switch, threshold tuning or default.

## Isolated actual CPU candidate

Two explicit opt-in subclasses keep the original prepared fixed and learning classes, eager dynamics, eager original learner, original reference validation mode, skip-zero-reward inherited unchanged and global active projection configuration. No learning/competition/trace arithmetic or scheduler is rewritten; only the override of the one existing projection method changes selection to `emitted_row.index_select(0, graph.pre_indices).nonzero().flatten()` on the controlled CPU path. Original 1D canonical order, active weight reads, fresh flat group sums, chronological delay/polarity ring updates and globally present group +0 flushes remain exact. No weights or timestamps stored from earlier steps, no omission of inactive learner updates, no arithmetic delta. Every original static graph/state/input/trace/learner/restore gate remains. The candidate additionally checks the privately owned fused map/group partition against exact canonical graph construction and retains an explicit independent map guard checked at each original static boundary; private graph/layout mutation rejects. It retains original CSR metadata, adds 8*E guard bytes and scans E boolean activity slots per batch; no whole-model memory savings claim. Bounded CPU only, <=1,048,576 edges and <=65,536 neurons, original pending/learner caps unchanged. CPU float32/64 only; no fallback to CPU for an accelerator request. No subclass default/automatic decision.

The 29 exact raw runtime source pins (21 original core/legacy bindings plus 8 prepared/compiled core and alias files) are checked in the candidate constructor. The local attribute proposal based on exact #552 attrs appends only the missing eight source pins plus byte preservation for the new producer/host scripts and raw host evidence. Do not overwrite more recent attributes.

## Mandatory actual CPU qualification, not executed locally

Small actual Torch test file checks arbitrary canonical duplicates/batches with signed-zero weights/pending slots/global-missing group, exact direct comparison with original active and dense projection, fixed + competitive actual full recurrent FP32/FP64 mixed-batch trace/checkpoint/restore against the independent chronological reference, nonvacuous actual E/I and changed stress weights, delayed E/I pulse delivery across the actual BrainStateManager disk restore, empty graph, corrupt derived mapping and original graph mutation refusal. No missing-Torch skip. All source files compile locally and the three NumPy host tests pass; actual local Torch is absent, so no actual test, profile or engine timing has been executed locally.

A separate bounded actual CPU screen is also predeclared: N1024/E16384, batch one FP32, 16 steps in exactly two chunks of 8, fixed and competitive each with sparse/stress stimulation using the existing learning workload construction/seed, actual edge fraction/weight state observed, five equal warm paired timings counterbalanced AB/BA. Compare unchanged prepared global active vs isolated mask subclass, complete in-memory actual reference-equivalent circuit calls including state/trace, new map guard, all original validity, learning if applicable and event delivery; constructor time reported separately. Independent chronological dense reference, original/candidate bitwise full state/trace and real disk checkpoint restore before any timing (restore not timed on either path). Actual stress competitive requires nonzero changed weights; activity must be nonvacuous. Sparse learning change counts reported, not overclaimed. Failed and partial pair data remain explicit. Separate one actual CPU operator profile on fixed stress compares sort/expansion/scalar/select/reduction calls and self times outside paired wall timing; verifies original sort calls and no candidate sort. It is not a GPU profile.

Actual timing criterion is again both median ratios >=1.05 and >=4/5 faster pairs per case, primary stress fixed and competitive reported separately; no mixing with sparse or host timings, no performance default. Soft 22-second screen deadline stops adding cases/pairs; one bounded operation may finish. A budget-incomplete or correctness-failed screen cannot qualify. Ordinary small pytest gate may emit actual case/summary receipts using capture disabled, no new workflow/hardware. If timing is materially negative or incomplete, retain the outcome without an opportunistic rerun. No claim of model speed beyond exact measured host/actual CPU workload.

    python -m unittest discover -s tests -p test_active_mask_compaction_host.py -v
    python -m pytest -q tests/test_active_mask_compaction_actual_cpu.py
    python -m scripts.active_mask_compaction_actual_cpu --output local-actual-cpu.json
