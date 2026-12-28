# Compact CPU retained-storage screen: actual run 225

**Status:** one completed, small, independent matched screen of the two
opt-in CPU memory experiments. The numerical gates and the measured
retained-storage differences passed. Timing is mixed/near-flat for the
group-copy path and slightly worse for the compact endpoint-guard path.
Do not interpret this as default-promotion evidence, as an additive
optimization, or as a result for large circuits.

## Historical source, run and scope

The [frozen measurement protocol](COMPACT_CPU_STORAGE_MEASUREMENT.md)
was merged in #590. The manual public-standard CPU route was added
separately. Actual [GitHub Actions run 225](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52381068572),
workflow_dispatch on main, attempt 1, completed successfully on
2026-12-28. The original repository-module job was skipped; actual
screen job [162021480571](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52381068572/job/162021480571)
succeeded. Workflow commit `29b90ff23591d304e9fb92ca3fcfa9619a9fc227`,
workflow Git blob `ac3964ab59fe26482b88ee6789e2c77eac882cfa`.
Reviewed measurement checkout `f3be3255ca226292880d81f9d44a09de18045c69`,
tree `12b77af7a4290c634683e837492d86cbd81278a3`; original source base
`2a043b0dfacc6fdaedbf4d11f4bf13fd9993fa38`, tree
`5275b2bb8c0910653ecee6d274f54fb69ef3a895`. The exact raw result
contains all 51 historical source blob IDs, verified against the
pinned runner source. The historical pins are not a claim about a
future checkout's source.

Standard public Ubuntu runner (`ubuntu-latest` workflow label),
Linux x86_64, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.6.0,
FP32, one intraop thread and two interop threads. The CPU model
was not identified by the receipt. No GPU was requested. The screen
job uploaded no Actions artifact (run artifact listing returned 0);
the bounded result was captured from logs. This is a standard public
CPU route, not a billing statement or provider-signed attestation.

Synthetic competitive-learning workload, 128 or 1,024 neurons,
16 edges/neuron (2,048 or 16,384 edges), batch one, 0.2 ms outer
steps and two substeps. The exact original 8-step prefix checkpoint
is shared within a workload. Measure the following 16 steps in two
8-step chunks. For each separate mode/size/stimulus row, two discarded
warmups and six alternating AB/BA pairs. All 2656 bounded simulated
outer steps including reference and validation ran under the original
180-second internal and 240-second external command caps. Total
48 retained pairs (96 timed durations); no sample selection, pooling
of medians or significance claim. No repeated screen.

## Actual retained backing storage

Each candidate is compared only to its own unchanged prepared mode:
#587 active_csr private group copies and #588 fused_active_csr_i32
private endpoint guards. The four categories are retained private
group/outgoing projection, private global projection arrays,
graph-guard/sign copies and the owned canonical graph arrays.
All other measured categories are invariant within a comparison.

| Neurons | Edges | Own prepared mode | Target category before → after bytes | Four-category subtotal before → after bytes | Actual bytes removed | Subtotal reduction |
|---:|---:|---|---:|---:|---:|---:|
| 128 | 2,048 | active_csr | 81,984 → 57,408 | 170,048 → 145,472 | 24,576 | 14.45% |
| 128 | 2,048 | fused_active_csr_i32 | 45,056 → 28,672 | 104,964 → 88,580 | 16,384 | 15.61% |
| 1,024 | 16,384 | active_csr | 655,424 → 458,816 | 1,359,936 → 1,163,328 | 196,608 | 14.46% |
| 1,024 | 16,384 | fused_active_csr_i32 | 360,448 → 229,376 | 839,684 → 708,612 | 131,072 | 15.61% |

Both stimuli gave identical retained storage at a fixed size/mode.
The target group category falls by approximately 30% (12 B/edge)
and the endpoint-guard category by 36.36% (8 B/edge), not the same
percentages as the four-category subtotal. The 1,024-neuron removals
are **192 KiB** and **128 KiB**, respectively, in two separate modes.
The canonical graph is unchanged (21 B/edge) in every pair.
The unchanged original construction first creates full copies;
the smaller retained category is not a measured construction/peak
reduction, whole-model RAM, allocator RSS, returned allocator pages,
physical traffic or SSD requirement. Learned state, caches, traces,
OS and Python overhead are not included. Do not add the two savings
or extrapolate to a 64 GB circuit, whole-brain or LLM scale.

## Actual small CPU elapsed distribution

Times include both original full public learning-chunk calls, graph
checks, state continuation and trace construction. Prefix, preparation,
initial checkpoint decoding, receipt serialization and post-timer exact
checkpoint comparisons are excluded. Throughput is outer steps/s from
each arm's median elapsed duration. The separate paired median ratio
is median(baseline time / candidate time), not the ratio of aggregate
medians. A ratio above 1 favors the candidate. Raw duration lists,
median/min/max/MAD, exact paired ratios and prep samples are archived.

| Neurons | Stimulus | Own mode | Baseline median steps/s | Candidate median steps/s | Paired median ratio | Candidate wins (of 6) |
|---:|---|---|---:|---:|---:|---:|
| 128 | stress | active_csr | 1877.25 | 1884.95 | 1.008415 | 4 |
| 128 | stress | fused_active_csr_i32 | 2249.74 | 2205.32 | 0.982120 | 0 |
| 128 | sparse | active_csr | 2086.42 | 2067.30 | 0.989062 | 1 |
| 128 | sparse | fused_active_csr_i32 | 2310.33 | 2269.46 | 0.983857 | 1 |
| 1,024 | stress | active_csr | 742.73 | 741.70 | 1.000145 | 3 |
| 1,024 | stress | fused_active_csr_i32 | 786.61 | 779.65 | 0.988692 | 0 |
| 1,024 | sparse | active_csr | 803.83 | 802.65 | 0.996551 | 2 |
| 1,024 | sparse | fused_active_csr_i32 | 850.76 | 841.13 | 0.988688 | 1 |

At 1,024 neurons the active_csr group-copy path was essentially flat
in these paired samples (+0.014% stress and −0.345% sparse paired
median relative to 1). The compact guard showed a roughly 1.13%
lower paired median in each 1,024-neuron regime, consistent with the
additional tile widening/comparison overhead as a plausible mechanism,
not an instrumented hotspot attribution. Candidate wins were 10/24
for group copies and 2/24 for compact guards, purely descriptive
counts across their own rows, not pooled medians or independent-host
replication. There was no predeclared required speed threshold.

Single preparation samples (not distributions, unrelated to measured
warm continuation time) were larger for each candidate in all eight
rows; the original preparation plus extra candidate checks/coexisting
copies are still paid. Do not infer a stable construction-latency
effect from those eight individual pairs.

## Actual numerical and activity gates

Every row passed exact same-mode baseline/candidate full trace and
canonical checkpoint equality, split checkpoint and cross-restore,
unchanged inhibitory weights and exact starting/final checkpoints on
every stream. Independent reference comparison retained its existing
float tolerances (rtol 1e-4, atol 2e-3), exact spikes and nonfloating
fields. The receipt records **73,728 spike comparisons and 294,912
analog comparisons**, counting **one** full same-mode baseline/candidate
trace per row only, not all checks combined. Within-pair analog tensor
bytes were exact; this does not claim exact floating equality to the
independent reference.

| Neurons | Stimulus | Actual emitted spikes | Actual spike fraction | Changed learned edges from original prefix |
|---:|---|---:|---:|---:|
| 128 | stress | 214 | 10.4492% | 1,615 |
| 128 | sparse | 10 | 0.4883% | 22 |
| 1,024 | stress | 1,707 | 10.4187% | 13,148 |
| 1,024 | sparse | 55 | 0.3357% | 88 |

The other independent mode reports those same aggregate activity
counts (this is not a cross-mode bitwise trace claim). Stress and
sparse differ in actual activity, and both actually changed learned
weights; all stress nonvacuity guards passed. The budget was configured
but this receipt does not individually establish whether competitive
rescaling was invoked for a given row. No biological data or validated
cognitive task was used.

## Immutable public evidence

- [Exact raw JSON](../evaluation/results/compact_cpu_storage_screen_225.json):
  48,572 B, SHA-256
  `f197f6aee53aa4a70191bb1adbaf5944dbf544819463da1a1868a37756616879`.
- [Derived public provenance](../evaluation/results/compact_cpu_storage_screen_225_provenance.json):
  run/job, frozen source, original marker/gzip/raw lengths and digests,
  actual output status and package version. It is a sanitized derived
  record, not an original immutable capture manifest or provider signature.

All 20 contiguous base64 chunks were recovered and decoded to the
exact 7,612 B gzip (SHA-256
`8a578c56a003646313925da42e0ca0ec6ed9ee81d378cb589736fd99df444143`),
then decompressed to the exact raw JSON. Child exit 0 and completed
screen marker were recorded. The original compressed and marker
bytes are separately preserved; this archive does not publish
untargeted logs, notebook/account identifiers, browser captures or
private paths. Scoped raw-byte checkout attributes protect both
public JSON files. The archive-only standard-library test checks the
historical pins, bytes, 8 rows, exact storage parity/activity and
recomputes each of the 48 paired ratios/distributions independently.
No Torch import, compilation, numerical model execution, installation
or new measurement needed.

Run only the inert evidence guard:

```sh
python -m unittest discover -s tests -p test_compact_cpu_storage_screen_225_actual_report.py -v
```

This completed small CPU screen supports exact retained-copy removal
within each separate experimental route. It does not justify default
switching, native GPU changes, combined savings, a large-model execution
claim or a statement of superior LLM/cognitive performance. Any later
larger measured comparisons require their own free-resource eligibility
and unchanged validation.
