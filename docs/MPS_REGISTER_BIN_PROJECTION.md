# Four-delay register-bin Metal projection screen

**Status:** opt-in experiment, exact host-equivalent and actual Metal validation
passed; measured bounded improvement below the promotion criterion.

## Motivation

At pinned main `91f06e50ddb2e7d61e21596555cece73cd900d74`, the
[actual M4 Pro stage report](../evaluation/results/circleci_m4pro_large_stage.json)
measured the median emission marker interval sum rising from 9.48 to
12.91 ms for 32 probed steps when 131,072 neurons were expanded to
262,144 at the same 2,097,152 edges (different synthetic density). This
was separate marker instrumentation, not an additive wall-time breakdown.
The earlier eightfold target/group-parallel dispatch regressed ~6.3%;
conditional ring stores regressed ~0.28%. Repeating these candidates or
summing stage gains is not justified.

This experiment keeps **one target thread**, the existing checked stable
target-major packed projection word, exact intrinsic dictionary and
scalar edge256 learning. It removes dynamic gap traversal from
the edge loop. Eight independent scalar FP32 accumulators are selected
by the original ordered group key; after the traversal, eight explicit
four-delay/polarity flushes process the same globally-present groups in
the same order. This removes eight runtime group-progress increments and
the serial gap loop per target/step (2,097,152 logical group-progress
increments at 262K). It introduces a per-active-edge switch and more live
FP32 scalars. The device compiler may spill instead of assigning
registers. Occupancy, actual instructions and time are unmeasured; neither
a speedup nor a physical memory-bandwidth reduction follows from this
logical count.

## Exactness and limits

- Within each group, weights are added **only** for emitted sources and
  in the unchanged order starting from +0.0f. No reassociation, atomics,
  precision change, parallel reduction or zero-add elision.
- Each group owns a different delay/polarity ring cell for the same target,
  so deferring its flush until the edge traversal finishes preserves valid
  states. Globally-present groups with no local activity still validate and
  add +0, including signed-zero behavior. Invalid rows remain failures;
  intermediate invalid-path writes are not externally committed.
- All shape/pointer/index/group guards remain; explicit four-delay check,
  unchanged validity and state-cap checks, layout guards and canonical
  checkpoint format. No new mutable metadata or tensors.
- The opt-in constructor and compile-time transform refuse incompatible
  profiles and changed source anchors. Reference execution and other
  profiles remain unchanged. Integration, plasticity, budget and final
  history shaders are untouched.

A CPU regression mechanically compiled the actual original and transformed
emission functions (Metal qualifiers stripped, FP contraction disabled)
and compared 1,000 independently seeded random graph/step cases:
64,000 target checks, 512,000 bitwise-identical pending-ring cells,
prior invalid flags preserved, corrupted row rejected. This is **not**
evidence that the actual Metal compiler has compiled or run the new shader.

## Single bounded free-resource screen

Reuse existing verified M4 Pro virtual runner procedure only if a *single*
complete run has a conservative free-credit estimate within the remaining
quota (include VM setup, dependency installation, validation and cleanup).
No automatic dispatch, retries or paid allocation. Refuse rather than
run if quota/price/headroom cannot be verified. The CLI cannot itself
verify the cloud provider's account balance. Use the exact tested commit,
record the machine, command and manifest, and preserve interrupted runs
as unqualified evidence. Use existing pinned dependencies and actual
Metal with fallback and fast math disabled.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
python -m evaluation.native_metal_register_bin_benchmark --neurons 262144 --output register-bin-m4.json
```

This is one opt-in matched FP32 full competitive-learning screen:
262,144 neurons, 2,097,152 synthetic edges, mean degree eight,
**256 steps / 128-step chunks**, 64-step reference tiles. Keep original
conservative 1,024/512 memory ledger, exact signal generation, full
analog/spike native comparison including signed zero, canonical checkpoint,
split restore, independent reference and actual threshold checks.
Five alternating warmed timing pairs with existing qualification gate;
the 256-step independent validation processes one quarter of the prior
1,024-step workload. The shorter screen limits free-runner occupation;
actual credits/time depend on the service. Even a qualified result in
this screen cannot promote any 1,024/2,048-step default or support a
biological/LLM comparison. Conservative baseline requirement is the
existing 10,006,570,784-byte reserve plus the unchanged admission logic,
with zero additional persistent candidate storage.

Regressions: `python -m unittest discover -s tests -p test_metal_register_bin_projection.py`.
The optional actual-MPS test performs a 4K, 16-step reference and signed
checkpoint restore check when run on an already-authorized Metal machine;
do not separately allocate a GPU for it.

## Actual M4 Pro screen (2026-12-26)

CircleCI pipeline [477, job 21](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/477/details?useNewPipelines=true&workflowId=22856754-13a0-49b1-adad-9f173b592243)
ran source head `08399456fde7a5ba491f82d906c557573d1e6b05`,
tree `5c28e4f87a0b53e52e270de156b1b4ad51825e9a`, on an Apple M4
Pro (Virtual), 6 logical CPUs, 28 GiB RAM, macOS 15.3.2, PyTorch 2.16.0.
Actual GPU tensor execution and all four dedicated tests passed. The full
bounded 262K/2.097M FP32 256/128 learning screen completed in one job
(4m15s total, 853 free credits, 706 remaining).

- Baseline 720.588771 steps/s; register-bin 753.712717 steps/s, +4.5968%.
- Candidate won all five pairs; paired median ratio 1.04937348.
- All 67,108,864 spike positions and 268,435,456 analog positions matched
  exactly between the native paths; independent tiled reference had zero
  spike mismatches, 7,514,795 spikes and 1,678,378 changed edges in each.
  Checkpoint restoration and actual 116,508-spike threshold checks passed.
- The predeclared 5% threshold was **not met**. No default promotion; the
  existing path remains selected. Do not extrapolate these shorter-chunk
  measurements to the previous 1,024/2,048-step records.

Exact raw [report](../evaluation/results/native_metal_register_bin_m4pro_qc.json)
SHA-256 `5d1d0839181c9d8a461a517822c7a83f8bc25e3ea06650336cf9c986fb270cdd`;
[manifest](../evaluation/results/native_metal_register_bin_m4pro_manifest.json)
SHA-256 `00bb5fc3f485740ce73a28dd0ac11843d1a2e4e7deda14b057d0156ddf3428a3`.

The unrelated direct-bool 65K/512 GitHub benchmark refused its unchanged
memory preflight on the free macOS runner (run 52007192079, job
160802714414); its CPU and actual Metal unit tests passed. In accordance
with the project's large-benchmark resource policy, PR CI runs a fresh
4K full exact comparison on the public macOS runner rather than
automatically allocating a large 65K run there. The 65K experiment
remains available via the unchanged benchmark CLI on a verified
adequate external free Metal resource, and fresh large-scale evidence is
required before promotion of an altered direct-bool path. The failed
65K admission is not a passed measurement, and no memory, numerical,
or checkpoint guard is relaxed. Register bins explicitly cannot be
combined with direct bool spikes.
