# Four-delay register-bin Metal projection screen

**Status:** opt-in experiment, exact host-equivalent projection regression
passed; no new actual Metal throughput evidence or default change.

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
