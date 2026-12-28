# CUDA stable target-major private layout (unexecuted isolated candidate)

**Status:** isolated source and tests prepared for independent review.
The **prior** local portable plan revision passed four standard-library
tests on 2026-12-28 (4/4, 0 failed, 0 skipped; no torch installed).
None of the nine CPU tensor/adapter test methods or two tiny CUDA test
methods was executed. This expanded dependency-pin revision has not
been executed. No actual CUDA run, measured speed, default promotion
or combined candidate is claimed.

The current measured generic CUDA source and all exact existing wrappers
remain untouched. This opt-in adapter uses the same active, noncompact,
non-profiled, non-budget-identity native binary and ABI as the baseline.
It changes only the in-chunk private edge order, never the canonical
neuron/edge graph, checkpoint or reduction order. The historical #581
packed-edge result remains below its independent threshold and is not
stacked; nor are #559, #521, #527 or #543 stacked.

The candidate plan freezes 52 raw Git source blobs at main
`f80da7119d4e30c9d3bc522e1e6ff789448a37d9`: the original eight
unchanged CUDA/workload sources; the exact threshold and its
`threshold_inputs` implementation; memory planners, report writer,
runtime metadata and checkpoint/reference validation; the actual
owning core dynamics, plasticity, connectivity and execution modules
and their historical import aliases; and the relevant package
initializers. The manifest pins the actual functions used by the
validator, not a recursive inventory of unrelated benchmark paths.
The check compares raw Git blob bytes and refuses changed,
nonregular or symlinked source files; narrowly scoped checkout
attributes preserve exact bytes across OSes. A future report identifies
the pinned source revision separately from candidate commit provenance.

Stable target ordering nominates a memory-locality hypothesis from the
#520 actual 65K T4 stage trace (35.42% edge update, 24.69% budget,
34.41% emission within the profiled device window). The #447 Metal
improvement uses different hardware and previous combinations and is
not a CUDA estimate. The candidate does not remove a floating-point
operation or assert a cache/bandwidth or speed benefit.

Independent construction validates canonical source/target/delay/key,
bounds, canonical stable target and group sequences, pointers, degree,
group presence and live/padded rows; maps are exact inverses. It clones
canonical and reordered arrays and map guards; pre-gather checks again
verify original and private bits, domains, inverse, stable target order,
and each decoded row before dynamic state gathering. Reward/pair mode,
signed zero, validity and caller-owned checkpoints are retained.
The original kernel processes private FP32 arrays unchanged and
the inverse map restores every mutable edge field including per-edge
cumulative validity. Original prepared and native checks remain
authoritative. Guard/validation synchronization is included in timing.

The revised conservative extra memory on each host/CUDA domain is
max(512 MiB, 24*padded_slots + 384*edges + 192*neurons + 128 MiB).
Before layout construction, use the existing SELL upper bound
max(1,32*edges); then confirm actual slot admission and free extra bytes
before building the candidate private layout. Preserve both original
memory reservations and the 10M native-state cap. Additional bound
counts layout snapshots, guards, index/field remaps, sort, mutable
boundary copy buffers and margin. It is not measured peak memory.
Measure and archive actual retained tensor bytes and logical boundary
reorders separately. For the frozen 65K/1.05M competitive condition
there are six E FP32 reorders per chunk (read+write payload 48E B),
plus two E bool-flag reorders (4E B read+write). Adjacent-target count
is a topology locality proxy, not a cache hit or physical traffic
measure.

## Local evidence and remaining validation

The previous isolated portable checkout used the eight pinned
baseline files and matching candidate source hashes, with only the
plan dependency loaded in a namespace-staged environment. The exact
command was:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -p 'test_native_cuda_target_major_learning_plan.py' -v
```

Python 3.12.16, exit 0, four tests passed in 0.016 s. The immutable
test-log SHA-256 was
`5037bba4c0b507a8dede7c6cdd2c3f1a4e9b980089e3aa7f99e8f5ff4c5f444b`.
Both installed Python interpreters lacked PyTorch, so the CPU tensor
test class was **not executed** rather than counted as skipped or
passing. The actual GPU tests were not authorized for that check.
No dependency installation, compilation or provider interaction occurred.
The revised plan adds a fifth exact-checkout dependency-pin test; its
result is still pending. Plan code uses only the standard library,
but ordinary import of this repository's `evaluation` package also
imports `task_benchmark`, which imports torch. The earlier namespace
staging deliberately did not load that initializer, so it does not
prove an ordinary full-checkout test can run without PyTorch.

Review and run the revised portable small plan and CPU/AST fixtures in
the isolated repository's existing CPU CI first, using its official
PyTorch environment. No new workflow or large benchmark is needed.
The tiny
actual CUDA tests are optional on infrastructure without real NVIDIA
CUDA and mandatory without skips before actual qualification. No
backend allocation or provider interaction is included.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_target_major_learning_plan.py'
python -m unittest discover -s tests -p 'test_native_cuda_target_major_learning_layout.py'
python -m unittest discover -s tests -p 'test_native_cuda_target_major_learning_actual.py'
```

Then, only with separately verified existing free GPU/time eligibility,
no paid/shared units, ≥45 minutes available, unchanged early and
in-run resource checks, one manually authorized frozen 65K/1024/512
screen (external 950s, internal 900s caps), not a workflow-triggered
GPU booking or rerun:

```sh
python -m evaluation.native_cuda_target_major_learning_benchmark --verified-free --deadline-seconds 900 --output target-major-t4.json
```

The flag is not evidence of provider eligibility. Retain #527 complete
signed output/checkpoint equality, both restores, one chronological
64-step reference, threshold, inhibitory immutability and changed
learning gates. Compare five alternating warm synchronized full API
pairs, including permutations, guards and inverse transfer.
Qualification is median paired ratio >=1.05 AND at least four wins.
Archive negative or blocked status if any gate fails. An isolated
qualification still does not alter the default or support other
hardware/scales or biological/cognitive conclusions.
