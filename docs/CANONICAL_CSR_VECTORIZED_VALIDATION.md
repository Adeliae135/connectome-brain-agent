# Opt-in vectorized validation for canonical fixed active CSR

## Status and intended use

Experimental, explicit opt-in CPU FP32 fixed-weight inference. This candidate
reduces the validation overhead of the existing scalar canonical active-CSR
engine while preserving its named tensor-storage reduction. It is not a
replacement for any default profile. VECTOR was slower than the explicit
original active-CSR BASE in both measured modes.

Use the specialized class directly when evaluating the fixed canonical
storage/speed tradeoff:

```python
from core.execution.canonical_active_csr_vectorized_validation import (
    VectorizedCanonicalActiveCSRFixedCircuit,
)

engine = VectorizedCanonicalActiveCSRFixedCircuit(configuration)
trace = engine.simulate(current_pA)
# The same public checkpoint boundary supports subsequent chunks.
next_trace = engine.simulate(next_current_pA, initial_state=trace.final_state)
```

The input is an ordinary supported fixed CPU FP32 circuit configuration;
current tensors and checkpoints obey the inherited validated public API.
There is no automatic selection, new default, global export or change to
existing preparation, projection, dynamics, local learning or checkpoint
implementation. The inherited canonical bounds remain in force: at most
65,536 neurons, 1,048,576 edges, delay 16, 32 groups, 64 steps per public
call and batch 4, subject to the other original configuration and state
validation rules. These are admission limits, not benchmarked scale claims.

## What changes

The new class inherits the original directly prepared canonical CSR graph,
retained tensor slots and stable canonical row projection. It changes only
the complete static graph guard's tile membership/order proof:

- Preserve the original prepared graph equality and weight sign-bit checks,
  configuration/tuple/tensor identity, tensor metadata, group-key order,
  pointer endpoints and monotonicity, exact omitted group payloads and
  complete edge coverage.
- For each bounded tile of at most 4,096 rows, use CPU tensor predicates for
  valid row range, source-interval membership, polarity and strict
  lexicographic (source, canonical-row) ordering, including tile boundaries.
- Read every selected delay from the same validated immutable delay tuple
  using a bounded row-ID conversion and exact tuple equality. The singleton
  case is handled explicitly. No extra retained edge or delay tensor, cached
  verdict, version-counter shortcut or hash-only integrity decision is used.

Both complete pre- and post-simulation checks still run. The numerical
projection, floating-point accumulation order, public state validation and
caller checkpoint ownership are unchanged. Unsupported configurations are
not admitted by this candidate. See [canonical fixed active CSR](CANONICAL_FIXED_ACTIVE_CSR.md)
for the original storage profile and restrictions.

## Completed single-CPU engineering diagnostic

One completed three-arm comparison used the original prepared active-CSR
engine (BASE), the existing scalar canonical engine (SCALAR), and this
vectorized canonical engine (VECTOR). The original repository sources were
pinned to the tested public base commit
`736c62c8a3ccb262e192ce33e7cb3cfc16a869c6`.
The diagnostic ran on Linux x86_64, Python 3.12.16, CPU-only PyTorch
2.16.0+cpu, one assigned logical CPU and deterministic single-thread
execution. It is a synthetic fixed inference diagnostic, not a biological,
training, generalization or accelerator benchmark.

Fixed fixture: 3,072 neurons, 49,152 edges, degree 16, four delay/polarity
groups, FP32, batch 2, 48 logical steps, 0.2 ms step size and four substeps.
For canonical edge row `r`, use the fabricated geometry
`d = r // 3072`, `pre = ((r % 3072) * 2053 + 17) % 3072`,
`post = (pre + 1 + 257 * d) % 3072`,
`delay = 1 + d % 2`, inhibitory flag `(d // 2) % 2 != 0`
and the FP32 tensor weight expression
`((row % 17) + 1).to(torch.float32) * 0.01`, with row zero negative zero.
The ordinary fabricated AdEx defaults were used without parameter tuning.
Drive is 350 pA, overwritten with 1e6 pA at steps
0, 8, 16, 24, 32 and 40 for neuron indices satisfying
`(index + step * 17 + batch_lane * 41) % 10 == 0`.

The six-phase diagnostic completed all engineering gates. Full48 traces
and split16x3 traces matched bitwise across all three engines and all nine
ordered source/target checkpoint handoffs, including the five recorded trace
tensors, six terminal state tensors, ordered neuron identity, configuration
fingerprints, logical step and signed-zero representation. Source and
intermediate checkpoints remained unchanged during use. Actual activity
included 3,687 spike events and 275,808 nonzero entries in each of the
excitatory and inhibitory current traces. No task accuracy or biological
validity is inferred from those activities.

### Named tensor backing

Each memory arm was measured in a fresh process with one prepared engine.

| Engine | Unique named backing (bytes) |
|---|---:|
| BASE | 4,104,232 |
| SCALAR | 2,727,976 |
| VECTOR | 2,727,976 |

The canonical reduction is 1,376,256 bytes (33.53% for this fixture).
The four removed redundant group fields are row indices, pre indices, post
indices and weights, totaling 28 bytes per edge. Both canonical engines
retained identical named backing, slot inventory and overlap, with no extra
retained candidate tensor or persistent edge map. These are named tensor
backing bytes, not complete process RSS, physical memory or allocator
peak. Preparation and temporary validation memory are distinct.

### Uninstrumented public-call timing

For each mode, every arm had two warmups and six timed samples in the same
balanced arm-order permutations. The complete public call or all three
public calls (including both validation boundaries and returned-checkpoint
handoff) were timed. Preparation and independent trace hashing were outside
the timer. All samples passed raw trace parity. The three engines were
co-resident for timing only, not for the independent memory measurement.

| Mode | BASE median ms / steps/s | SCALAR median ms / steps/s | VECTOR median ms / steps/s |
|---|---:|---:|---:|
| full48 | 39.21 / 1,224.09 | 64.30 / 746.50 | 49.62 / 967.34 |
| split16x3 | 42.40 / 1,132.12 | 126.20 / 380.35 | 70.06 / 685.15 |

Steps/s means 48 logical network steps divided by median whole-mode elapsed
time, not neuron updates, batch samples or tokens per second. The median
paired speed ratios (comparison elapsed divided by VECTOR elapsed) were
1.318x vs SCALAR and 0.774x vs BASE for full48, and 1.740x vs SCALAR
and 0.602x vs BASE for split16x3. VECTOR won all six paired samples
against SCALAR in each mode and zero of six against BASE in either mode.
Thus it recovers part of the canonical validation cost but does not
outperform the original active-CSR baseline in this measured workload.

### Separate guard attribution

A separate instrumented process ran three repetitions per arm and mode
with a transparent timer around the complete original bound graph guard.
There were exactly two guard calls per full48 and six per split16x3; all
trace identities matched. Median summed guard time (milliseconds):

| Mode | BASE | SCALAR | VECTOR |
|---|---:|---:|---:|
| full48 | 0.60 | 29.52 | 11.47 |
| split16x3 | 1.56 | 79.79 | 30.50 |

This supports the narrower conclusion that complete canonical validation
became cheaper in this diagnostic. Instrumented elapsed time is not the
public-speed result and does not by itself establish causation for all
performance differences.

## Tests and limits of the evidence

The added ordinary fabricated tests cover pure scalar/tensor tile
equivalence, invalid membership/order and typed inputs, 4,096-row
transitions, bitwise full and cross-engine checkpoints, retained inventory,
both public graph checks, mutation and binding refusal, and unsupported
profiles. In the isolated CPU diagnostic preflight, the 10 added candidate
test methods (26 subtests) and the 13 existing canonical reference methods
(11 subtests) passed with zero skips. Repository CI remains a separate
source-integration gate; the performance diagnostic is not a CI assertion.

These are results for one fixed, small engineering fixture and one CPU
environment. No larger graph, other CPU, GPU/MPS/CUDA, production workload,
learning mode, human data or model capability is qualified. The candidate
remains experimental and opt-in; no backend, default path or production
promotion is justified by this result.
