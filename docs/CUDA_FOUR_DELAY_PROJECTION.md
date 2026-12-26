# Exact batch-one four-delay CUDA emission addressing

**Status:** opt-in candidate. CPU host-equivalent stage regression passed.
No new CUDA throughput or default promotion.

## Actual bottleneck evidence

The completed #520 Tesla T4 native CUPTI stage traces for the existing
active FP32 competitive full-learning path showed:
- 4,096 neurons / 65,536 edges / 32 steps: emission 61.70% of the
  profiled native stream window (median fraction over three captures).
- 65,536 neurons / 1,048,576 edges / 32 steps: 3 exact native captures,
  132 ordered kernels and 240,299 observable spikes per run; median
  native window 29,345.288 us. Emission 34.4086%, edge update 35.423%,
  competition/budget 24.6868%, integrator 4.118%, history 0.806%,
  gaps about 0.56%.

Per-stage median fractions need not sum exactly to 100%; neither set
measures unprofiled full API wall-time. The larger profile nominates
emission, edge update, and budget rather than extrapolating the
small-size emission fraction.

## Candidate

The complete native chunk launches the generic `EmitShape` with batch
one and a normalized ring slot. Its current emission kernel still uses
runtime 64-bit `id / s.n`, `id % s.n`, and repeated variable
`(step + delay) % s.d` arithmetic, including the group ring flushes.
This candidate specializes **only the emission address arithmetic**
for the already validated active-weight, batch-one, delay-depth-four case.
Use the linear thread id as the canonical neuron index, narrow checked
grid/index/ring offsets to int32, and use constant `& 3` for the
nonnegative four-slot ring. The long-lived weights, row layout,
signal order, native kernel schedule and all FP32 expressions are
unchanged. This is different from the previous canonical learning-edge
compact-index experiment (#432). No new metadata/tensors or changed
model representation.

The host's original bounded n/e/slots and batch-one check remain,
and an additional strict four-delay gate refuses all other shapes.
The Python opt-in refuses nonactive or compact-index profiles. The
wide final-live-address proof is explicitly retained, so corrupted
int32 base or degree data cannot turn into an overflowing int32
product before validation. For admitted data, every narrowed
address is nonnegative and fits int32: (0 <= address < bound < INT_MAX);
group ring pos is bounded by (4*n-1 < 2^{23}) at n <= 1,048,576.
Preserve the existing cumulative validity flags, exact sorted
same-group adds, inactive-load behavior, each globally-present
locally-empty +0 addition, signed zeros and finite/nonnegative checks.
No precision/tolerance reduction, reassociation or dynamic skip added.
The transform refuses changed source anchors and extension name is
unique so the existing binary cannot be reused silently.

CPU regression mechanically compiled the exact original and transformed
emission functions with host FP contraction disabled. Across 1,000
randomized graph/step trials, including ragged/partial-warps and
zero-edge graphs, 58,700 target checks and 469,600 pending-ring FP32
positions were bitwise identical; 58,700 corrupted overflowing degrees
were rejected. The dedicated GPU test is separate and is intentionally
skipped without a real CUDA runtime.

## Actual NVIDIA screen

Only use an already-confirmed free NVIDIA CUDA runtime with compatible
compiler. No automatic allocation or paid fallback.

```sh
python -m evaluation.native_cuda_four_delay_benchmark --output four-delay-t4.json
```

One 65K/1.05M, 256-step, 128-step-chunk, full competitive FP32 matched
screen. Both paths use the existing active weight-load skip and identical
seeded inputs/rewards. Existing state cap/memory admission plus an
explicit additional two-variant layout reserve; no fallback.
Independent reference validation at existing thresholds, both threshold
checks, full native signed-bit comparisons and canonical checkpoint
restoration for both methods, five alternating paired warm timing
samples, unchanged dispatch count. Qualification is ≥5% median paired
gain and ≥4/5 wins at this bounded condition only, not the previous
1,024-step result. Profiler can subsequently compare the same-size native
windows without attributing a wall-clock improvement to the stage by
assumption. Hardware may optimize the original addresses differently;
compiler instruction reduction or speedup must not be inferred from
source alone.
