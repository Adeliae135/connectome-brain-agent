# Exact canonical procedural generation: CPU boundary experiment

## Scope

This independent opt-in experiment targets the repeated generation
cost observed in the original procedural v1 weight checkpoint bridge.
It does not alter the original bridge, graph generator, source pins,
checkpoint schema, engine, default, learned state, or biological
assumptions. It does not measure inference, learning, GPU/VRAM,
actual machine RAM or disk/SSD throughput.

The original bridge's `generated_arrays()` retains a tuple of one
Python `Edge` object per canonical edge, then constructs five lists
and arrays. Every original `_base()` invocation regenerates the same
graph and verifies its ordered digest: this is required for both
encode and decode of v1 checkpoint weights. Previous immutable
binding-lifecycle experiments eliminated **extra** redundant
regeneration but kept those original validations. This experiment
reduces the cost of the actual regeneration without memoizing live
state or bypassing the original digest.

Exact inputs remain unchanged at merged #542
`b20c9e3d1e28b6145e0bda395a5dcc54a616acf9`, as verified from
source blobs:

- `scripts/procedural_connectivity_proof.py`:
  `4ed87c7163a0d342b087e2f433b02b7ce8269646`
- `scripts/procedural_checkpoint_bridge.py`:
  `3955750cd641716b5d35617e313f338b4ab270a8`

The current raw-byte checkout attributes already pin both files
against CRLF conversion; they are not changed here.

## Algorithm and integrity contract

The experimental `generated_arrays_exact()`:

1. Verifies the exact source blobs and requires the exact frozen
   `Spec` class. The existing integer and graph element bounds
   remain (N no greater than 4,096, E no greater than 1,048,576);
   no large-scale extrapolation or admission-cap relaxation.
2. Computes the same canonical SHA-256 hexadecimal namespace
   fingerprint once. The canonical messages are strictly ASCII
   JSON arrays containing that fingerprint, domain, presynaptic
   index, slot and rejection counter. Because all permitted fields
   are fixed ASCII names/hex or nonnegative bounded integers,
   constructing the byte stream directly is exactly equivalent to
   the existing compact JSON serialization. No changed PRNG,
   seed, modulo protocol, domain separation, or rejection bound.
3. Preserves the same 256-bit unbiased rejection and all 64
   possible counter values. The same partial Fisher-Yates row
   swap map selects the target with the same exclusion of autapses;
   inhibitory, delay and FP32 baseline-weight bytes follow the
   original formula and order.
4. Fills preallocated arrays instead of retaining E Python Edge
   objects. The final five arrays still occupy exactly 29 bytes
   per edge: pre/post/delay INT64, bool polarity, FP32 weight.
   Scratch includes bounded row swap map, O(N) decimal tokens,
   temporary NumPy baseline conversion and Python/allocator overhead.
   The output is fresh, not shared between calls.
5. For full boundary comparison only, a separate test-module loader
   reads the exact SHA-pinned original bridge, substitutes precisely
   the one `generated_arrays` function body with a direct call to
   the experimental generator, and confirms every other AST node
   remains identical. No global monkeypatch or original module
   modification, no alternate checkpoint logic. The original full
   verify_binding, ordered graph digest, codec finite/range and
   inhibitory weight-bit checks, canonical mode/count, payload
   checksum/IDs, exact nonweight section retention and restore all
   execute unchanged. This isolated source variant is a **test
   harness only**, not a new production API or deployment method.

## Correctness

```sh
python -m unittest discover -s tests -p test_procedural_canonical_generation.py -v
python -m scripts.procedural_canonical_generation_probe --output results/canonical-generation.json
```

Five bounded NumPy CPU tests pass:

- 300 randomized message/draw byte-equivalence cases and 64 forced
  counter-exhaustion values, including a forced rejected first draw
  followed by an accepted second draw.
- 64 graph specs totaling 29,104 ordered edges compared against
  the original generated arrays and independent full-list row
  Fisher-Yates oracle. Exact raw field/digest equality, no autapse
  or duplicate target, integer/domain/cap and unsupported
  subclass refusal.
- Ten complete synthetic pair-/three-factor checkpoint-section
  roundtrips across zero/sparse/equal-byte-tie/dense changed
  occupancy: original/variant v1 record and cross-restore equality,
  signed-zero, positive-zero, subnormal words, and no output alias.
  These artificial sections are not trajectories from a real engine.
- Actual original validation checks retained against corrupted
  endpoint/order/polarity/delay/baseline, oversized batch/elements,
  invalid domain or inhibitory weights, wrong epoch/static digest,
  corrupt payload, and correctly rehashed invalid IDs.

## Local CPU benchmark design

Five alternating paired repeats in each condition with exact full
outputs compared outside each timing. Warmup verifies both sides.
Graph allocations and all validation are timed. Synthetic graphs
have batch one and 4,096 / 16,384 / 65,536 slots; the final graph
payload is the same on both paths.

Generation-only, complete fresh-bind + pack + unpack, and complete
pack + unpack with an already verified binding are separately timed.
For the full boundaries the same exact already resident actual-input
graph arrays and canonical artificial checkpoint sections are supplied
to both sides; no new source graph or provenance is hidden. The fresh
boundary includes original admission on each measurement; existing
binding omits only that shared admission, not encode/decode base
integrity generation. Occupancy uses designed ~1% and ~80% valid
changed excitatory positions, not actual learning or biological data.

At each size measure one untimed tracemalloc peak sample per generator
as secondary Python/allocator-tracked evidence. This is not total
process memory/RSS or resource admission proof. Keep raw latency
samples, median ratios, paired median ratios and wins. Qualification
requires both speedup ratios >=1.05 and at least four of five wins;
there is no automatic promotion.

## Local CPU results

All 15 bounded latency groups meet the local rule (5/5 faster paired repeats in every group); this is experimental synthetic CPU evidence only.

| Edge slots | Generation median old → new (ratio) | Tracemalloc peak old → new (bytes) |
|---:|---:|---:|
| 4,096 | 43.316 → 11.397 ms (3.801×) | 800,516 → 186,167 |
| 16,384 | 184.948 → 47.932 ms (3.859×) | 3,224,740 → 650,263 |
| 65,536 | 693.964 → 185.483 ms (3.741×) | 13,039,684 → 2,280,143 |

| Slots / changed weights | Fresh binding full old → new (ratio) | Existing binding full old → new (ratio) |
|---|---:|---:|
| 4,096 / 40 (sparse) | 130.213 → 36.065 ms (3.611×) | 87.400 → 24.033 ms (3.637×) |
| 4,096 / 3,276 (dense) | 130.100 → 35.949 ms (3.619×) | 87.988 → 24.169 ms (3.640×) |
| 16,384 / 163 (sparse) | 508.540 → 136.472 ms (3.726×) | 328.982 → 89.902 ms (3.659×) |
| 16,384 / 13,107 (dense) | 559.967 → 151.063 ms (3.707×) | 364.543 → 97.548 ms (3.737×) |
| 65,536 / 655 (sparse) | 2063.283 → 573.674 ms (3.597×) | 1318.591 → 377.568 ms (3.492×) |
| 65,536 / 52,428 (dense) | 2156.167 → 609.182 ms (3.539×) | 1475.410 → 395.466 ms (3.731×) |

65,536-edge generator trace peak fell 82.51%, while the final retained graph payload remained 1,900,544 bytes on both sides. This is a single traced Python/allocator peak, not OS RSS, GPU memory or practical production capacity.

All raw timings are preserved in `benchmarks/results/procedural_canonical_generation_cpu.json`. The exact isolated generator-only codec variant SHA-256 was `823f8a6ba9a6863da5c45b92b96ddbadca964f3f5b077c516eecd987696f0db3`. The same source-pinned original validation functions were used in all benchmark groups.

## Actual CPU Torch correctness protocol (not run in the local timing experiment)

The separate discoverable `tests/test_procedural_canonical_generation_engine.py` executes the repository's original actual CPU bridge probe twice, once against the original bridge and once against the isolated generator-only test variant. Both independently execute pair and three-factor-budget learning, five split points, actual BrainStateManager disk serialization/restoration, non-vacuity checks, all bitwise exact spikes/voltage/adaptation/current/state and chronological continuation. Reports must also match exactly. There is no missing-Torch skip.

Local environment has NumPy but no Torch; discovery observed five synthetic tests and one actual CPU test. The actual test was **not executed** locally; its subsequent independent three-platform CI result is recorded below. No production code or default change is justified by this proof.


## Independent integration and actual CPU correctness evidence

The raw local timing data, five original synthetic fixture tests, and
generator-only isolated test code are preserved byte-for-byte. The
actual-engine correctness gate is independent from that synthetic
timing experiment, and has no inference, learning, or checkpoint
throughput measurements.

Immutable evidence lineage:

- Original source base after #542:
  `b20c9e3d1e28b6145e0bda395a5dcc54a616acf9`, tree
  `407e551443c2d6ac06728066f50933ef6f7cf44f`.
- Isolated candidate:
  `22533ee3eb93497edb8bb2742cc78e571c3387e8`, tree
  `c864dc7c8217288e3c91675aa2c338fd2b1d5a4e`.
- Independent integration review base after #543:
  `769079b1b17ce27b69c729f49a86e4fc30f02a69`, tree
  `422e07fb2374f486e52bae1c318478ca9383948c`.
- Final integration base after #544 lifecycle evidence:
  `43a4d6670484540676ce5843c3c761e9e2d48f4f`, tree
  `f9305800b888397e0a08b45f432addb7bb5dcafb`.
  All 23 unique pinned original bridge, graph-proof, and actual-engine
  dependency source blobs match at all four commits. The independent
  candidate does not modify any production path. No lifecycle candidate
  is combined with the generator-only test variant or its timing.

The existing Brain Architecture Verification workflow [baseline
52092295731](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52092295731)
and [isolated candidate 52093847291](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093847291)
both completed successfully. The final regression job logs report:

| OS | Original base passed / skipped | Candidate passed / skipped | Candidate job |
|---|---:|---:|---|
| Linux | 2589 / 541 | 2595 / 541 | [161078697031](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093847291/job/161078697031) |
| Windows | 2587 / 543 | 2593 / 543 | [161078696532](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093847291/job/161078696532) |
| macOS | 2662 / 468 | 2668 / 468 | [161078696727](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093847291/job/161078696727) |

All three add six passes, no additional skips, with 84 subtests on
each run. The mandatory test invokes each codec's original actual CPU
engine probe independently: the 13-neuron/39-edge synthetic two-batch,
48-step pair and three-factor-budget cases, five split points per
learning rule, full chronological traces and restored states. It
requires each probe's nonvacuity and bitwise continuation and identical
reports. Torch is imported by each original engine probe; there is no
missing-Torch skip. The logs confirm aggregate pass counts, not an
actual-engine benchmark or independent empirical neural trajectories.
Fresh integration CI is still required.

Exact raw timing bytes: `benchmarks/results/procedural_canonical_generation_cpu.json`,
21,144 bytes, SHA-256
`8fff0c7b537b490ea8ad799d1b82096abdc5b001c278aa3c54283e20a4fa14ae`.
The additional portable archive guard independently reconstructs the
generator-only AST replacement and verifies its SHA-256 without
executing it, checks original and measured source pins, confirms all
15 timing groups and all five pairs each, and distinguishes final
29-byte/edge payload from the separate single-call tracemalloc peak.

The generator-only comparison does not replace or deploy the original
bridge. No runtime AST rewriting, no memoized live state, no combined
lifecycle performance claim, no production strategy change, and no
default promotion are proposed. Actual concurrent ownership, process
peak memory, disk throughput, biological fidelity and larger network
scale have not been established by this isolated CPU evidence.
