# Small matched CPU delay-maximum cache measurement

**Status:** new isolated measurement runner/plan/strict receipt and one
mandatory tiny actual CI smoke. Local preparation uses seven stdlib-only
fabricated test methods; no actual Torch/CPU circuit, measurement screen,
benchmark, dependency installation, GPU, provider access, or remote write
has occurred. Actual smoke and the small manual-only screen require separate
reviewed execution. No core changes, default promotion, large test, or
biological/inference-capability claim.

## Exact baseline and scope

Reviewed #598 main `f0e3092edd7f4831279d699d844d6638708e3efb`, tree
`307214fd5efb3f6ec0ab66d1afa38cd93a306b82`. #598's actual independent
small CPU gates passed in all three ordinary CI architectures; its
experimental cache candidate and original engine are not edited here.
The exact old prepared core blob is
`8445756e0846bda7d20be29759bc52af1ca4f2ed`; original configuration
`fb3f43d84ffed2abf0539391c293c72ab313eea0`; candidate
`8d5b8e2b49d9f51e27fcd13be30bcce4585639fb`; its pure plan
`6592d7e7c55d7aa5f8ade4b70f9cdd02cf4b1a2e`.
The new runner compares only these two **unstacked** classes:
original `PreparedLearningCircuit`, and `DelayMaxCacheLearningCPU`.
Both use exact existing `fused_active_csr_i32`, eager dynamics/learning,
reference validation, usual skip-zero-reward, no full recheck or flat
history, original competitive three-factor local learning on CPU FP32.
Do not use compact graph guard, reused scratch, compact active-group,
checkpoint-storage compression, other modes, native or compiled candidates.

Generic workload, reference, parity, raw digest, four-category tensor
storage, public streaming and budget helpers are reused from
`evaluation/compact_cpu_storage_measurement.py` (Git
`1fa2a840cc8d5ea9aea930e582a481ef89ea0e46`), original plan
`1e28dfe515aa0d0938b143e2dd860e4f62eab50d`, workload
`evaluation/heterogeneous_circuit_benchmark.py`
`13702ea72861458b448cb37d8a41f476b9314a1e`, learning workload
`fc1a4f0192377a49c6b5b6a6ea555e819ad825e1`, and stream
`9b91e3439c87873b7d8d6715684f3b5cbb6bfa6c`. The historical helper imports
other classes; no old runner/case/experimental constructor is invoked.
This is not a rerun of #225 or #596. The 55 source file pins consist of
the previous original helper's 51 known source file bytes, its own runner
and plan, and the reviewed cache candidate and pure plan. Exact raw
bytes reverified against the current commit; only two new exact
path-specific `-text` rules for the last two existing sources supplement
the existing attributes. Source pin scope is these known files, not
complete transitive environment identity or authenticity.

Both preparations must bind their own detached graph, original unchanged
full-width graph guard (canonical/guard endpoints int64, FP32 weights,
bool polarity and signed-zero guard), original inherited public learning,
numerical body and graph/checkpoint validation methods, own learner graph,
and the exact shared immutable delay tuple and separate learner delay
bound. The public config fingerprints match. All canonical/guard tensors
are checked by dtype/device/shape and raw bytes, graph guard digest and
existing exact checks retained. The frozen generator has initial weights
+.25 nS; this preserves raw signed bits but is **not** a new signed-zero
stimulus experiment. #598 separate actual tests cover signed-zero and
mutation failures. No hash-only guard replaces original verification.

## Frozen bounded work

| Profile | Sizes | Regimes | Warmups / pairs per row | Total outer steps | Hard outer / internal |
|---|---|---|---:|---:|---:|
| Mandatory smoke | 32 neurons / 512 edges | stress | 2 / 2 | 248 | 110s / 90s |
| Future small screen | 128 / 2,048 and 1,024 / 16,384 | stress, sparse | 2 / 6 | 1,504 | 240s / 180s |

Same deterministic seed 20261223 + N, 16 edges per neuron, delays 1..4,
batch 1, dt=.2 ms, two substeps, 8-step reference prefix, 16 measured steps
that contain **two** 8-step continued public calls from the restored
prefix. Reward schedule has two nonzero timed pulses. Same competitive
budget is predeclared for both regimes at a size: float 4.75 (smoke),
5.5 (128), 6.75 (1024) nS. These follow pinned exact generator expectations
and independently archived N128/1024 results. The fabricated tests
rederive all three from the standard CPU uint32 MT19937 initialization
and modulo transformation of pre then post arrays. Actual runtime must
confirm the exact budget; no changing seeds, thresholds, workload or
post-hoc shortening chunks. Stress and sparse use the identical existing
frozen recipes; the actual sparse spike count must be lower than stress,
and both must have nonzero emitted events, changed learned weights,
arrival/post traces, eligibility, as well as unmodified inhibitory
weights. Prior #596 raw actual evidence confirms all those fields were
nonzero in the two sparse regimes, but does not substitute for this run.

Per row: independent reference prefix 8 + reference trace 16 + both
disposable diagnostic continuations 32 + ordinary full/split/cross
parity 64 + 2 arms x (warmup + measured pairs) x 16. Thus 248 smoke and
376 per screen row, four screen rows total 1504. The old explicit
budget and monotonic deadline guard all calls, with one CPU thread
restored on exit. Smoke uses one bounded subprocess under the actual
ordinary test, no skips or retries; the separate actual screen cannot
run without reviewed free CPU route/external 240s bound and fixed
public Linux CPU-only versions. This is a small bounded CI workload,
not permission for large GitHub benchmarking.

## Untimed configuration-specific attribution

Each arm prepares an isolated disposable diagnostic instance *before*
the measured pair is prepared. No diagnostic construction timing is
reported. Restore prefix outside instrumentation. For each of two
explicitly chained successful 8-step public calls, record the actual
start/end logical steps (8→16, 16→24), wrap only the original
configuration module's global max name with an ordinary counting
delegate to the original builtin, check the exact bound tuple identity
and requested default, and (candidate only) temporarily wrap the exact
private class getter to call the real candidate descriptor. Verify
original property descriptor and module global identity remain intact,
and count a candidate hit only if real getter returns the exact max 4
without scanning. The module max global was absent and is restored to
absence after each call; original builtin and base descriptor untouched.
No Mock argument-retention logs, broad profiler, learner module spy, or
measurement of physical traffic/allocator requests.

Expected actual per continued chunk: original 6 config tuple scans,
0 candidate hits; candidate 0 config scans, 6 real hits. Require both
chunks' actual counts so a vacuous fallback cannot pass. The original
config getter is called twice per successful pending_shape; the outer
prepared dispatch and initial/final checkpoint validation each request
that shape. Per two-chunk diagnostic, 12 scans versus zero and 12 hits;
corresponding source-level logical entries in the original tuple:
24,576 / 196,608 for screen sizes. This is not a count of all max calls,
preparation, learner, checkpoint serialization, physical reads or
measured time. Measure no spy in the timed stream; only the separate
actual diagnostic validates the path. Typical timing overhead might be
smaller than noise, especially for N128, and preparation cost is unknown.

Initial and middle checkpoints serialized and preserved outside patches.
Require exact initial, middle/final digest and original canonical/guard
digest agreement between diagnostic and normal parity, identical
storage/inputs and original owned config/learner binding throughout.
The next diagnostic receives the actual first returned checkpoint.
Prove all patches removed and diagnostic circuits released via weak
references before the measured pair's preparation. No diagnostic
circuit survives timing. The diagnostic itself emits actual counts,
derived logical entry accounting and gate evidence, not fabricated
expected receipts; independent typed validator recomputes expectations.

## Ordinary exact parity, tensor categories and timing

Original independent reference with rtol1e-4 / atol2e-3; exact spikes,
analog traces, whole native checkpoint sections including signed bits,
same-mode continuation split and cross-restore, original inhibitory
weights and all prior input/checkpoint hashes. Full original same-mode
trace comparisons per row only; for the four screen rows this is
36,864 spike and 147,456 analog positions, not additional repeated
trace claims from split or diagnostics. Every warmup and measured
stream restores exactly the same prefix and validates exact final
and preserved starting checkpoint outside timing. No new numerical
kernel, guard, checkpoint encoding or biological claim.

Expected original four categories: group projection 0, global int32
projection 4*(2E+N+1), original full-width graph guard including sign
22E, canonical graph 21E, subtotal 51E+4N+4 bytes. Independently check
the actual tight, non-overlapping unique tensor backing storage before
and after. Both arms are expected equal: 26,244 (smoke), 104,964 and
839,684 bytes. No removed backing storage; no live total RAM, Python
class/tuple overhead, allocator, RSS, peak, or physical traffic
measurement. The cache creates a per-preparation private class and
constant-sized closure referencing the same tuple, with added normal
validation/constructor work. One separate preparation ns sample per arm
is descriptive only and not a prep distribution or amortization claim.

Two discarded alternating warmup pairs, then six alternating measured
pairs per screen row (two smoke orchestration pairs), row-index offset
so first arm is balanced. Whole public continuation stream timing uses
the unchanged helper's timer; initial restore and final full checkpoint
check outside, public chunk validation and full learning inside. No
instrumentation is active before or after each timed call, and all
graph/guard, mode, retained storage and input identities remain checked.
Record positive raw integer ns, median/MAD/min/max and actual paired
ratios, wins/loss/ties separately per row; no pooling or claims
from smoke timing, no speed threshold or automatic promotion. Even a
positive small-screen observation cannot establish large-scale advantage
or preparation amortization. If inconclusive or slower, archive without
promotion; do not tune on results or rerun earlier comparisons.

## Receipt and stop conditions

Strict typed JSON completed-only record, max 256 KiB; rejects missing/extra
fields, duplicate keys, nonfinite numbers, wrong exact types, row/schedule,
source/runtime/budget/metadata, digest and storage discrepancies, absent
actual scan/hit evidence, partial parity, nonvacuous learning/contrast,
timing distribution discrepancies or total durations outside internal
bound. Includes exact current source base/tree, existing source blob map
and three measurement source SHA256s; original code identities, raw
same-mode input/starting-state/graph hash, actual diagnostic and final
checkpoint hashes, original mode and actual learning profile counts.
Screen requires reviewed Linux x86_64 Python3.12 Torch2.16.0+cpu
NumPy2.6.0, CPU FP32 and single intraop thread (interop recorded).
Smoke allows only reviewed platform Torch builds with consistent CUDA
build metadata but no GPU use. Actual package import can load Torch in
CI; local fabricated fixture deliberately imports only exact pure
files without the original package initializer. The fabricated tests
constrain plans/word counts, independent budget derivation, strict
types and numerous rejection cases, not actual measurements.

Abort with no completed receipt for any capability, source, parity,
guard, active-learning, cache/scan, resource, digest, timing or strict
receipt failure. No partial success, old manual workflow dispatch,
provider, shared usage, rerun, native GPU, or default promotion in this
stage. Any future one-shot small screen needs a distinct approved
manual-only public free CPU route after ordinary mandatory CI gates,
exact source and output receipt checks, respecting all required
permission and cost restrictions.
