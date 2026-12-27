# Degree-aware mixed active-row selection (isolated CPU screen)

This is a prospective small, synthetic actual-engine experiment, not a new
production default. No native MPS/CUDA, human activity, large model, or speed
claim. #554 official main `4f78e24ab5b1486b4835484d6ea2ac7ea219ce86` validated
pure eager CPU CSR and mask on nine CI jobs (36 cases, 180 paired samples),
with exact traces and state/restore. At actual outgoing event fraction
0.004032135009765625, stable mask qualified 0/9 fixed and 0/9 competitive; at
0.125, 8/9 fixed and 7/9 competitive. The high-activity result was not
universal; all previous results are development data, never held-out evidence.
The original receipt files are parsed CI markers, not original log bytes.

## Frozen hypothesis and rule (pre-outcome)

Both old branches emit the same canonical active original edge rows. A
mixed per-batch-row selector can spend only O(active source) on counting
actual outgoing edges, then select the existing mask method for high edge
activity or the original CSR expansion/sort for low edge activity. Reuse
the original CSR prefix starts/counts and the total in the low branch,
preserving index type, original ascending canonical summation, new flat
sums and separate chronological E/I delay-ring additions, including signed
zero and late delivery. It is not a global update skip, no threshold
learned/calibrated from the new workloads. Exact original source and
#554 stable-mask guard retained, plus explicit detached CSR ptr/order guard
checked at the same original static boundaries; all additional validation
and temporary selection costs counted. Existing cap, CPU-only FP32/FP64
admission and default unchanged. No memory saving claim.

Frozen threshold: choose mask iff `16*active_outgoing_edges >= total_edges`
with at least one outgoing event; otherwise use exact CSR or no selected
rows. The binary 1/16 (6.25%) is a predeclared coarse midpoint of the two
disclosed development fractions (~0.004 and 0.125; midpoint ~0.0645),
not a known crossover. Exact active edge count from CSR degrees, not
number/fraction of spiking source neurons. No post-outcome tuning.

Fresh seeds 20261229 through 20261232, synthetic 1,024 neurons and 16,384
original edge slots, eight clusters of 128, 128x64-degree hubs,
128x10-degree nodes, 768x9-degree nodes, precisely 75% within-cluster
directed edges, arbitrary shuffled original order, E/I from pre index
mod 5, delays 1–4, weight 0.25 nS. Held-out inputs and hashes from a
fixed PCG64 generator are frozen before correctness or performance.
Fixed and competitive tests use the same per-profile graph/drive.
Profiles: mixed hub vs cold equal-source-count pulses; mixed active burst
and quiet span; independent sparse and stress controls. Fixed timing
16 steps in two chunks of 8, 1 batch, FP32; competitive with real positive
and negative modulators and existing reference learning/budget. Report
actual emitted source and degree-weighted event counts from independent
chronological reference, not the injection schedule as activity.

## Frozen qualification

8 cases (2 rules x 4 fresh profiles). For each, three warmed prepared
paths CSR, mask, mixed, five rotating matched timing triplets, same full
two-chunk trace/validation boundary; all measured results must be exact
bitwise relative to independent chronological reference. Preparation and
actual disk checkpoint round trip/restore are separate mandatory checks,
not included in paired timings. Seed graphs, drive, reward, every raw
triplet, ratios, actual route counts and nonvacuity must be recorded.
No operator-only or pure NumPy timing can qualify. One CPU thread,
strict deterministic Torch, no local Torch install, default unchanged.

Each mixed case requires both CSR/mixed and mask/mixed ratio of medians
>=1.05, median paired ratios >=1.05, and at least 4/5 faster triplets
against each. Each sparse control requires both CSR/mixed median ratios
>=0.95; each stress control mask/mixed >=0.95. No wins requirement for
controls. Both routes must be present on actual mixed reference traces,
both E/I current nonzero, real changed weights in mixed/stress competitive;
sparse learning may be diagnostic. Invalid graph/source, parity failure,
nonvacuity failure, incomplete budget, missing samples or violated timing
gate gives no qualification; record negative and stop, never revise
threshold, workload or gate in response. Per-run soft budget 28 seconds,
small normal CPU CI only. No label or overall gate promotes any default.

## Local validation and current status

The preregistration JSON (SHA-256
`602a96388692a65838679615bd7112b6ac70d7193a07844db3fb4498bbbe2eea`)
contains all four frozen input hashes and schedule/degree facts; the
nine prior development marker receipt hashes, exact checkout/run/job
identities, conditions, ratios, wins and qualification outcomes are
preserved compactly for threshold provenance. The producer and plan are
pinned. The original complete prior marker receipts remain separately
preserved, not reproduced as new results.

Local bounded NumPy correctness only: five tests passed, including 864
random/frozen active-row selection checks, 300 ordered FP32 accumulation
and untouched negative-zero group bit checks, exact edge-threshold and
same-active-source-count branch checks, original receipt/frozen input
verification, and artificial-number tests of strict arithmetic and
incomplete-run refusal. **No new timings were collected.** NumPy host
proof does not establish actual Torch performance.

The five mandatory actual CPU tests are prospective and locally unrun:
four exact actual-engine unittest methods (degree threshold/order/E-I
signed zero; FP32/FP64 multibatch fixed/competitive state and disk
restore; late delivery and empty graph; original and extra static-layout
corruption refusal) plus one eight-case timing/restore screen. Its
preparation/restore checks use the already validated #554 helpers,
unchanged source pinned; actual route replay independently compares the
same chronological-reference emissions against the original CSR and
mask selection. Outputs are explicit case and summary JSON markers
including all raw triplets or failures, and an overall experimental
gate requiring **every** mixed and specialist control case. A timing
failure is reported negative, not a CI correctness failure, unless
actual parity, integrity or nonvacuity fails. Deadline/incomplete
runs cannot qualify. No actual Torch installation, GPU attempt or new
resource is requested here. Actual CPU CI must be inspected; no
production promotion or general latency/scale claim follows even if a
small CI screen qualifies.
