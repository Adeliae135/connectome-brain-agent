# 262K sustained fixed inference with smaller live tiles

The #498 262K/4.19M circuit constructed successfully, reproduced 116,508
threshold spikes with zero error, but refused sustained 512-step inference
because host headroom was approximately 368 MB short. Reuse the exact
streamed benchmark and identical graph/input/horizon, reducing the
native chunk 64→32 and reference tile 32→16 only. This cuts actual live
input, full analog trace and independent dense tile dimensions, retaining
the same per-position memory factors and every graph/slot reserve.

The compact benchmark is a separate isolated process with scoped
experimental constants restored on exit or error. No runtime changes,
no defaults. Exact CPU/MPS input proof, complete analog/spike/flags,
checkpoint restoration/threshold, five paired timings and explicit
memory refusal remain required. Do not compare raw speed against
different chunk sizes as a matched gain. This run seeks a validated
sustained throughput at 262K, not a claim of improved speed.

Initial run 51950732008 timed out at 35 minutes. The untouched partial
artifact is retained in evaluation/results/metal_streamed_fixed_compact_262144_partial.json
(SHA256 316078d661bfbdda0c86f97dc1b182beb0f28e9d9c032e83e3e9c3765e89dbd9).
The completed sparse row is structurally valid (450,130 spikes, exact
analog/spike/checkpoint/threshold; 96.3445 to 102.7053 steps/s, 4/5 pairs).
Stress did not complete; the run remains incomplete and cannot pass the
full validator. Split sparse and stress into independent public Mac
jobs, each with the same 512/32/16 and complete checks, 45-minute limit,
and no cross-regime speed inference. Both jobs must succeed and each
artifact must validate its explicitly requested regime before merge.

Final split jobs run 51955189198: both complete on real MPS, 15 actual
tests passed per regime. Exact 262144 neurons, 4194304 edges, 512/32/16,
134217728 inputs and full outputs per regime. Threshold 116508, zero
spike/analog/flags/checkpoint errors. Sparse: 96.5333 → 96.5384 steps/s
(3/5, +0.0052% median throughput). Stress: 88.2110 → 94.8032
(4/5, +7.47% throughput but paired median +2.56%). Both fail the
full speed adoption gate. No runtime defaults changed. The earlier 102.7
partial sparse speed was not reproduced in final split trials.
Raw complete reports pinned in evaluation/results with SHA256 validation.
