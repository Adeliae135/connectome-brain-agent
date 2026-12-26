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
