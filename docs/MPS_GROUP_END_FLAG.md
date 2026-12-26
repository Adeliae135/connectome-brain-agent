# Optional checked per-target group end ranks

The previous native emission flag skipped history/weight reads for
globally silent emitted timesteps, but still traversed every packed key.
PR #483 observed 341/512 zero-emission steps and 1352/2028 valid
delay-step pairs empty in its deterministic conditions. The speed
candidate was not qualified. This experiment attempts to eliminate
whole empty groups' key visits, not to repeat the same read elision.

The existing SELL layout has stable target, delay/polarity group and
original edge order. Compute cumulative end ranks per target and group
from the original graph. Bounds must exactly cover every original row.
Store this private int32 table instead of the original per-target
degree; retain original ptr, packed keys and weights. Iterate groups in
the same ascending order; each present group always performs its
original seed addition, including +0 for an empty event group. If the
global emitted flag is zero or the emitted time is outside the chunk,
jump directly to the checked end rank without loading any packed key.
Active groups visit exactly the original rank order and use unchanged
arithmetic. Pending reconstruction shares this logic and existing seed.
No canonical shape, graph, numerical precision, learning or default
change. Stateful flags remain private; 1..8 checked delays.

Use CPU tests to validate every real packed key belongs to its recorded
group and confirm reversible shader transforms. Require actual Metal
flag equality, near-threshold, signed-zero weight and pending restore
tests, including empty rows. Compare original single-pass SELL vs
group-end+flag on same degree16 4K/65K fixed FP32 full trace with 512
steps, 256 chunks, low/high activity and five matched runs. Preserve
exact native and independently streamed dense reference checks at each
boundary. Original construction and trace-reserve formulas retained;
add explicit group table/temporary reserve and flag reserve.

Record actual per-step flags plus exact per-delay edge counts. Calculate
logical packed-key visits skipped for valid empty emitted groups and
invalid chunk times. This is only step-kernel logical work, not measured
memory transactions, total FLOPs, neuron evaluation savings, or constant
scaling. The extra metadata may cost more than it saves. User-visible
throughput is always actual, not inferred from the skipped count.
