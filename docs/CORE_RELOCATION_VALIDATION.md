# Core relocation validation

A pure package move does not imply a speed improvement. The existing matched
real-time profile still runs all 32 workloads on each configured runner,
checks full spike/trace and checkpoint parity, compares activity, connectivity,
workload and environment, and reports finite timing results.

Performance-changing PRs retain the original strict scalar-read reduction
requirement for pair, reward and competitive learning and nonincrease for
fixed-weight execution. A separate exact-relocation policy is selected only
when the Git tree audit proves every removed implementation has a byte-identical
blob at its new location, compatibility aliases match their explicit template,
new package initializers are inert, and no unrelated implementation has changed.
An unknown or modified implementation selects the original stricter
performance gate. The relocation policy requires measured **exact scalar-read
equality** in all eight instrumented workloads on the same runner; it rejects
unavailable counts, any changed count (up or down), invalid timings and parity
or checkpoint failures. No performance-improvement claim is made for a move.

The original #515 comparison on CPU and Metal passed full reference parity
with zero spike mismatches but rejected equal scalar counts under the
performance-improvement gate. CPU counts were 12/15/20/23 and Metal
16/35/40/43 per mode, equal across both circuit scales and both measured
profiles. This motivates the separate, source-verified equivalence check;
it does not excuse a performance regression or weaker scientific criteria.
The whole matched benchmark is rerun after the correction.
