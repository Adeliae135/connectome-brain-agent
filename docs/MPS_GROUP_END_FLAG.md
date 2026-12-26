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

## Actual result, 2026-12-26 (PR #484)

[Run 51930154467](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51930154467)
tested source `1ece2b1a5383fb540f57318af467fceef4d945a1` (tree
`9e877948768d3b585a9025e14d73b65316ed5464`), synthetic
`485784fff2cc12733bd5878c27582604165d2dc7`, free actual MPS,
macOS 15.8.3 ARM64 3 logical CPUs and PyTorch 2.16.0.

| Neurons | Regime | Base steps/s | Group-end steps/s | Qualified |
| ---: | :--- | ---: | ---: | :--- |
| 4096 | sparse | 13417.34 | 14000.18 | no |
| 4096 | stress | 11285.64 | 13105.86 | yes |
| 65536 | sparse | 1944.84 | 2003.23 | no |
| 65536 | stress | 1536.48 | 1528.50 | no |

All four actual full-trace independent/dense checks, exact native
checkpoints, restored continuations and actual flags passed; zero spike
mismatches. Both 65K regimes have 536,870,912 baseline logical step-key
visits, 354,418,688 empty valid-time visits avoided, 5,242,880 invalid
chunk-time visits avoided, and 177,209,344 candidate visits. This is
67.0% fewer **logical step-key visits**, excludes pending reconstruction
and is not measured GPU memory transactions. The 65K sparse throughput
improves 3.00% (four of five pairs), below the 5% gate; stress slightly
regresses. 4K stress improves 16.13%, five of five, but other conditions
are not qualified. No general/default promotion. Extra group-end table
2,097,152 bytes at 65K. Byte-pinned reports in
`evaluation/results/metal_group_end_flag_sell_{4096,65536}_qc.json`.
