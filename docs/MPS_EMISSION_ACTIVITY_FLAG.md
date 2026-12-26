# Optional exact global emission activity flag (fixed inference)

The prior matched scale benchmark #482 confirms that fixed-weight
throughput is not independent of total graph size. The existing
single-pass SELL still visits packed keys and reads source spike history
for every valid delay/polarity group, even if no neuron emitted in that
timestep. Existing sparse tensor/cohort prototypes regressed; this
experiment keeps all arithmetic and data traversal order intact.

The candidate allocates one private zeroed int32 per timestep within
each native chunk. The unchanged binary spike output is accompanied by
an atomic store of 1 only when a neuron emits. Each incoming group
already checks its emitted timestep; use the stored activity bit at
that existing group boundary, omitting individual source-history
reads when it is zero. Completed dispatches precede future delayed
reads. The pending reconstruction shares the same flag buffer and
original seed handling. All existing group-to-seed additions remain in
original order, including +0; exact active sums, output and checkpoint
format are unchanged. Gate all inputs to the existing fixed-weight
contract and 1..8 checked delays. The flag is private, not a replacement
for canonical spike history. The tested path uses four delay steps.

The extra zero initialization and atomic stores may reduce throughput,
especially during bursts. No default promotion or claimed speed gain
before actual measurements. The kernel still visits packed keys, so
this is not graph-size-independent sparse execution.

Test identical flags against the full spike output on actual Metal,
including separated bursts, silent steps, pending carry, canonical
restoration, near-threshold conditions, and empty incoming rows. Exact
native traces and every boundary state must match the baseline.

Free public GitHub Mac runs compare 4,096 and 65,536 neurons, degree16,
fixed FP32 full analog, 512 steps and chunks of 256, sparse/stress,
five paired timings. All exact previous independent reference and
memory checks retained; add a 2,048-byte logical reservation for two
chunk flag buffers. Record actual zero-emission steps and valid versus
empty delay-step pairs, not measured memory transactions or graph
group counts. Any refused conditions have no timing.

## Actual result, 2026-12-26 (PR #483)

[Run 51928751630](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51928751630)
tested exact source `594270d4b310a309ae348b41692b1b48889bec9f` (tree
`87b3c4b56157df6c6ce734b34c5fd7f4f5e3272e`), synthetic
`a9848bd3548a238d27f5712452493bdfb7a7d6bd`. Free actual MPS, Apple
ARM64 macOS 15.8.3, three logical CPUs, PyTorch 2.16.0. Full analog,
fixed FP32, 512/256, degree16. Both conditions per size passed full
independent and exact native trace, checkpoint/restore, flag equality
and threshold criteria. All recorded zero-emission steps: 341 of 512,
1352 of 2028 valid delay-step pairs empty (66.67%).

| Neurons | Regime | Base steps/s | Flag steps/s | Faster pairs |
| ---: | :--- | ---: | ---: | ---: |
| 4096 | sparse | 11060.17 | 9251.53 | 0/5 |
| 4096 | stress | 11112.80 | 10900.53 | 1/5 |
| 65536 | sparse | 1582.46 | 1701.04 | 3/5 |
| 65536 | stress | 1478.31 | 1510.17 | 3/5 |

All four failed the minimum gain and/or repeatability gate; base
selection retained. The 65K sparse median throughput +7.49% (paired
median +1.55%) alone is insufficient. No default change. Original
reports retained under
`evaluation/results/metal_activity_flag_sell_{4096,65536}_qc.json`
and SHA-pinned strict validator test. Next evaluate checked group end
ranks to skip the entire packed key traversal for empty emitted groups,
while retaining the exact sum order.
