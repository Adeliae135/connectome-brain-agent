# Exact shared delay activity flag for packed Metal SELL

PR #485 reduced rank table storage by 75% and qualified in both 65K
activity regimes. The packed rank layout is unchanged here. For each
delay, extract the two polarity endpoints from one 16-bit pair, skip
both if empty, and for a present delay, read its immutable emitted-time
activity flag once. Preserve separate nonempty polarity group sums,
including the original ordered +0 additions for inactive groups. The
active arithmetic order, keys, weights, state, checkpoints, pending
reconstruction, FP32 precision and defaults remain unchanged.

The candidate reduces source-level atomic loads from one per present
polarity group to at most one per present delay; not a count of physical
GPU transactions. Two delay words and all logical key visits are
unchanged. The prior conservative memory admission is retained.

Actual free public GitHub MPS, 4K and 65K degree 16, fixed full FP32
analog traces over 512 steps in 256-step chunks. Five paired trials in
sparse and stress settings, independent dense reference, exact native
parity, flags, threshold and checkpoint/restore. Do not select a path
on unqualified performance or change any defaults in this experiment.


## Actual #486 outcome

Actual GitHub public macOS ARM64 MPS, torch 2.16.0, run 51932868050,
synthetic 57e8868791688f32705689d175a60963647cb04d.
Fixed FP32 full analog 512/256 degree16. All native exact traces,
flags, checkpoint restoration and threshold checks passed with zero
spike mismatch.

| Neurons | Regime | Packed steps/s | Paired steps/s | Gain | Wins |
|---:|---|---:|---:|---:|---:|
| 4096 | sparse | 11553.66 | 10072.90 | -12.82% | 1/5 |
| 4096 | stress | 10625.14 | 12998.95 | +22.34% | 3/5 |
| 65536 | sparse | 2172.74 | 2305.89 | +6.13% | 3/5 |
| 65536 | stress | 1855.04 | 1766.87 | -4.75% | 1/5 |

None qualified (minimum +5%, at least 4/5 paired wins); default and
baseline remain unchanged. Exact reports are byte-pinned in tests.
