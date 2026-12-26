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
