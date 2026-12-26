# Exact block-local weight palette beyond global 4096 distinct values

Use a lossless 12-bit palette per 32-target SELL block. Append local
palette offsets after the original block pointer (including empty
blocks); preserve low 20-bit source IDs, group ranks, exact FP32
weight bits and original arithmetic. Reuse checked wide palette
packing for each block and revalidate every padded source and weight
bit against the concatenated dictionary and offsets. Each block must
fit <=4096 unique padded values; reject rather than quantize.
Canonical state, learning, flags and default unchanged.

Matched synthetic regional nonuniform weights (up to 64 local
classes per block; >4096 global original values) versus #488 scalar
intrinsic baseline. Source key bytes unchanged; report actual
dictionary bytes plus extra pointer bytes, not total model memory
or physical bandwidth. Retain conservative admission, extra
worst-case construction scratch 64 bytes per theoretical slot.
4K/65K degree16 fixed FP32 full analog 512/256, low/high, independent
dense/native exact, flags, restored canonical checkpoints and
threshold, five paired trials on free public Mac. Preserve explicit
refusals. No speed claim before actual qualified measurements.
