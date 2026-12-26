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


## Actual #493 outcome

Public macOS ARM64 MPS, torch 2.16.0, run 51941261781, synthetic
18b812ad9713651fb8703da752eebd84c7c23444. Regional 64-value blocks,
fixed FP32 full analog 512/256 degree16. Every actual row passed
native exact flags/checkpoints/threshold; zero spike mismatch.

| Neurons | Regime | Scalar steps/s | Block palette steps/s | Gain | Wins | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 10176.26 | 11106.64 | +9.14% | 4/5 | yes |
| 4096 | stress | 11364.26 | 11640.24 | +2.43% | 3/5 | no |
| 65536 | sparse | 2193.33 | 2379.12 | +8.47% | 4/5 | yes |
| 65536 | stress | 1551.08 | 1796.99 | +15.85% | 5/5 | yes |

4096 case 8189 global distinct weights; dictionary33268 bytes plus
516 extra offsets vs407296. 65536 case 131027 global unique weights,
dictionary532300 bytes plus8196 offsets vs6509056. No default
change. Raw reports byte pinned.
