# Exact split source and palette-ID key planes

Use #493 qualified block-local palette baseline. Only accept graphs
with at most 65536 source neurons and all local palette IDs <=255.
The packed key's 16-bit source becomes a little-endian uint16 plane,
followed by a byte local palette-ID plane in one native allocation.
Check complete original key bit reconstruction, unsigned boundaries,
signed int16 storage and zero-offset contiguous alignment. Shader
reads source per examined slot and ID only for actual active events;
same exact weight dictionary/group order/FP32 arithmetic and state.

Key bytes fall from 4 to 3 per padded slot; dictionary and pointer
storage remain identical. This is not total model memory or measured
physical transactions. Retain prior 64B per theoretical slot scratch
for sequential block layout and split, add 4B per slot for retained
previous key/plane. Refuse unsupported domains or memory pressure.

Actual free public Mac 4K/65K same regional64 graph as #493, fixed
FP32 full analog 512/256 degree16 low/high, five paired trials,
dense/native exact flags/checkpoint/restore and threshold. No default
or learning changes.

## Actual measurements (PR #494)

Free GitHub macOS ARM64 15.8.3, MPS, PyTorch 2.16.0, three logical CPUs.
Both sizes passed exact native spikes, analog, flags, threshold and restoration.
The raw reports are archived byte-identically in `evaluation/results/`.

| Neurons | Activity | Base steps/s | Split steps/s | Gain | Faster pairs | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4,096 | low | 3,246.58 | 4,762.30 | +46.69% | 4/5 | yes; noisy |
| 4,096 | high | 8,898.78 | 9,110.73 | +2.38% | 2/5 | no |
| 65,536 | low | 2,169.95 | 2,526.15 | +16.42% | 5/5 | yes |
| 65,536 | high | 1,817.58 | 1,898.14 | +4.43% | 3/5 | no |

Key storage 407,296 to 305,472 bytes at 4K, 6,509,056 to 4,881,792
at 65K; the exact local weight dictionaries are unchanged. No inference
or learning default changes. The result does not establish a general
hardware-independent speedup.
