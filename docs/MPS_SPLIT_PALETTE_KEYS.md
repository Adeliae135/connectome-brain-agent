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
