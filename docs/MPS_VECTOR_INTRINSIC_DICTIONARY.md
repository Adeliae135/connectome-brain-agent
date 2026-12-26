# Exact aligned vector intrinsic dictionary

PR #488's scalar dictionary qualified for both 65K activity regimes.
Keep the checked count/ID guard and exact FP32 field values; rearrange
the ten field-major rows into per-class rows of twelve floats padded
with two zeros. Header is padded to a multiple of four floats; a
fresh contiguous zero-offset buffer aligns three float4 loads per
class. Validate field bits (including signed zero), header/IDs, and
reject noncompressing tables. All neuron arithmetic, graph, flags,
checkpoint and pending semantics are unchanged.

65K five-class dictionary buffer grows from 262348 to 262400 bytes;
the candidate changes source-level load layout, not measured hardware
transactions. Keep prior memory plan and add vector packing scratch.
Actual free public Mac 4K/65K fixed full FP32 analog 512/256 degree16
sparse/stress five matched trials, independent dense/native exact
reference, canonical restoration, flags and threshold checks. No
default changes or performance claim before actual qualification.


## Actual #489 outcome

Actual GitHub public macOS ARM64 MPS, torch 2.16.0, run 51936456076,
synthetic b2680c33f8d20e0506bd1a59cf87edb7ca955d17.
Fixed FP32 full analog 512/256 degree16. All native exact traces,
flags, checkpoint restoration and threshold checks passed with zero
spike mismatch.

| Neurons | Regime | Scalar steps/s | Vector steps/s | Gain | Wins | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 9804.82 | 10356.31 | +5.62% | 4/5 | yes |
| 4096 | stress | 12322.80 | 10930.01 | -11.30% | 2/5 | no |
| 65536 | sparse | 1948.86 | 1934.09 | -0.76% | 2/5 | no |
| 65536 | stress | 1571.92 | 1626.08 | +3.45% | 3/5 | no |

Keep scalar #488 for 65K. No default change. Exact raw reports
are byte-pinned in tests.
