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
