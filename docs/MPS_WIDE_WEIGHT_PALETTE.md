# Exact 4096-value fixed weight palette

Extend the exact #491 eight-bit palette to all 12 unused high packed
key bits. The source remains low 20 bits; explicit signed int32 raw
representation preserves bit 31. In Metal use an unsigned bitcast
before source mask and shift, retaining original rank group order,
FP32 weight values and arithmetic. Validate all original padded
FP32 bits, reject >4096 unique weights, invalid/nonfinite/negative.
No quantization. Test all 4096 IDs including negative stored words.

Use #488 scalar intrinsic dictionary baseline and an independently
matched nonuniform graph with all 4096 FP32 values. Each value is
exactly representable, including +0 and -0. Native weight array
reduces from observed padded slots times four to 16384 bytes, not
total model memory or physical bandwidth. Keep prior admission with
added signed unpack/packing scratch (56 bytes per theoretical padded
slot). Explicit refusal if insufficient. Actual public free Mac 4K
and 65K degree16 FP32 full analog 512/256 low/high, five paired trials,
dense/native exact flags, threshold and checkpoint/restore. No default
or learning behavior change.
