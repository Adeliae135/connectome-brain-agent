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


## Actual #492 outcome

Actual GitHub public macOS ARM64 MPS, torch 2.16.0, run 51940244039,
synthetic 914e6db445ce7d64aacee3894d0d179fe6c30316.
Fixed FP32 full analog 512/256 degree16, all 4096 exact weight bits
including signed zero. All native exact traces, flags, canonical
restoration and threshold checks passed, zero spike mismatches.

| Neurons | Regime | Scalar steps/s | Palette steps/s | Gain | Wins | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 10991.63 | 10153.07 | -7.63% | 2/5 | no |
| 4096 | stress | 7641.75 | 9960.66 | +30.35% | 3/5 | no |
| 65536 | sparse | 2314.84 | 2497.89 | +7.91% | 5/5 | yes |
| 65536 | stress | 1589.50 | 1903.57 | +19.76% | 5/5 | yes |

Native weight array 6509056 to 16384 bytes at 65K, not total model
memory. No default change. Exact raw reports byte-pinned in tests.
