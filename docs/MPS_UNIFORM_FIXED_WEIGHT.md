# Exact uniform FP32 synapse value for fixed inference

Use #488 scalar intrinsic dictionary (not unqualified #489 large-scale
vector candidate). The synthetic fixed graph has one exact FP32
synapse value (0.25). Check all original graph weight bits, including
signed zero, finite and nonnegative, before accepting the uniform
profile. Reject nonuniform or empty weight vectors. Keep canonical
graph, packed ordered keys, group-rank layout and original arithmetic;
replace the private padded SELL weight array with one scalar. The
shader reads the scalar once per target and retains the exact active
multiply/group addition order. Padding slots are never visited.

Native weight buffer bytes change from observed padded slots times 4
to 4 bytes, not total model memory; no claim about physical bandwidth.
Retain prior memory plan plus bit-comparison scratch. This deliberately
applies only to uniform fixed-weight graphs, not learning or arbitrary
biological connections. Actual free public Mac 4K/65K degree16 fixed
FP32 full analog 512/256, sparse/stress five paired trials, independent
dense/native exact reference, flags, checkpoints and threshold. Test
signed zero and nonuniform rejection. No default changes.


## Actual #490 outcome

Actual public macOS ARM64 MPS, torch 2.16.0, run 51937586321,
synthetic d5d2b7aa20a8fd6f20a887dd323c7434a4e55e5e.
Fixed FP32 full analog 512/256 degree16, uniform 0.25 weights.
All native exact traces, flags, checkpoint restoration and threshold
checks passed with zero spike mismatch.

| Neurons | Regime | Scalar dictionary steps/s | Uniform steps/s | Gain | Wins | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 8787.42 | 8726.01 | -0.70% | 2/5 | no |
| 4096 | stress | 7706.23 | 7433.67 | -3.54% | 1/5 | no |
| 65536 | sparse | 2181.74 | 2062.60 | -5.46% | 2/5 | no |
| 65536 | stress | 1648.68 | 2004.40 | +21.58% | 5/5 | yes |

Weight buffers 407296→4 and 6509056→4 bytes for 4K and 65K;
not total memory. No default change. Only exact uniform graphs.
