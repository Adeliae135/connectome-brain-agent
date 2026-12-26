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
