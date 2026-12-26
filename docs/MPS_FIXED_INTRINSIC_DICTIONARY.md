# Exact fixed Metal intrinsic parameter dictionary

Move from tiny emission flags to the ten intrinsic AdEx field loads
per neuron per step. Reuse the existing exact FP32 bit dictionary
helper from native Metal learning. The packed fixed #485 baseline is
unchanged except for parameter access. The native buffer contains a
numeric FP32 count, exact numeric FP32 row IDs (0..4095), then the ten
field-major dictionary rows. IDs are exactly representable numbers,
not subnormal bit casts. Validate full bit reconstruction including
signed zero, reject nonfinite and noncompressible tables, and check
ID/count bounds before native lookup.

The synthetic five-class workload has a logical native parameter
table of 40*N bytes versus 4*(1+N+50) bytes (65K: 2,621,440 vs
262,348 bytes). Canonical model fields remain intact; this is not
total model memory or physical bandwidth. Retain original conservative
admission and add 1KiB/neuron for dictionary construction/verification.
No changes to arithmetic, synapses, checkpoints, flags or defaults.

Actual 4K/65K full analog fixed FP32, 512 steps / chunks of 256,
degree 16, sparse/stress, five matched trials, exact dense/native
reference, canonical restoration, flag and threshold validation.
Use only free public Mac runners. No speed claim before measurement.
