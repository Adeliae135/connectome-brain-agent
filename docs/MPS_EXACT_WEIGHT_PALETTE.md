# Exact heterogeneous fixed-weight palette in packed Metal keys

Extend #490's uniform-only case to exactly repeated nonuniform FP32
values. Use the #488 scalar intrinsic dictionary as baseline for
both paths. Existing checked per-target group-end ranks already
specify the delay/polarity groups, so the candidate reuses the unused
high key bits for a byte palette ID, preserving the low 20-bit source.
Check all padded-slot FP32 bits including signed zero, finite and
nonnegative. Reject more than 256 unique values; no quantization.
Reconstruct every original padded weight bit and source ID exactly.
The ordered group accumulation uses the original value and arithmetic.

Benchmark a deterministic **nonuniform** seven-value graph, including
signed zero, 4K/65K degree16 fixed full FP32 analog 512/256 low/high,
five paired samples, independent dense/native exact flag, threshold
and restore proof. The packed key length and group metadata stay
unchanged; native weight buffer is observed padded slots times four
versus 28 bytes. That is not total model memory or physical bandwidth.
Retain previous admission plus conservative worst-case palette
construction scratch (40 bytes per possible padded slot). No default,
learning or biological capability claim.


## Actual #491 outcome

Actual GitHub public macOS ARM64 MPS, torch 2.16.0, run 51938865985,
synthetic 5aa038fbc13848dbf5aa8a5db101898667056ca5.
Fixed FP32 full analog 512/256 degree16, seven exact nonuniform
weight values (including signed zero). All native exact traces,
flags, canonical restoration and threshold passed with spike mismatch 0.

| Neurons | Regime | Scalar steps/s | Palette steps/s | Gain | Wins | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 11638.01 | 11935.52 | +2.56% | 4/5 | no |
| 4096 | stress | 8090.40 | 7815.46 | -3.40% | 2/5 | no |
| 65536 | sparse | 1784.69 | 1897.26 | +6.31% | 3/5 | no |
| 65536 | stress | 1474.07 | 1800.24 | +22.13% | 5/5 | yes |

Native weight buffers 407296 and 6509056 to 28 bytes; not total
memory. 65K stress 331 silent steps, 1312 empty valid delay pairs,
187695104 candidate key visits; other rows use prior counts.
No default change. Exact raw reports byte-pinned in tests.
