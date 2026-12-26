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
