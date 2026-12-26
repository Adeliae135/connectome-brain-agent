# Exact 24-bit split keys beyond 65,536 sources

The earlier split kernel used a 16-bit source plane and 8-bit local palette
ID. Extend the upper byte to carry 0–4 high source bits, leaving 8–4 local
weight ID bits. Encode and reconstruct every original packed key exactly;
reject out-of-range source/ID domains, no weight approximation. Shader
reconstructs the source before reading its spike; relative group order and
all FP32 state/trace remain unchanged.

For the 131K graph the 17-bit source leaves seven local ID bits (128 distinct
IDs including padding). The matched regional64 profile still fits. The
generalized domain is not a claim that 1M neurons have been measured.

Use two-stage admission. Before building the CPU graph, retain the previous
full host+device construction reserve. From the immutable canonical target
indices compute exact padded block widths, enforce <=255 per row, and certify
the full slot count before any native layout allocation. Preserve every
other reserve and the full 68 bytes per **certified** padded slot, then
verify actual packed buffer length against the certificate. This replaces
a pessimistic bound for 255 slots per row with the actual checked graph
bound, not a lower per-slot safety factor. Refuse inadequate host/GPU
headroom. Use 512-step full analog, 128-step matched chunks, 65K and 131K,
independent exact comparisons and five paired measurements. No default
change or claim about speed or cognition before actual measurement.

## Actual free Metal results (PR #497)

macOS 15.8.3 ARM64, 3 logical CPUs, PyTorch 2.16.0, actual MPS.
Both 65K and 131K completed all checks and both activity conditions.
The controlled source 65,536 activated target zero, and full native
analog/spikes/checkpoint, dense reference and threshold validation passed.
No score qualified the speed acceptance rule; no default change.

| Neurons | Activity | Base steps/s | Split steps/s | Faster pairs |
|---:|---|---:|---:|---:|
| 65,536 | low | 1,301.82 | 1,275.75 | 3/5 |
| 65,536 | high | 1,109.48 | 1,148.41 | 3/5 |
| 131,072 | low | 666.34 | 645.02 | 2/5 |
| 131,072 | high | 594.85 | 591.04 | 2/5 |

131K certified 3,257,856 padded slots, original 2,097,152 edges.
Construction reserve 2,530,499,584 bytes, measured host availability
3,280,470,016 bytes. Key storage 13,031,424 to 9,773,568 bytes
(-25%) with unchanged exact local palettes (63–65 entries per block).
At 65K keys 6,509,056 to 4,881,792 bytes. These are native key
buffer sizes only, not total model memory. Byte-pinned reports are archived.
