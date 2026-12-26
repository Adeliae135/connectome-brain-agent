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
