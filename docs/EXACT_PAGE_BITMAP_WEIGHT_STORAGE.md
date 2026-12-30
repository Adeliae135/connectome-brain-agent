# Exact FP32 page-bitmap cold weight storage

Evaluation-only, bounded codec for immutable little-endian FP32 base bits and
independent exact learned values. This is not an engine adapter, online GPU
memory paging, quantization, learned-weight sharing, or default storage change.
The graph, immutable base, step, and namespace remain externally controlled.
The frame digest catches corruption; it is not authentication of a replacement
valid frame. All prior checkpoint integrity and admission checks remain needed.

## Representation

Up to 65,536 slots, 4,096 slots per page. Choose local dense FP32, sorted
sparse uint16 slot plus absolute uint32 bits, or a bitmap plus packed absolute
uint32 values by exact encoded size. Dense wins ties; sparse then bitmap.
A whole-field flat fallback wins exact size ties. The header binds immutable
base SHA-256, namespace, signed-compatible nonnegative step, and slot count;
ordered directory offsets and final digest delimit the frame. Decode checks
range, occupancy, final directory offset, local mode, strict slot order,
base-redundancy, bitmap pad bits and canonical whole-field re-encoding.

## Fabricated qualification

Basic and adversarial suites: 8 + 5 methods passed independently. Raw IEEE
signed zero and NaN payload storage is bit-exact (not an admission to an engine).
A separately frozen fabricated 65,536-slot field screen used clustered and
dispersed changes at 0, 1, 50, 80 and 100 percent; all ten round trips matched
exact raw bits. At exactly 52,428 changed slots, the actual framed bytes were
210,457 (clustered) and 218,137 (dispersed), compared with a 262,144-byte dense
FP32 payload: 19.72% and 16.79% less encoded field bytes. Including one complete
shared immutable base, the cold backing bytes are 472,601 and 480,281 versus
524,288, about 9.86% and 8.39% less. This is not process RAM reduction. The
encoder/decoder canonical witness temporarily allocate buffers; traced Python
incremental peaks are diagnostic, not GPU hardware or total RSS metrics.

Raw field screen evidence is retained in `evaluation/results/page_bitmap_weight_storage_screen_20261230.json`.

## Next gate

Before any proposed engine adoption: compare identical real nonzero learning,
exact checkpoint wire and bitwise restored continuation across both directions;
verify model identity, graph/admission invariants and corruption rejection;
measure actual engine peak RSS, retained memory, and paired end-to-end
continuation throughput including serialization/restore. Require at least
10% smaller framed field at 80% changes, no peak memory regression, and at
least 95% whole-continuation throughput against the unchanged baseline. A
passing codec-only screen does not meet these engine gates. No default or
large-scale memory claim.
