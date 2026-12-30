# Opt-in exact FP32 page-frame checkpoint boundary

Additive evaluation-only adapter. The canonical runtime, checkpoint manager,
model schema, graph and restore path remain unchanged. The checkpoint boundary
packs a single CPU FP32 weight tensor into a distinct `weights_page_bitmap_v1`
contiguous CPU uint8 tensor. It uses the exact #614 bit codec; no raw byte object
outside the manager's supported primitives/tensors is persisted.

The original procedural bridge validates graph binding, configuration, step,
finite-domain learned weight constraints and immutable inhibitory weights.
The page frame independently binds namespace, immutable base, step, slots,
integrity digest and internal canonical layout. Restore converts to the original
canonical `weights_nS` tensor and calls the unchanged guard. It must then use
the ordinary runtime restore path. No engine or default hook is provided.

Explicit named weight-buffer admission counts the canonical/source/base/frame
backings, rejects oversize/ambiguous formats before frame copy or graph
construction, and is a limited accounting boundary. The process also includes
graph generation, original V1 validation scratch, nonweight section copies,
serialization and Python/Torch overhead. Do not infer live RAM or peak RSS
reduction from the named buffer formula or serialized bytes.

Fabricated tests cover sparse/bitmap/dense/flat frames, exact manager envelopes
and state, original V1 control, alias protection, budget refusal, malformed
shape/backing, graph/step mismatch, rehashed inner corruption and manager outer
checksum, and the original FP32 weight-domain gate. These are separate from an
actual engine continuation benchmark. Local source syntax checked only: Torch
is absent in the Dot sandbox. Fresh ordinary CI is required for actual tests.

Next: separately freeze and execute a tiny actual nonzero-learning
continuation fixture comparing the canonical and V1 paths and page boundary
under identical model/checkpoint identity, restoration and nonweight exact
bits. Report serialized bytes, retained logical buffers, per-process peak RSS
and matched continuation throughput separately. No live-memory or speed claim,
default promotion, or large model extrapolation from this adapter alone.
