# Bounded page-frame reader (correctness-only)

This opt-in standard-library reader screens the existing exact FP32
page-frame format, without changing the storage codec, checkpoint
adapter, runtime, graph semantics, or defaults. The reference codec is
pinned at blob `3ac9540d4adcba46d52675a29fcd9f7546f8dd10` on main
`84b487eeb23ae25ee6a7af21c558ddd7e2b09892`. The existing scoped
Git attributes preserve those source bytes on Windows.

The original decoder reconstructs a complete weight field and
re-encodes its canonical frame before returning the field. The isolated
reader validates the whole frame first: length, SHA-256, base and
namespace binding, step, ordered directory, local canonical costs,
sparse uniqueness and non-redundancy, bitmap occupancy and padding,
dense occupancy, and strict flat/paged choice. Admission must succeed
before the iterator is constructed; malformed later pages cannot cause
partial output. The reader then materializes one immutable page at a
time, with no reference full decode or full encode call.

The named page backing scratch limit is
`8 * min(4096, slots)` bytes (mutable page and immutable page result).
For 65,536 slots that is 32,768 bytes. The entire immutable base and
frame remain resident. Python object/allocator overhead, consumer-held
pages, destination buffers, and other state are excluded. This is a
named backing bound, not a measured RSS, GPU/SSD traffic, speed, or
live-engine memory result. Existing domain/finite state and checkpoint
admission guards remain independently required before engine use.

Local isolated stdlib fixtures passed all six tests, comparing exact
reference bits for clustered and dispersed changes, partial pages,
signed zero and NaN bit patterns, and immediate refusal of malformed
late-page records, masks, digests, binding, and noncanonical modes.
Actual repository-wide three-platform CI is required before merging.
No default promotion, hardware test, or large model claim.
