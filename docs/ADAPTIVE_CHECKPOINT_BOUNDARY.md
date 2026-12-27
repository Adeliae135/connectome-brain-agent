# Adaptive FP32 weight materialization at the original CPU checkpoint boundary

**Status:** new isolated test-only harness, synthetic NumPy proof executed,
actual adaptive CPU continuation probe **not executed locally**. No runtime,
checkpoint schema, model default, trace algorithm or device backend changed.
No actual adaptive CUDA/MPS or SSD performance observation. Do not add its
mandatory CI test to any branch missing the reviewed adaptive dependency.

## Exact prerequisites

- Main after merged #538:
  `5c2a30fa9899139ab7b601b8d06a889ca5b839ee`.
- #538 original bridge/proof code:
  `scripts/procedural_checkpoint_bridge.py` blob
  `3955750cd641716b5d35617e313f338b4ab270a8`,
  `scripts/procedural_connectivity_proof.py` blob
  `4ed87c7163a0d342b087e2f433b02b7ce8269646`.
- Original #538 discoverable CPU test blob
  `5ca08d81ebc892b95754614862f8d5a5627de343`.
  GitHub run 52084795002 independently reports success on Ubuntu 3.11,
  Windows 3.11 and macOS 3.11. That is **prior unchanged bridge**
  evidence, not a result of this harness.
- All 22 existing bridge source pins (21 core/compatibility plus the
  generator proof) match this exact #538 main.
- Staged adaptive branch head
  `79bc7261c9b8a25d7b517211e200858f05be7520`,
  `evaluation/adaptive_exact_field_storage.py` blob
  `52a5506477135a568e10d0d209d66cee5c010555`.
  This file must be present in the reviewed integration checkout and
  is not assumed to be merged. The test checks its literal blob.
- The prior read-only audit was recovered unchanged: manifest SHA-256
  `81f4a64d47d6b3582873136e8f46edca7faf46c3354fb2cee06ef3e604ec64d8`;
  its exact local reference archive is separately retained, not a
  replacement report or new repository dependency.

The #538 original bridge source and all its validation functions remain
unmodified. The new file imports those original functions and the
separate adaptive proof. It does not replace their policies, schemas
or learning rules. Source pins fail closed on changes. Before integrated
Windows validation add an explicit
`evaluation/adaptive_exact_field_storage.py -text` attribute if not
already present, by minimal append to the **then-current** attributes,
so automatic CRLF conversion cannot falsify the pinned source identity.
Do not overwrite unrelated existing attributes.

## Boundary under test

The independent helper operates on the actual original validated
weight field only. It binds exact generated topology, ordered graph
digest, engine fingerprint, batch/shape, immutable FP32 base digest
and logical step. Stable flat IDs retain batch/source/slot ordering in
the verified canonical graph. Unsupported dtype, topology, shape,
domain, step or namespace is rejected; no implicit conversion to
FP32 or fallback engine is introduced.

1. Original v1 encoder checks finite FP32 weight domain and immutable
   inhibitory bits before the helper builds either of the two staged
   adaptive `PackedField` weight representations (forced
   resident sparse and dense modes as correctness cases; not inferred
   performance selection). Both use absolute IEEE word bits.
2. The helper requires at least retained field bytes plus one canonical
   dense weight payload (4 bytes/slot) at the boundary. This is a **packed
   coexistence lower bound, not a real allocator or peak-RAM cap**.
   Refuse an insufficient cap before canonical value enumeration,
   leave the original immutable payload intact, then admit an adequate
   cap and materialize an independent canonical FP32 array. Actual
   base regeneration, Python/NumPy/Torch scratch, all checkpoint
   copies, serializer buffers and backend allocations are additional.
3. Replace only the original weight tensor in an independently copied
   canonical section envelope. Require full bitwise tree equality to
   the original sections before calling the **unchanged** v1 bridge.
   Its own strict 8*M versus 4*T payload choice decides serialized
   sparse/dense mode regardless of resident mode. Require exact v1
   metadata, bytes, hash and bitwise changed count. No adaptive packed
   wire bytes are substituted into the v1 record. All traces, pending
   delays, membrane state, history, logical step, ordered identity and
   pair/three-factor eligibility presence remain exactly the original.
4. For the actual proof only, save/load through the original
   `BrainStateManager` (temporary local correctness checkpoint),
   decode the original v1 format, restore using actual
   `HeterogeneousCircuitState.from_sections(..., expected_logical_step=...)`
   and continue unchanged engine dynamics. Require all chronological
   voltage, adaptation, spike, separate E/I-current and final complete
   state bytes to match uninterrupted execution, and the restored
   input checkpoint to remain unchanged. No lazy state substitution.

## Executed synthetic checks

```sh
python -m scripts.adaptive_checkpoint_boundary_probe
```

In a local isolated checkout with byte-exact copies of the three pinned
proof sources, NumPy was available and Torch was not. **5/5 synthetic
tests passed**. All 31 valid changed-count cases in the T=42 batch-two
bridge fixture were tested under both resident representations (2,604
weight positions across 62 cases) through canonical v1 packing and
unpacking; all complete synthetic section trees and v1 payload bytes
matched. All 62 insufficient packed-coexistence cases refused, and an
additional independent enumeration trap verifies refusal before
canonical value traversal. Signed zero, independent copy/no alias,
wrong shape/dtype, graph order, binding, step and immutable-base
mismatch, invalid admissible weight-domain words, and direct indexed
wire substitution with a recomputed checksum were tested. At changed
counts 19 and 20 the lower-byte resident selection differs from
v1's canonical transport choice, by design.

Local unittest discovery listed five fixture tests and one mandatory
actual CPU test; the latter was **not run**. No Torch dependency
installation, real engine step, actual new serialized file-byte count,
continuation result, learned-state occupancy or memory/performance
measurement was performed for this new integration layer.

## Mandatory proposed actual CPU regression

After both isolated proofs are reviewed and the exact adaptive source
is present alongside #538's original bridge and core:

```sh
python -m unittest discover -s tests -p test_adaptive_checkpoint_boundary.py -v
# Direct equivalent probe (actual CPU only)
python -m scripts.adaptive_checkpoint_boundary_probe --engine-probe
```

`TestAdaptiveCheckpointBoundaryActualCPU` has no skip-if-Torch-missing
escape: dependency absence is a failed actual check. Only the explicit
standalone fixture command above is used locally without Torch. The
CPU probe locally sets single-thread execution then restores the
previous thread count.

It reuses #538's actual 13-neuron/39-edge generated/materialized
graph, batch two, FP32 CPU, 48-step pulse schedule and signed
reward/zero windows for existing pair STDP and three-factor STDP
with competitive budget. It independently verifies graph materialization,
binds the same configuration fingerprint and exact source topology for
each rule, and uses the original runtime simulator. There are five
split checkpoints for each learning mode. Each split exercises both
forced resident representations (five sparse and five dense resident
cases per rule, 20 complete cases total), including actual
materialization cap refusal and unchanged canonical decode.
Neither original transport mode is forced: report which v1 mode
actually follows the learned bit-change count. Require learned
changes at at least one split, arrival/post/history, pending E and I
events and, for reward learning, eligibility. Budget is configured
and original learner validation retained; no additional assertion of
budget activation or a specific occupancy is invented.

Each case verifies exact canonical weight bytes (4*2*13*3 = 312 for
this fixture), a nonempty nonweight tensor payload, the original
v1 byte accounting (canonical checkpoint tensor bytes minus weight
bytes plus v1 payload bytes), and that packed-coexistence refusal
and agreement between both resident paths are nonvacuous. The
actual test would save and reload both canonical and v1 snapshots
through the original manager, report their positive serialized
payload byte counts per split, and resume the original state exactly.
These counts are file-format observations only, not actual memory,
latency or transfer performance. The original state and runtime
defaults are unchanged.

If this new actual probe fails, leave integration unmerged and
diagnose independently. Do not weaken source/weight/checkpoint
validation, replace actual engine execution with a synthetic stand-in,
or interpret the prior #538 success as success of this new layer.
