# Verified immutable binding lifecycle: independent CPU checkpoint experiment

## Verdict and scope

This is a separate opt-in proof, **not** runtime adoption, a production
checkpoint policy, actual engine inference throughput, biological
validation or a GPU/SSD benchmark. It follows the negative one-shot
frozen-vector experiment: avoiding only Python slot enumeration was
not sufficient when repeated original graph regeneration dominated.
The new candidate eliminates **redundant** immutable-base regeneration
at the intermediate boundary while retaining the original full
`encode_weights` validation at both canonical origin and output.

Based on exact #540 merged
`f3734e103cba0e71e4047dbbb5cdfd5043b2485b` (these relevant
source blobs unchanged at #541 merged
`d32d374525afc0d0d204d3ac016943aed24d6cfe`), and independent
vectorized-proof branch head
`01c57ff633e3fe12a3a4c5d552f15105cf45b5a4`:
`scripts/adaptive_weight_materialize_vectorized.py` blob
`c9883f52c7a265ad39274f614abc4504ea0485a3`.
The vectorized proof and all its original bridge/proof/adaptive/
boundary source pins must be present unchanged; this packet is not
intended for discoverable CI on a branch lacking them.

## Explicit ownership and invalidation

The candidate owner is a narrow local CPU proof; no global cache or
original source monkeypatch.

1. Admission executes the unchanged original `bridge.verify_binding`
   on **actual** ordered graph arrays, exact spec, fresh engine
   fingerprint and batch. That original function regenerates the
   frozen graph and compares all endpoint, type, delay and initial
   FP32 bytes. The owner independently pins the exact source script
   blobs, verified binding, original ordered graph digest and
   immutable batch-expanded original weight bytes. It retains only
   those base bytes (4*T); no duplicate resident graph array cache.
2. At every state opening, preparation and materialization, require
   the live actual graph arrays/tensor-derived fingerprint and spec.
   Validate source pins, original shapes/dtypes, ordered graph/base
   digest through the original graph-digest helper, engine fingerprint,
   topology/batch identity and owned immutable-base digest. The
   caller must extract true live graph fields at the checkpoint
   barrier; a stale caller snapshot is not an authority. The current
   engine does not provide a new concurrent graph-ownership API.
   Detected source/topology/config/base drift permanently closes the
   owner and releases its base; it cannot be reused by supplying
   the former identity again.
3. Every explicit state opening creates a fresh instance-local
   identity lease, bound to the exact canonical weight digest and
   logical epoch. Opening a new generation, even same step, invalidates
   the old lease and all its bound frames. Step regression closes
   the owner; rollback requires fresh admission. No old frame can
   be used with a fresh or foreign token. Owner release explicitly
   invalidates the active lease. Leases/frames are not wire schema or
   persisted checkpoint identity.
4. At the canonical origin execute the **unchanged** original
   `bridge.encode_weights` validation including regenerated source
   graph digest, valid FP32 domain/count and protected inhibitory
   bits. Build the existing adaptive `PackedField` from actual
   raw canonical words with the verified immutable base, freeze its
   frame, verify all vectorized structural/directory/ID/count/digest
   guards and compare every raw output bit to the original canonical
   source. The base no longer needs an additional identical regeneration
   merely to provide immutable baseline bytes.
5. At materialization, verify the live binding and the same active
   lease/frame epoch/state digest, exact payload integrity/structure
   and original packed coexistence lower-bound cap. Reconstruct
   absolute uint32 words without arithmetic delta or float-zero
   equivalence, then invoke the unchanged original
   `bridge.encode_weights` again on the reconstructed canonical
   array to enforce the full original graph/base/domain/count and
   inhibitory validation. It still regenerates its original base.
   The avoided work is the separately redundant `immutable_base`
   call around that unchanged validation, not the original check.
   No altered v1 mode policy or wire format is introduced.

The packed cap is unchanged: field payload plus 4*T canonical dense
output bytes, rejected before canonical output allocation. The owner
additionally retains immutable base bytes (4*T), and checking live
graph digest and serializing metadata may allocate scratch. That
packed cap is not actual process RAM; count the extra owner, source
and graph-validation buffers, all nonweight tensors, allocator/
serializer scratch and coexistence before any real model use.

## Exact CPU proof

```sh
python -m unittest discover -s tests -p test_adaptive_verified_binding_lifecycle.py -v
python -m scripts.adaptive_verified_binding_lifecycle --output results/lifecycle.json
```

Five local NumPy CPU synthetic correctness tests passed before timing,
including 12 complete artificial pair/three-factor section roundtrips
across three states and both weight representations, exact original
v1 record bytes and unchanged nonweight sections, signed-zero words,
no output alias, cap refusal, stale same-step/new-epoch/rollback/
cross-owner token refusal, graph/base/config/dtype/shape/topology
drift closing the owner, and nonfinite raw codec words still rejected
by the original bridge after forged raw-packet reconstruction.
The actual engine/Torch/disk continuation has not been executed locally.

## Bounded measured CPU results

Free local Dot CPU, fixed source pins. 4,096 and 8,192 edge slots
(batch one), 1024×4 and 1024×8 synthetic generated graphs, ~1% changed
sparse and ~80% changed dense. Change only valid excitatory weight IDs
to absolute negative-zero words. These are designed occupancy scenarios,
not biological or learned-state measurements. Retained base payload is
16,384/32,768 bytes respectively. Five alternating paired repeats
with exact raw output parity outside timing, previous warm comparison,
same input arrays/binding on each pair. Require both ratio of median
times and median paired ratio >=1.05 and at least 4/5 faster pairs.

Three distinct controls:

- **Repeated materialization:** original and candidate have already
  built equivalent packed fields for the same frozen weight state;
  only full validation/materialization is timed. Owner admission and
  initial frame proof excluded and admission time recorded.
- **Amortized new state epochs:** same already verified topology
  across a warm state plus five different canonical synthetic weight
  states and increasing epochs; each timed call creates and
  materializes new state. No old-state frame/token reuse. Candidate
  must open and validate each new epoch.
- **Fresh owner one-shot:** both paths begin from the same already
  canonical FP32 array and independently execute original
  `verify_binding` on each timed call. Candidate constructs owner,
  opens/validates state, builds/validates new frame and materializes,
  then closes owner. No expensive preparation hidden.

Median milliseconds (ratio old/new, 5/5 faster pairs in every row):

| Slots / mode | Repeated old → new (ratio) | Amortized new epochs old → new (ratio) | Fresh binding one-shot old → new (ratio) |
|---|---|---|---|
| 4,096 sparse (40 changes) | 124.76 → 47.76 (2.612×) | 221.92 → 101.23 (2.192×) | 263.68 → 144.32 (1.827×) |
| 4,096 dense (3,276 changes) | 94.95 → 46.76 (2.031×) | 185.00 → 94.86 (1.950×) | 247.24 → 142.92 (1.730×) |
| 8,192 sparse (81 changes) | 261.24 → 91.01 (2.871×) | 431.82 → 181.69 (2.377×) | 522.03 → 277.12 (1.884×) |
| 8,192 dense (6,553 changes) | 183.48 → 87.66 (2.093×) | 374.67 → 191.11 (1.961×) | 481.91 → 295.99 (1.628×) |

All 12 bounded comparison groups meet the local acceptance rule,
with every raw sample retained. This is a positive **synthetic
checkpoint-boundary CPU** result, not evidence for any training,
full-model runtime, disk or GPU gain. Do not replace the current
engine/checkpoint policy until independently reviewed actual regression
and measured allocator/ownership behavior. General concurrent/live
state invalidation has not been integrated. The preceding frozen-vector
one-shot negative evidence remains separate and valid.

## Actual CPU regression protocol (not run in the original local experiment)

The separate test-only
`scripts/adaptive_verified_binding_engine_probe.py` and
`tests/test_adaptive_verified_binding_engine.py` prepare a mandatory
discovery gate once all proof dependencies are reviewed and present.
They import the actual CPU Torch engine and existing source-pin gate,
not a synthetic substitute. No missing-Torch skip.

The actual driver retains the reviewed #540 13N/39E, two-batch,
48-step pair and three-factor stimulus and original configuration,
five split times per learning mode and both forced resident weight
modes. At every split and owner operation, it obtains actual graph
arrays and fresh config fingerprint from the checked engine object,
opens a new current-state lease and requires the previous lease to
fail materialization at all four subsequent epochs per rule. Rebuild
canonical weight only, prove cap refusal and exact v1 record/section
bytes, save/load the canonical and packed snapshots using the
original manager, reconstruct original weight via unchanged
`unpack_sections`, restore using the actual original
`HeterogeneousCircuitState.from_sections(..., expected_logical_step=...)`
and compare full uninterrupted chronological trace and final state
bitwise. Require learned changes, arrival/post/history, pending
excitatory/inhibitory state and eligibility for three-factor; configured
budget and original validation retained. Both modes must close and
release owner with exact stale-lease refusal count. No lazy trace,
eligibility or nonweight-state compression.

The original local environment had no Torch. Unittest discovery confirmed
five synthetic tests and this one mandatory actual test. The subsequent
three-platform CI result is recorded separately below.
Do not add the discovery test to a branch missing the reviewed
vectorized/adaptive and #540 bridge dependencies. If preserving exact
literal source blobs for Windows CI, append a narrow
`scripts/adaptive_weight_materialize_vectorized.py -text` pin to
then-current attributes if absent; do not overwrite unrelated pins.
No actual engine, GPU, storage performance or default claim until
independent validation.

## Independent integration and actual CPU CI evidence

The archived timing JSON above is unchanged from the bounded NumPy
experiment; its `actual_engine: false` flag remains correct. The
separate actual-engine **correctness** test was executed after this
local experiment. It is not an end-to-end timing benchmark.

Immutable evidence lineage:

- Vectorized-only proof: `01c57ff633e3fe12a3a4c5d552f15105cf45b5a4`,
  tree `ee12e36217ed7bb9884862eff68979d2bc0dab64`.
- Lifecycle proof plus Windows raw-byte pin repair:
  `dff85aa3e1bb425962dfaf4650335e9ed46a4452`, tree
  `e8252d796b380eda7a5877e64d29f701b8e78768`.
- Independently inspected integration base (after #543):
  `769079b1b17ce27b69c729f49a86e4fc30f02a69`, tree
  `422e07fb2374f486e52bae1c318478ca9383948c`. All 25 original
  explicitly pinned bridge, core, and proof source blobs are identical
  at the lifecycle head and this integration base. Only additive proof
  files and precise byte-preservation attributes are integrated.

The existing Brain Architecture Verification push runs [vectorized
baseline 52091258272](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52091258272)
and [repaired lifecycle 52093261776](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093261776)
both completed successfully with these final regression totals, as
verified from the job logs:

| OS | Vectorized-only passed / skipped | Lifecycle passed / skipped | Lifecycle job |
|---|---:|---:|---|
| Linux | 2584 / 541 | 2590 / 541 | [161076781951](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093261776/job/161076781951) |
| Windows | 2582 / 543 | 2588 / 543 | [161076781598](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093261776/job/161076781598) |
| macOS | 2657 / 468 | 2663 / 468 | [161076781945](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52093261776/job/161076781945) |

All three add six passes, no extra skips, and six additional subtests
(84 to 90), including the mandatory actual CPU continuation test: the
pinned original engine, 13 synthetic neurons, 39 edges, two batches,
48 steps, pair and three-factor budget learning, five split points per
rule, two forced resident weight modes (20 restore/continuation cases),
and four stale lease refusals per mode. The test explicitly imports
Torch and cannot silently skip when Torch is absent. This verifies the
original checkpoint and state continuation bitwise at that small,
synthetic scale; the CI logs contain aggregate counts, not independent
performance trials or empirical neural measurements. The merged-base
integration still requires the normal fresh three-platform CI.

All three raw reports are preserved separately and pinned by SHA-256:

| File under `benchmarks/results/` | SHA-256 |
|---|---|
| `adaptive_weight_vectorized_cpu.json` | `bc9ffb54672b8fdf460a980a6db7ebdaf7f931ce7d07692bed5edc4c29692094` |
| `adaptive_weight_vectorized_one_shot_cpu.json` | `b195e30f453c91d10afed1f7109c623a701636b5d0197e8ec6a191714a9019ee` |
| `adaptive_verified_binding_lifecycle_cpu.json` | `44248dafa972778cb3a34869f44143c85e7ad5b050c07b0244613762afb9aa72` |

The archive check recomputes all ratios, paired medians, sample-order
and gate outcomes without rerunning benchmark timings. It preserves
the four initial one-shot failures and the 16K dense full-boundary
failure separately from the later 12/12 positive lifecycle conditions.
The exact measured source bytes and original engine pins remain
unchanged. The candidate uses an owner-lifetime contract only in an
opt-in CPU proof; it is not a general concurrent engine ownership or
authentication mechanism. The original weight-domain, inhibitory,
v1 transport policy, restore and checkpoint-boundary checks remain.
No claim is made about inference, learning, physical RAM, SSD or GPU
speed, energy efficiency, biological reproduction or production
checkpoint deployment.
