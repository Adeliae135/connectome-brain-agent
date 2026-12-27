# Vectorized canonical weight materialization: bounded CPU screen

**Decision:** the isolated integer reconstruction hot path is promising
for repeated reads of an already frozen, validated weight snapshot.
The full one-shot checkpoint preparation/materialization path is
**not qualified**. The 16K high-density complete validation boundary
also failed the speed acceptance gate. Preserve all raw configurations,
including negatives. No runtime/default, existing checkpoint format,
actual-engine, biological-equivalence, GPU or production RAM change.

## Exact sources and candidate scope

Tested source base #540
`f3734e103cba0e71e4047dbbb5cdfd5043b2485b`; relevant blobs:

- `evaluation/adaptive_exact_field_storage.py`
  `52a5506477135a568e10d0d209d66cee5c010555`
- `scripts/procedural_checkpoint_bridge.py`
  `3955750cd641716b5d35617e313f338b4ab270a8`
- `scripts/procedural_connectivity_proof.py`
  `4ed87c7163a0d342b087e2f433b02b7ce8269646`
- `scripts/adaptive_checkpoint_boundary_probe.py`
  `2c7ff4eb4e589cffd3243fc71b1a27cb44c0bf98`

Merged #541 `d32d374525afc0d0d204d3ac016943aed24d6cfe`
changed no relevant executable path. The candidate and benchmark are
separate test-only modules, not adopted engine code.

The original hot expression iterates every logical Python slot via
`PackedField.values()` and joins its bytes. For sparse values this
performs a row lookup (directory/search/default) even for unchanged
weights. The isolated candidate reconstructs dense absolute uint32
words from packed data; for sparse fields it validates the flat
sorted record vector and scatters into a copy of the independently
verified immutable FP32 base. It verifies directory offsets against
the actual batch/source/page of every stored ID, shape, width,
bounds, duplicates/order, redundant defaults, changed count, and
canonical bit digest. No arithmetic floating-point deltas or numerical
zero equivalence. The original v1 weight domain, inhibitory constraints,
topology regeneration and checkpoint validation remain in the full
boundary path. Output uses the original canonical FP32 helper, not
direct adaptive wire injection.

To avoid trusting an arbitrary or later mutated default callable, the
candidate accepts only a sealed **frozen canonical-origin snapshot**.
At preparation, the original admissible canonical tensor and verified
binding are available, the original field is constructed, and the
new packet is checked against those original raw bits. The immutable
snapshot contains exact shape/mode/occupancy, payload bytes, topology
namespace, logical step and base/canonical digests with integrity
seal. Subsequent reads use this explicit base contract. This is **not**
a production live-field ownership policy; the seal is not
authentication. Never reuse a frozen packet after logical state or
graph change. Inadequate packed coexistence (retained field payload
plus one 4-byte/slot canonical dense result) rejects before dense
output, as in the original reference. This is a packed lower bound,
not a whole-allocator/RAM cap; NumPy scatter/index/checksum scratch,
regenerated base, PyTorch and all engine/serializer allocations remain
outside the claimed bytes.

## Test and timing method

```sh
python -m unittest discover -s tests -p test_adaptive_weight_materialize_vectorized.py -v
python -m scripts.adaptive_weight_materialize_vectorized --output results/materialize.json
python -m scripts.adaptive_weight_vectorized_one_shot --output results/one_shot.json
```

Six correctness tests passed **before** timing. Both packed modes
preserve exact signed-zero FP32 words and independent output copies,
correct v1 weight record and entire synthetic checkpoint section tree.
Wrong binding/epoch/base, corrupted seal, out-of-range/duplicate/unsorted
IDs, faulty directory, default-equal sparse records, wrong canonical bit
digest (including resealed malformed data), invalid weight domain and
insufficient packed memory are rejected. No actual engine continuation
or GPU test was run for this prototype.

Free Dot CPU, Python 3.12.16/NumPy 2.3.5, Linux x86_64. CPU allocation
details not established; local `os.cpu_count()` reported 9, not a
physical core claim. Use only 4,096 and 16,384 field slots to bound
CPU proof cost. Existing procedural proof generator builds canonical
batch-one graphs (1024×4 and 2048×8). Change deterministic admissible
excitatory weight IDs to exact negative-zero words. Occupancy is
floor(0.01*T) or floor(0.8*T), choosing sparse or dense respectively;
these are designed test conditions, not new observed biological or
trained-weight occupancies. Five paired timings, alternating method
order, each with earlier exact warm proof and exact output bytes
checked outside the timed call. A local performance pass needs both
ratio of median times and median paired time ratio at least 1.05,
with >=4/5 faster pairs. Keep raw reports, do not discard losses.
Actual machine timings are not deterministic artifacts; recomputation
can vary.

## Measured bounded results

Median CPU time (milliseconds), lower is better. Ratio = baseline
median / candidate median; paired median and all samples preserved
in the accompanying raw JSON.

| Slots / resident mode | Hot original → vectorized ms | Hot ratio / wins | Whole original boundary → candidate ms | Whole ratio / paired wins | Whole pass |
|---|---:|---:|---:|---:|---|
| 4,096 / sparse, 40 changes | 30.409 → 0.162 | 187.86× / 5 | 125.861 → 101.727 | 1.237× / 5 | yes |
| 4,096 / dense, 3,276 changes | 1.529 → 0.053 | 28.89× / 5 | 111.510 → 98.919 | 1.127× / 4 | yes |
| 16,384 / sparse, 163 changes | 132.904 → 0.344 | 385.80× / 5 | 526.190 → 386.705 | 1.361× / 5 | yes |
| 16,384 / dense, 13,107 changes | 5.203 → 0.176 | 29.49× / 5 | 377.458 → 428.135 | 0.882× / 1 | **no** |

The isolated hot comparison measures original Python enumeration plus
canonical copy versus candidate integer reconstruction with all packed
structural/digest checks. It does not include the original full
topology/bridge admission on either side. Whole boundary comparison
does include original binding/base regeneration and v1 domain/count
validation on both sides, from the **same already constructed
canonical-origin field**. It excludes the earlier field/freeze
preparation on both sides; combined preparation times are recorded
separately. This is a repeated frozen-snapshot scenario, not an arbitrary
state-mutating runtime. In the high-density 16K case the tiny absolute
enumeration reduction is dwarfed by the rest of the boundary and a
stable end-to-end benefit was not measured.

### One-shot preparation + materialization control

Explicit separate control begins from identical already-canonical
input and checked graph binding. Each timed call constructs its field
and performs full materialization; the candidate must also freeze
and prove its new snapshot. This exposes the one-time cost that a
repeated snapshot benchmark excludes.

| Slots / occupancy | Original ms | Candidate ms | Median ratio / paired wins | Pass |
|---|---:|---:|---:|---|
| 4,096 / sparse | 234.22 | 304.37 | 0.770× / 0 | **no** |
| 4,096 / dense | 221.51 | 300.26 | 0.738× / 0 | **no** |
| 16,384 / sparse | 884.16 | 1,103.10 | 0.802× / 2 | **no** |
| 16,384 / dense | 690.21 | 1,053.71 | 0.655× / 0 | **no** |

All four one-shot conditions regress; no default adoption or production
checkpoint speed claim. Do not report the hot 29–386× Python
enumeration reduction as model inference throughput. Both complete
timing reports preserve all five pairs, and the one-shot script pins
the exact candidate blob. To pursue a useful whole-boundary improvement,
a separate opt-in verified-binding lifecycle could avoid redundant
regeneration only with an owning immutable canonical graph/base and
explicit invalidation on source topology, immutable base, binding or
state-epoch change, independently preserving all original validation
and restore contracts. Do not simply skip existing graph checks.
