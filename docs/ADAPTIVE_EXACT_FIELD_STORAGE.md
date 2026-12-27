# Adaptive exact sparse/dense field storage (independent CPU reference)

**Scope:** representation-only experiment, not a change to the engine,
graph, learning update, production checkpoint API or default backend.
No actual GPU, RAM, SSD, I/O, learning-speed, biological-equivalence
or cognitive-performance measurement was performed. No underlying
plasticity equations are implemented here. The CPU codec is capped at
65,536 field slots; the large-scale arithmetic allocates no fields.

## Observed occupancy: why a weight override is not always sparse

The exact #535 synthetic FP32 competitive-learning report
[`evaluation/results/native_metal_contiguous_budget_65k_qc.json`](../evaluation/results/native_metal_contiguous_budget_65k_qc.json)
was checked at PR head `6f96ca1975fe8e1f3d1843ccd814188adf7c200e`
(blob `a8882d0d2220ac92d0876b9a0430c58a99fb913d`).
It has 65,536 neurons, 1,048,576 edges, degree16, batch-one,
512 steps/256 chunks/64 independent reference tiles. Both matched paths
report 839,325 changed weights. The original validator
`evaluation/native_metal_tiled_validation.py`
(blob `34b855a3cda504252643ceadee7c22c3d02e4b2a`)
computes the absolute **numerical** difference from immutable initial
weights and counts nonzero values. For finite admissible weights this
is a lower bound on changed **bit-pattern** records: equality of numeric
values need not imply identical zero bits. Thus 80.0443% is not the
precisely known bitwise occupancy, not a measured activity ratio
and not a biological-connectome statistic. Actual trace occupancy
was not measured by that report.

The independent integer-conductance procedural topology proof's result
`benchmarks/results/procedural_connectivity_proof.json`
(commit `9cfd7c5af2e7eda41d424d12e47d912c0fbbb5d8`,
blob `9d29688622b5196a9eecac9167512fa3e401fae9`)
reports peaks of 153 changed edges and 154 trace edges among 217.
These 70.51% and 70.97% values are synthetic peak occupancy examples,
possibly at different times, not biological measurements or evidence
of the FP32/epoch codec's actual runtime occupancy. They are applied
to the formulas below as explicit stress scenarios rather than claims
of engine equivalence. We do not assume the earlier 1% scenario reflects
either observation.

## Exact adaptive layout and storage crossover

Let N be neurons, K slots per source, B batch rows, E=N*K and T=B*E
stable field slots. Slot ID is

`batch*E + source*K + slot`

within an immutable topology namespace. The largest ID is T-1. Page
directory groups contiguous source rows **within each batch**, using
J=B*ceil(N/P) pages of at most P neurons. A record count M is an offset
into that field's sparse record vector, so ID width and final directory
offset width need not match. Width is unsigned 4 bytes through 2^32-1,
otherwise 8 bytes (no alignment/padding in this packed reference).

Weight records store absolute FP32 IEEE words as uint32, not
arithmetic deltas. Sparse absence means the exact immutable base word.
Trace records contain two absolute FP32 words (arrival and eligibility)
plus a u64 last-update epoch. Sparse absence means an explicitly
stored **immutable default triple**, including its epoch and raw zero
bits. Epoch-only differences are records even if both trace values are
numerically zero. The global checkpoint epoch advances monotonically;
it never silently changes a default trace's epoch or decays traces.
Representation switching is not a learning update.

For field payload width v bytes (weights v=4; epoch-bearing traces
v=16), exact packed field bytes are

- Dense: T*v.
- Sparse: M*(wID+v) + (J+1)*wOffset(M).

The directory is persisted in both the live sparse payload and its
checkpoint, and counted even when M=0. Record IDs are strictly unique
and sorted; no redundant default records are allowed. A dense payload
needs no ID or page index. The same immutable graph/base reference is
external to either mode and does not need a second copy for this
comparison. Full neural state, guards, optimizer data, allocator and
other fields must be budgeted separately.

| Field | uint32 ID sparse bytes/record | uint64 ID sparse bytes/record | Dense bytes/slot | Approx. sparse win before index |
|---|---:|---:|---:|---:|
| Absolute FP32 weight | 8 | 12 | 4 | <50% / <33.33% |
| Epoch-bearing FP32 pair | 20 | 24 | 16 | <80% / <66.67% |
| Epoch-bearing sparse vs existing normalized dense trace comparator | 20 | 24 | 8 | <40% / <33.33% |

The last row is a **cost comparison only**. The existing two FP32 trace
arrays with one implied update time are not a direct representational
equivalent if per-edge epochs differ. A transition to eight-byte
normalized dense state would require independently validated exact
materialization/decay at a common epoch, including floating-point
rounding order. The codec does not perform or claim that.

### Exact numerical results including the directory

At N=65,536, K=16, B=1, P=4096, there are 16 pages and a 68-byte
uint32 directory. With the observed 839,325 numerically changed
weights, sparse absolute records require **at least 6,714,668 bytes**
versus 4,194,304 packed dense bytes. Sparse is 60.1% larger for this
field, before any dictionary-object allocator cost. Dense is therefore
the memory choice even though exact bitwise changed count is unknown.

| 65K degree16 field | Largest M where sparse is strictly smaller | Demote to sparse (example 5% hysteresis) | Promote to dense (example 5% hysteresis) |
|---|---:|---:|---:|
| Weight | 524,279 (~49.9991%) | <=498,065 | >=551,874 |
| Epoch-bearing trace | 838,857 (~79.9996%) | <=796,914 | >=883,008 |
| Sparse epoch trace vs eight-byte normalized dense (not a valid direct conversion) | 419,426 (~40.0%) | comparator only | comparator only |

The hysteresis example requires at least 5% fewer **packed bytes
relative to the currently selected field**; ties stay in the existing
mode; it is not a measured 5% speed threshold. Exact arithmetic
search includes directory-width changes. At 100M/K64 the edge slots
exceed 2^32, so 64-bit IDs are required; exact strictly-sparse maxima
are 2,133,325,194 of 6.4B weight records and 4,266,662,597 of 6.4B
epoch-bearing trace records. Dense selection remains independent for
weights and traces.

At 31 neurons/7 slots, the synthetic proof's supplied maxima imply:

- Weight sparse = 153*8+8 = 1,232 bytes; dense = 217*4 = 868 bytes.
- Epoch-bearing trace sparse = 154*20+8 = 3,088 bytes; dense =
  217*16 = 3,472 bytes. This can favor sparse traces independently
  of dense weights. Against the current eight-byte normalized dense
  comparator (1,736 bytes), the epoch-bearing sparse layout is larger.
  Actual epoch-aware occupancy must be measured before a production
  claim; numeric nonzero traces can hide epoch-only differences.

### Migration and checkpoint integrity

The independent tiny codec supports both packed representations as
canonical byte payloads. On migration it builds the target payload,
checks every logical field's exact bytes in stable ID order, verifies
unchanged occupancy and representation-independent logical digest,
and only then installs the new field. No numerical float comparison,
float arithmetic, base delta subtraction, timestamp normalization or
reordering occurs. The other field and global epoch are preserved.
The source/target/unaffected field packed payloads must coexist; the
migration is refused before allocation when that **lower-bound**
packed coexistence exceeds a supplied cap. A production migration
requires additional allocator, scratch, copy, synchronization and
rollback accounting. A blocked migration retains existing valid state
and mode rather than silently dropping records. The tiny CPU
reference reconstructs byte buffers and scans fields; no performance
claim or production update cost model is implied.

The standalone field checkpoint envelope is 160-byte header plus
32-byte SHA-256 trailer (192 bytes total), then exactly the two
packed field payloads. This is not the prior whole-network checkpoint
format; external immutable base/graph and all neural or nonweight
engine state are separate. The header records version, mode per
field, shape/batch/page, counts, global epoch, explicit default trace
bits/epoch, topology namespace and immutable base digest. The trailer
covers header and payload, detects accidental corruption and is not
an authentication signature. Restore checks expected namespace,
shape and immutable base digest, directory/record ordering, exact
counts and byte lengths, default and per-record epochs, and canonical
payload constraints. In the tiny test immutable weight bytes are
explicitly supplied and hashed; a real procedural base must prove
the same identity from its generator, not simply trust a seed.

## Bounded CPU evidence and next gate

```sh
python -m unittest discover -s tests -p test_adaptive_exact_field_storage.py -v
python -m evaluation.adaptive_exact_field_storage --output results/adaptive_exact_field_storage_cpu.json
```

Eight CPU tests passed. The fixture uses a mixed 217-slot stress
case with independently supplied peak counts, demonstrates admission
refusal with unchanged state, sparse→dense weight promotion (1,232
to 868 packed bytes), exact base reversion and dense→sparse weight
demotion, then independent trace promotion and demotion. It also
preserves signed zero, distinct NaN payload bits, epoch-only state,
serialized checkpoint identity and global/local epochs. Those unusual
bit patterns test the storage codec's ability to retain bytes; they
do **not** authorize nonfinite engine weights or state. Randomized
batch testing covers 280 updates, repeated mode decisions and
checkpoint restores, with explicit reference IEEE words compared
after each restore. Corrupt digest, altered rows/directories,
namespace/base mismatch and future per-edge epoch are rejected.
No full numeric neuron learning step is executed, and no real
adaptive storage performance is measured.

Before integrating this into a production model, profile actual
bitwise changed-weight and full epoch-aware trace occupancy over
chronological valid states, not only a final count. Verify stable
topology IDs against the actual graph (including batch and versions),
model every nonweight state and real checkpoint field, test an
independent numerical trace evolution whenever lazy timestamps are
introduced, preserve current validation/rollback behavior, and measure
dense-vs-sparse backend kernels under actual device resources. Do
not automatically change current model checkpoints or public defaults.
