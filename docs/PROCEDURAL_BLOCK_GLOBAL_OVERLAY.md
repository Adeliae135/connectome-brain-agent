# Versioned procedural block address + exact sparse FP32 overrides

**Scope:** additive standard-library synthetic correctness proof. It does not
modify real connectivity, the original engine, checkpoint manager, learning rule,
source generator, page codecs or defaults. No GPU, actual large model, actual
memory measurement, biological evidence, or 10B-learning claim.

## Existing work and the distinct gap

The current original `scripts/procedural_connectivity_proof.py` source,
Git blob `4ed87c7163a0d342b087e2f433b02b7ce8269646`, already implements
bounded local (pre,slot) identities, deterministic no-autapse unique-target
rows, a toy integer trace/update rule and restore. #538's V1 FP32 checkpoint
bridge (`3955750cd641716b5d35617e313f338b4ab270a8`) uses packed **uint32**
batch-local keys and requires the exact full materialized local graph, bounded
to 1,048,576 weight elements. #545's exact canonical generation
(`128d9d09cf192347a0f3e27b745fae9081e6c8f4`) avoids intermediary Python
objects but still materializes all local fields. #614/#617/#620 already
qualify bounded exact page-bitmap weight representation/checkpoint/continuation;
#624 reads admitted immutable cold weight snapshots. These are not repeated
or combined. Read-only PR searches for procedural shard/namespace and uint64
synapse had no matching prior change; this is not an exhaustive absence proof.

New feature: **one frozen fixed-block layout with collision-free reversible
global uint64 identities and an independently restorable bounded sparse
overlay of absolute FP32 weight words**, without materializing a global
graph or changing the pinned local generator. This addresses the >2^32
address limitation of a single old local frame. It does not expand the
original local generator or existing engine admission caps.

## Identity and generation

A layout specifies local neuron count N (2–4096), excitatory count,
fixed fanout F (1–N−1), identical block geometry count B, uint64 root seed,
and batch A (1–4). Each block's **local** E=N×F remains <=1,048,576.
Admit at most 10,000,000,000 logical edges (M=B×E) per layout and at
most A×M packed weight positions. Bound all domains before calculating or
accepting IDs. The one packed ID is exactly

    k = batch*M + block*E + local_pre*F + slot

Integer divmod with M, E and F reverses it. Distinct tuples cannot collide:
for each digit its range is smaller than the following radix. IDs are valid
only inside the immutable namespace; 64-bit storage is explicit and the
largest admitted key is A*M−1, not an unlimited uint64 domain. At the
maximum supported 10B geometry and A=4, k_max=39,999,999,999. Reorder,
change geometry, batch or seed requires a new namespace; do not remap
old checkpoints silently.

For each block ordinal i, seed is (root_seed + i*0x9E3779B97F4A7C15)
mod 2^64. The stride is odd, so multiplication is invertible modulo 2^64
and distinct admitted block ordinals have distinct derived seeds.
This is exact deterministic seed assignment, **not** proof of statistically
independent or biologically accurate circuits. The original local Spec and
row-generation algorithm are imported only after verifying its exact Git
blob and module origin; no source copy or algorithm changes. The namespace
binds exact layout fields, generator version/blob, seed rule, address
radices, endpoint mapping and synthetic FP32 scaling.

Global neuron endpoints are block*N + local endpoint; each block is
**disjoint**. The proof does not generate inter-block synapses. This is
a disconnected synthetic topology suitable for addressing/restore only,
not a model of the human connectome. Cross-block topology would need its
own exact namespace and collision/ownership proof.

Only requested source row prefixes are generated, once per block/local
source within a lookup pass. Preserve original row/slot, source polarity,
target uniqueness/no self-loop, delay and base weight. Baseline is the same
exact synthetic integer×1/16 FP32 scale as V1. Generated logical weights
are deterministic and not all independently stored/learned.

## Sparse overlay and integrity

Packed keys distinguish batch as well as block/source/slot; the same
logical connection in two batches may have independent override words.
Each override is an exact uint32 absolute IEEE-float32 word, not an
arithmetic delta, lossy quantization or inferred value. Accept only
finite [0,2] bit words, including both signed zeros and positive subnormal.
Immutable inhibition remains at exact base bits; a value equal to base
removes its override. A frozen overlay state is validated from the exact
layout namespace and step. Updates build a new state only after all keys,
values and inhibition rules pass; reject duplicate, out-of-range,
nonfinite, negative-nonzero, oversized or skipped/replayed step input.
On any refusal original immutable state and checkpoint remain unchanged.
The external updates are supplied by the caller; no learning or trace
state is implemented here.

Bound a lookup/update to 256 ID records and each row-generation pass
to 65,536 generated slots (sum of largest needed slot+1 over unique
block/source rows, prechecked). At most 4,096 nonbase overrides; sparse-only
cap refusal, no huge dense fallback or implicit dropping. Constructor,
update and restore revalidate complete admitted sparse state; this may
cost extra bounded passes and temporary allocations. No timing claim.

The binary frame has a 53-byte header (8-byte magic, version byte,
32-byte namespace, uint64 step, uint32 count), strictly increasing
12-byte records (uint64 key, uint32 absolute FP32 bits), then SHA-256
of the body (32 bytes). Length exactly 85+12K bytes. Caller supplies
trusted expected frozen layout and exact expected step. Check length,
header/binding, checksum, count, sorted unique keys, domains, no no-op
base override and immutable inhibition, then require canonical
byte-for-byte re-encoding. Valid forged replacement with a recomputed
checksum is not authenticated; existing outer checkpoint envelope and
runtime configuration/graph validation are still required for any
future integration. Private hostile process mutation and concurrent
changes are outside this proof.

## Logical capacity versus actual independent learned state

A virtual layout (N=4000,F=250,B=10000) has 10B logical slots by metadata
alone; no such graph is generated. For one batch a hypothetical
independently materialized dense FP32 weight field would require
40,000,000,000 payload bytes, excluding connectivity, guards, learning
traces or any other state. The admitted sparse frame stores at most
4,096 independent changed words (49,237 frame bytes maximum); all
other weights are generated fixed baseline, not arbitrary independent
learned parameters. Python objects, layout metadata, hash/generation
scratch, serialization, memory allocator, graph/traces and resident
memory are excluded. 1% of a hypothetical 10B independent field would
be 100M records, 1.2GB sparse payload at this record width; this exceeds
the admitted 4,096 cap by orders of magnitude and is **not** implemented
or measured. At large changed occupancy this sparse-only format can
exceed dense FP32 cost; existing local codecs handle their own different
dense/sparse choices. No memory or speed saving is asserted.

## Tiny fabricated qualification

```sh
python -B -m unittest discover -s tests -p test_procedural_block_overlay.py
```

Test exhaustive bijection, collision-free small IDs and materialized
local oracle endpoint/weight comparison only for **new tiny blocks**.
Test uint64 keys >2^32 and maximum 10B layout address by arithmetic and
only a few selected source prefixes, no full virtual graph or 10B loop.
Test exact +0/-0/subnormal words across batches/blocks, canonical
round-trip and reversion, signed/inhibitory/domain refusal, duplicate
update and all-or-nothing step, changed namespace and exact restore step,
rehashed malformed/duplicate/no-op/out-of-domain records, checksum/length,
source pin mismatch, and refusal of excessive prefix work before loading
or calling the generator. No Torch/install, no prior benchmark rerun.

Next distinct work would need a qualified cross-block connectivity
namespace, actual complete learning-state/trace/checkpoint binding and
real bounded engine integration with full original integrity guards
before even discussing memory, throughput or independent training scale.
