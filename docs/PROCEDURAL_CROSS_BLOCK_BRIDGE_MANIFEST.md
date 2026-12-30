# Procedural explicit cross-block bridge manifest

**Status:** additive synthetic address/restore correctness proof. The exact
prior `procedural_block_overlay.py` prerequisite was accepted in #640;
its original source blob and frame format are unchanged. This prospective
revision extends the bridge's public state admission to reject impossible
cumulative changed-word counts. No change to the disjoint-block proof or
any existing engine, checkpoint manager, learning implementation, or default.

## Audit and distinct scope

The existing cortical laminar population-rule source
`core/anatomy/laminar_connectivity.py` (blob
`a46b014ed63239b445e523ce6779bedce4e4cb3f`) and biological circuit compiler
`74e906f0d1098a0f7ea418cbac6b89dbed8ee7fd` already support explicit
population-to-population **materialized** connectivity. This is not a substitute
for that evidence-traceable model and does not claim the repository lacks all
cross-region connectivity. Read-only PR searches for cross-block/inter-block
procedural routing found no matching immutable procedural bridge identity
change. The #537 local procedural generator, #538 V1 bridge, #545 canonical
generation, #614/#617/#620 bit/checkpoint adapters and #624 cold reader
remain separate. No prior measurement is repeated.

The prior private block proposal stores disjoint equal-size synthetic blocks
and exact sparse global uint64 local weights. Pin the exact prerequisite
`scripts/procedural_block_overlay.py` Git blob
`bc0890257b11e850b98bf967b93b142c2da27436`, SHA-256
`90aa741b6e598b1452a34d66ae21e132122733cafae71f92625cc3307022344f`.
It in turn pins the original procedural proof blob
`4ed87c7163a0d342b087e2f433b02b7ce8269646` (SHA-256
`4104ac19a916d336dd5ea6e0f228f1ddce6d3bc58bfe204159ec08c5b6e5df99`).
The wrapper verifies exact prerequisite bytes and import origin; generation
uses the pinned original SHA256 bounded-rejection draw primitive, not a
changed local generator or seed rule. The previous local IDs, seed assignment,
intra-block endpoints, checkpoint bytes, finite-weight/immutable-inhibition
constraints and immutable update behavior remain exactly the prior proof.

## Immutable declared rules

One canonical sorted frozen tuple of rules provides source block, distinct
destination block, explicit source inhibitory flag, outgoing fanout and fixed
1–4-step delay. Source class determines the exact eligible local source range
given the frozen layout's excitatory count. Each ordered source/destination/
source-class key appears once; duplicate keys, same-block edges, changed order,
ambiguous types or invalid domains refuse rather than normalize. One source
belongs to one polarity class, so different source classes cannot create a
duplicate edge for that source. Different destinations are distinct blocks.

At most 128 rules and 1,048,576 logical bridge edges (independent synthetic
cap); a rule uses at most min(N,64) targets for each admitted source. Sum
bridge fanout per source block/class at most 64 and local+bridge outdegree
at most 4096. Conservative maximum incoming bridges to a single destination
neuron is sum of eligible source counts across its inbound rules (each source
can target that neuron at most once per rule), and must be <=4096.
The original local simple graph has at most N−1 incoming, so combined
incoming bound is <=N−1+4096, not an empirically fitted degree distribution.

Bridge namespace binds the frozen prior local namespace, exact prerequisite
blob, every canonical rule, and address, draw, delay and weight rules.
Adding, removing or reordering rules or changing any rule metadata changes
the namespace; old bridge state cannot be silently remapped.
The original local namespace does not change.

## Collision-free bridge edge IDs and targets

Let L be the prior layout's **entire** packed local weight position count
(all batches). For rule i, prefix P_i is the sum of earlier rule edge
counts, where a rule count = eligible source count × fanout. Let H be the
total bridge edges per batch. A bridge ID is

    k = L + batch*H + P_i + (local_pre-first_source_i)*fanout_i + slot

The contiguous bridge address interval [L,L+A*H) is numerically disjoint
from *all* prior local IDs [0,L). Exact checked divmod and rule-prefix search
invert it; all radices and class/source/slot bounds are enforced. This is
not a change to previous packed IDs, even if their batch count exceeds one.
Maximum exclusive ID <=2^64. IDs still only mean anything within their
trusted layout/manifest namespace.

For each rule, a domain-separated fingerprint binds manifest namespace and
exact rule/index. Apply the original pinned unbiased SHA256 draw to a
partial Fisher-Yates row over the entire different destination population
[0,N). A different block cannot be a self-loop, even when local source and
target IDs are equal. Targets within one source/rule are unique; canonical
rule keys prevent duplicate cross-block targets for a source. No cross-block
edge can be an old intra-block edge. Explicit edge output records source and
destination block, global endpoints, polarity, delay and exact base FP32 bits.
Base integer draw uses a distinct bridge-base domain, same exact 1/16 FP32
scaling as prior proof. The bridge is a synthetic directed-graph construction,
not a biological, statistically independent or evidence-derived connectome.

Bound each request to 256 IDs and precheck total generated row-prefix slots
<=65,536 per pass before using the generator. Generate requested bridge
prefixes only, no materialization of the full local or combined graph.
The immutable layout/rules themselves do not grow when sparse records grow.

## Combined exact local + bridge sparse weight state

The combined immutable state **contains the original local BlockWeightOverlay
unchanged** plus bounded strictly sorted (uint64 bridge ID, absolute uint32
FP32 word) records. Prior local overlay bit domain and source pin are reused;
bridge FP32 finite nonnegative [0,2], both signed zeros, positive subnormals,
immutable inhibitory base, and removal on exact base reversion. Local and
bridge IDs cannot overlap, batches can hold independent sparse words.
No learning updates are computed here: all supplied words are synthetic
external updates. A combined step advances exactly once; validate IDs,
words and bridge rules, stage the bridge records and call the unchanged
immutable local apply. Publish the complete new joint state only after both
parts pass all gates. Failed mixed updates or capacity checks retain both
complete old states and checkpoint. Cap bridge overrides to 4,096; prior
local cap 4,096 remains unchanged. No dense fallback.

Joint binary frame header is 57 bytes: magic/version, bridge namespace,
step, local-frame byte length, bridge record count; then **the exact previous
local checkpoint bytes untouched**, then sorted 12-byte bridge records,
then 32-byte SHA256 of body. Exact frame size = 89 + local frame bytes +
12*K_bridge. Caller supplies trusted expected manifest and step; verify
bounded length/count/binding/checksum, call pinned original local restore
on inner frame, revalidate exact bridge domains, sorted unique IDs,
inhibitory and no-op rejection, then require identical joint re-encoding.
Every public joint state admission (constructor, apply and restore) also
enforces two necessary history-count bounds: for the trusted step S,
K_local <= S * pinned local.MAX_REQUEST and
K_local + K_bridge <= S * bridge.MAX_REQUEST. Both policies currently allow
at most 256 distinct records per step; the local-only and combined checks
remain explicit. This follows from the empty initial overlay, exact step
advancement, and the fact that a base reversion cannot increase the changed
word count. The same checks apply before gather/checkpoint use. The original
local frame/codec remains unchanged. A structurally valid local frame is
not, by itself, a valid joint state.

These are necessary cumulative cardinality bounds, not a sufficient proof of
full history reachability, authorized writes, actual dynamics, or authenticity.
A forged substitute within the bound with recomputed digest is not
authentication; a real engine/model envelope and all original graph/state
guards remain necessary.
Private layout/manifest valid-value rebinding is detected by frozen namespace
in the state. This proof assumes no hostile process or concurrent private
mutation.

## Tiny fabricated tests only

New tests exercise complete small ID enumeration and inverse, numeric and
endpoint nonoverlap with **unchanged** local oracle, independent full-list
Fisher-Yates target reference using pinned draw, explicit polarity/delay,
degree/domain/prefix refusal, virtual 10B **metadata only** with one high-ID
bridge row prefix, pin refusal, exact signed-zero/subnormal mixed batch
words, exact old local checkpoint inside new frame, cross-state reversion,
atomic failure and capacity, invalid manifest/step/digest, rehashed bad
inner and bridge records, frozen layout binding. One additional tiny
regression preserves the previously accepted 257-word one-step frame and
rejects it through direct construction and direct restore. It verifies exact
old bytes for 256 changed words at step one and 257 at step two, and rejects
a 257-word step-one inner local-only state at the joint boundary. No full
10B graph or simulation. No Torch, external service or prior #633
measurement required.

Run the three files only after exact prerequisite source is available:
`python -B -m unittest discover -s tests -p test_procedural_bridge_manifest.py`.
The tiny proof does not implement a physical/biological routing graph,
end-to-end recurrent circuit, plasticity learning kernel, full checkpoint
state or independent 10B trainable parameters. It does not measure RAM,
GPU, latency or throughput. Actual integration, functional cross-block
circuit tests and separately scoped measurements are future gates.
