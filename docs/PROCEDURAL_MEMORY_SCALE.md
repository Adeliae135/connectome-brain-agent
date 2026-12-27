# Procedural connectivity, ultra-sparse state and paging: analytical reference

## Scope and evidence boundaries

This is an independent, bounded CPU reference model, **not** a change to
the Connectome Brain Agent graph, learning model, runtime, or roadmap.
It contains no actual brain data, no hardware GPU/SSD observations, no
claim of biological equivalence, and no inference-speed measurement.
Its only implemented computation is a small synthetic connectivity
and deterministic serial FP32 event-delivery fixture. The large scales
are arithmetic; no large arrays were allocated.

The central constraint is that compressing topology does not automatically
compress learning state, neural dynamics, or memory traffic. The existing
dense arrival/eligibility traces remain separate from changed weights.
Proposed event-time state records and sparse learning rules require an
independent equivalence or new-model validation protocol before replacing
existing dense learning.

## Exact logical packed layout

A deliberately simple seeded **circulant** graph has N neurons and K fixed
outgoing edges per neuron. A 64-byte header records the graph shape, seed,
algorithm/version and width metadata. Its K distinct nonzero slot shifts
are frozen in K explicit 16-byte records:
`shift:u64, initial weight:fp32, delay:u8, polarity:u8, reserved:u16`.
For edge slot s of source i, target = (i + shift[s]) mod N; reverse
generation is source = (target - shift[s]) mod N. Each outgoing and
incoming neighbor is unique and self edges are absent. The stable logical
edge ID is i*K+s. The full synthetic topology is determined by the
header/table and requires no stored per-edge ID/target array. The seed
deterministically reproduces the table, but the table is retained in the
byte budget. It is regular, not biologically realistic, and does not
encode an arbitrary measured connectome.

Definitions: E=N*K, D=4 delay slots, wN is the neuron-ID width, wE is
edge-ID width (max E-1), wO is the CSR offset width (max E),
P is neurons/page, J=ceil(N/P), A is the active frontier count,
Q is reserved frontier capacity, M is changed-weight records and L is
explicit plasticity-state records. Unsigned integer width is 4 bytes
through 2^32-1 and 8 beyond. In particular E=2^32 still has 32-bit
edge IDs, but a 64-bit final CSR offset.

| Component | Packed bytes |
|---|---:|
| Explicit outgoing CSR immutable graph | 64+(N+1)*wO+E*(wN+4+1+1) |
| Procedural immutable graph | 64+16*K |
| Stable ID table | 0 (implicit immutable source/slot coordinate in both synthetic layouts) |
| Explicit reverse CSR, only if an event learner needs it | (N+1)*wO+E*wE |
| Mutable dense edge weights, arrival and eligibility | 12*E |
| Sorted changed weight records | M*(wE+4) |
| Sorted timestamped plastic state records | L*(wE+4+4+8) |
| Independent page directories, kept resident | (J+1)*width(M)+(J+1)*width(L) |
| Dynamic neuron payload | N*(5*4 + 2*D*4 + D + 8) |
| Two frontier ID buffers, fail closed if capacity exceeded | 2*Q*wN |
| Optional packed event sort ping-pong workspace | 2*A*K*(wN+wE+4+1+1) |

The explicit CSR storage uses a row offset array, target IDs, initial
FP32 weights, delay bytes and type bytes. An original-weight baseline
is retained in dense learning; updated weights and the two traces are
additional buffers. A regular fixed-degree explicit graph could derive
some of its offsets/metadata from its own regularity, but the table
above intentionally compares against the stated explicit CSR format.

For the common four-delay scenario each neuron holds 64 bytes:
voltage, adaptation, excitatory/inhibitory conductance, post trace (5
FP32 values), both four-slot FP32 pending rings, four bytes of spike
history and one u64 last-update timestamp. The timestamp is reserved
even for dense comparison; it does not establish a valid lazy update
algorithm. Both frontier buffers reserve capacity Q=N by default.
Neither a reduced capacity nor an empty next frontier allows silently
dropping spikes. Event records are not otherwise materialized: the
reference streams in source/slot order. A future parallel stable
reduction may require the optional sort workspace **plus** backend
scratch and alignment; atomics can change FP32 reduction order.

Changed weight and plastic record occupancy are independent. A
weight-only record uses the stable edge ID and new FP32 weight. A
plastic record uses the stable edge ID, FP32 arrival and eligibility
and the u64 last-update step. The latter is a space plan, not an
exact lazy-decay implementation. Between events the current dense
rule can change both traces even on edges whose weight did not change.
No edge-local state is discarded by the existing model. If L=E,
the timestamped overlay itself can cost more than dense arrays,
and that must be visible when selecting a backend.

Topology is immutable in this experiment. Structural addition/removal,
target changes, real connectome exceptions and graph revision IDs
would need separate explicitly bounded delta records and both
directions of lookup; they are **not counted or implemented** here.
No measured connection may be replaced by a synthetic one. Actual
graph compression needs a lossless source-to-template reconstruction
and residual density measurement before applying this architecture.

## Analytical scale results

Decimal GB (10^9 bytes), K=16, D=4, Q=N, A/N=0.1%, M/E=1%, L/E=1%,
P=4096. Resident bytes include static graph, packed persistent neuron
state, both frontier capacities and the selected learning buffers.

| Neurons | Edges | CSR fixed GB | Procedural fixed GB | CSR dense-learning GB | Procedural dense-learning GB | Proposed procedural sparse-learning GB |
|---:|---:|---:|---:|---:|---:|---:|
| 1M | 16M | 0.236000 | 0.072000 | 0.428000 | 0.264000 | 0.076482 |
| 10M | 160M | 2.360000 | 0.720000 | 4.280000 | 2.640000 | 0.764820 |
| 100M | 1.6B | 23.600000 | 7.200000 | 42.800000 | 26.400000 | 7.648196 |

For 100M/K16, CSR graph alone is 16,400,000,068 bytes. The
procedural immutable graph is 320 bytes; the neural-state payload is
still 6,400,000,000 bytes and both frontier capacities add 800,000,000
bytes. The 1% changed-weight and 1% plastic-record case adds exactly
128,000,000+320,000,000+195,328 bytes. This is not evidence that 1%
occupancy is achievable under the current rule. In the 100M/K64
sensitivity case E=6.4B, IDs and offsets become 64-bit; CSR fixed
resident is 72.0 GB, procedural fixed 7.200001 GB, procedural dense
learning 84.0 GB and the same proposed 1%/1% sparse state is 9.504196 GB.
The analytical JSON also includes a 1% changed/10% state case and
10%/10% case to expose this dependence.

### Checkpoints

The referenced checkpoint envelope is 128 bytes (including the immutable
graph digest), dynamic neuron payload, **used current** frontier A*wN
(with a barrier at which the next frontier is empty), all mutable
learning state and the serialized overlay indexes if present.
The immutable graph is separately retained and digest-verified.
Self-contained checkpoint size adds the immutable graph bytes. The
synthetic fixture verifies payload lengths; it does not implement a
production checkpoint parser, resume semantics or an I/O benchmark.

For 100M/K16, reference checkpoint payloads are 6,400,400,128 B (fixed),
25,600,400,128 B (dense learning) and 6,848,595,456 B (proposed 1%/1%
overlays). The last is about 6.38 GiB, requiring at least 6.38 seconds
at an illustrative sustained 1 GiB/s payload transfer, or about
0.106 GiB/s averaged over hypothetical 60-second checkpoint intervals.
Self-contained CSR fixed adds 16.4 GB; procedural fixed adds only
320 B. Actual fsync/codec/checksum time, disk format, allocator
workspace, record growth, rebuild cost and peak restore coexistence
are not measured.

## Event work and cold/warm paging

Exactly A*K outgoing events are emitted for one spike per active
source, and A*K incoming edge candidates are obtained by the inverse
generator for a postsynaptic learning event on every active target.
Expected distinct incident edges for uniformly sampled distinct
active neuron IDs are
`2*A*K - E*A*(A-1)/(N*(N-1))` because the topology has no self edges.
An explicit source-major CSR learner requiring reverse event lookup
may need the optional reverse CSR index; a dense learning sweep
instead still visits E edge records per step. The minimal serial
ring add is 8 logical bytes per delivered event (FP32 read and write).
Actual integration work remains N neuron updates for a dense
integrator, and both dense FP32 traces require 16*E logical read/write
bytes if updated on every edge each step. A sparse time-step/learning
replacement requires exact semantics and held-out validation, not
only reduced memory bytes.

The sorted sparse directories let a source-local lookup binary-search
its page, then merge the relevant row records with K generated edges.
The toy fixture counts actual comparisons; the analytic model reports
a conservative lower-bound-search comparison limit for the balanced
record distribution. Skewed learned occupancy can be worse. Incoming
lookup can either group affected sources or perform one page search
per event. No claim of constant-time arbitrary learned-edge access.

For source/target pages, we calculate **exact marginal occupancy under
uniform distinct active IDs on this particular circulant topology**.
For a page, form the union of translated preimage intervals whose
neurons can cause that page to be touched. If that set has S neurons,
hit probability is 1-C(N-S,A)/C(N,A). Translation invariance makes
all full-page marginals equal; tail pages are accounted separately.
The dynamic union uses source plus forward recipient pages. Learning
overlays use source plus inverse-event source pages. We assume even
per-page record occupancy (floor cumulative allocation) for analytical
overlay payloads, not actual learned distribution.

Cold logical source-page payload includes CSR range reads of static
records and its row pointers (the shared boundary pointer counted per
page request, even if physically cached). Procedural graph header/table
and sparse directories are resident startup metadata. The cold-page
scenario charges full packed dynamic/overlay page payload on a miss,
including fields not necessarily accessed; it **is not per-access
memory traffic of an in-memory GPU kernel**. A hypothetical warm
scenario assumes a 90% byte-hit fraction, not observed hit rate.
A prefetch transfers the same bytes earlier; it cannot prepare an
unknown future frontier without a separately justified predictor.
Known current frontiers permit deterministic forward and reverse page
generation. Reported cold/warm GiB/s multiplies these payloads by a
5,000 steps/s scenario (0.2 ms/step), not a performance measurement.
Dirty writeback is separate; the all-touched-pages-dirty scenario
is included, with overlay record growth excluded.

At 100M/K16 and uniform 0.1% activation, 24,009 of 24,415 expected
source pages are needed and effectively every target/dynamic page is
touched at P=4096. Logical sparse-learning cold page read is about
6.848 GB/step, or 31,888.5 GiB/s at 5,000 steps/s. Even the assumed
90% byte-hit scenario requires 3,188.8 GiB/s of cold miss payload.
Thus cold paging near real-time is not rescued by removing the static
CSR graph.

### Page size and ultra-sparse sensitivity
100M/K16, both proposed overlays at 1%. No physical block rounding.

| Page neurons | Active fraction | Expected active+target page count | Both sparse directory bytes | Cold logical read MB/step | Cold GiB/s at 5,000 |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.001% | 16,954 | 25,000,008 | 37.15 | 173.0 |
| 4096 | 0.001% | 12,249 | 195,328 | 3,435.68 | 15,998.6 |
| 32 | 0.01% | 165,467 | 25,000,008 | 362.60 | 1,688.5 |
| 4096 | 0.01% | 24,391 | 195,328 | 6,841.53 | 31,858.4 |
| 32 | 0.1% | 1,311,678 | 25,000,008 | 2,874.36 | 13,384.8 |
| 4096 | 0.1% | 24,415 | 195,328 | 6,848.00 | 31,888.5 |

Even at A=1,000, outgoing exact event count is 16,000 and the finest
whole-page payload scenario still needs ideal 173 GiB/s cold read.
At an illustrative 25 GiB/s link, 37.15 MB needs about 1.38 ms
without compute, writeback or latency, versus the 0.2 ms step target.
Smaller tiles trade off directory overhead, page/launch overhead and
potential locality. Candidate optimization priority: retain a resident
hot dynamic working set, exploit demonstrated spatial/temporal
activity locality and hierarchy, use exact per-event state updates
only where valid, and page genuinely cold data asynchronously. Do not
treat SSD as equivalent to live GPU memory. Measure real graph
locality, record occupancy and precision before selecting page sizes.

## Unified MPS versus discrete CUDA

- **Apple MPS / unified memory:** the CPU/GPU use a shared physical
  memory pool; there is no discrete VRAM copy requirement for every
  tensor, but the OS, CPU and GPU allocations compete for capacity.
  MPS driver allocation, recommended working-set size, reserved
  system memory, allocator scratch and pressure must be separately
  measured. Shared memory and OS paging do not eliminate
  GPU residency, memory bandwidth or SSD latency. Do not equate
  nominal unified RAM with a usable GPU budget.
- **Discrete CUDA VRAM:** resident device pages and host backing
  copies can occupy separate pools. A host/device transfer or
  managed-memory migration may be necessary for a missing page;
  actual migration granularity, bus throughput, TLB/cache behavior,
  device allocator/launch overhead and synchronization are not
  represented by these packed bytes. Host or SSD backing can add
  additional copies and transfers. SSD-to-host and host-to-device
  bandwidth/latency must be considered separately.
- Model launch/cache/sort and checkpoint peak memory before any actual
  allocation. No measured Apple/NVIDIA/SSD capacity, bandwidth,
  throughput, energy, costs or performance prediction is supplied here.

## Reproducible bounded CPU reference

```sh
python -m unittest discover -s tests -p test_procedural_memory_scale.py -v
python -m evaluation.procedural_memory_scale --output results/procedural_memory_scale.json
```

The reference enumerates 48 arithmetic memory/activity/occupancy
scenarios and 12 page-size sensitivity cases without constructing
those large networks. The default actual CPU fixture has 257 neurons,
4,112 edges, 41 sparse changed weights and 102 separately serialized
plastic records. It constructs the explicit CSR and procedural
streams, verifies every stable forward/reverse edge, exact packed
layout and checkpoint lengths, and compares deterministic serial
FP32 delayed-ring output bytes. Five frontiers × 128 outgoing events
are checked; the repeated frontiers demonstrate a fully resident toy
page cache with zero misses on repetition and a deliberately
capacity-limited simulated LRU with misses/bytes. This is a page
request simulation, not RAM, SSD or GPU I/O. Auxiliary Python objects
used in the tiny fixture are not the packed-layout memory claim.
Ten CPU tests also exhaustively verify small combinatorial occupancy,
directory boundaries, 32/64-bit transitions and exact byte formulas.
