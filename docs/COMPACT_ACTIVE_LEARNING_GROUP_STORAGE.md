# Exact opt-in live storage experiment: unused active-learning group copies

**Status:** local isolated CPU eager active_csr candidate; original sources
and all default/native/fused paths unchanged. Pure bounded logical-buffer
tests executed locally. Nine actual CPU Torch tests are mandatory in normal
CI discovery and have **not been executed locally** (no Torch in the
preparation environment). No GPU, throughput, allocator RSS, real-system
peak, biological or human-scale validation is claimed. Root review and
independent actual tests required before any remote PR or adoption.

## Source audit and why the reduction is exact

Audited public main `349e441231afba2fb26a3e91c04b367ff98042b9`,
tree `ddad942a781f92341081d3ea22a96b1f7e1e046a` (#586).
Its preceding compact neuron-field checkpoint prototype is validated for
small exact CPU storage/continuation; it still restores dense active
voltage/adaptation. The new experiment is separate, actual live **retained
static group tensor backing storage**, not another checkpoint wire format.

`core/execution/prepared_heterogeneous_circuit.py` Git blob
`8445756e0846bda7d20be29759bc52af1ca4f2ed` owns the private snapshot and
exact graph guard:

- `_prepare`, 188–200, creates every delay/polarity group with a row-ID
  vector, gathered pre IDs, gathered post IDs and gathered original fixed
  weight vector. For active_csr it additionally builds stable outgoing
  group-local order and source-pointer arrays from the source endpoints.
- Fused paths return before constructing those per-group vectors (173–187).
  They are **not** candidates for this reduction; do not claim memory or
  performance improvement there.
- In ordinary active_csr, `_run_tensor_chunk` 524–541 builds active
  presynaptic IDs and calls `_project_active_group` with rows, post, fixed
  weights and plasticity. It does not read group-local pre IDs; pre-derived
  order/pointer already select stable original rows. Dense mode reads pre
  and is not eligible.
- `_project_active_group` 286–303 reads the group fixed-weight copy only
  when plasticity is None. In a validated actual learning circuit,
  original `_simulate_body` creates real learner state or validates
  incoming full checkpoint with required plasticity before starting the
  numerical chunk. Local pair and three-factor learner each always retain
  native learned weight tensor. Original projection selects learned
  emission-time weights through group row IDs before original STDP update.
  A fixed-weight path or omitted/malformed plasticity therefore must never
  reach a trimmed group.

The test-only `CompactActiveLearningGroups` subclass uses the unchanged
complete original constructor first, then verifies **actual** expected
learner class, mode, CPU FP32, original graph identity, private group rows
and exact pre/post/fixed words including signed zero, complete stable
group/delay/polarity row coverage, original outgoing argsort and pointer
values against owned graph. Verify each removable tensor backing storage
is distinct from all surviving group arrays, original canonical graph,
guard, sign guard, prepared parameter and decay arrays, any existing learner
delay tensor, and non-None three-factor learner scalar budget. Only then replace
two unused group-private slots by `None`: pre and fixed-weight copies.
Do not store them in a log or another list; retain only weak references to
check that original tensor objects are no longer strongly held.

Original group order, row/post IDs, actual outgoing order/pointers, all
canonical graph fields including initial weights, exact graph mutation
guards, full neural/learning state, E/I pending rings, checkpoint schemas,
run transaction and numerical code all remain exactly those of the
original. The candidate `_check_static_graph` invokes original guard
first, then checks expected mode/learner/canonical graph identity and
compact group identity. It denies altered modes or missing learner,
nonnull plasticity is required before calling original numerical body,
and no result is committed by an unsupported path. The intended public
contract is a validated original `simulate` call with intact private prepared
arrays. Original graph guards cover the original canonical graph; the
experimental mode/learner/layout checks are not an exhaustive private
mutation, transitive integrity, or adversarial security mechanism. In
particular, post-preparation mutation of private group rows/post/CSR arrays
is outside the supported contract, as in the original baseline.

The constructor requires actual CPU FP32 reference eager dynamics/learning,
projection active_csr, reference validation, no flat-history experiment,
exact original config type, nonempty neuron population and actual pair or
three-factor learning. Optional existing zero-reward skip/recheck flags
remain unchanged. Unsupported fixed, dense, fused, compiled, range,
FP64, GPU, missing learning, alias, malformed layout or source drift fail
closed; never silently switch algorithms. A caller may separately choose
the ordinary unmodified engine; no automatic fallback. Keep every
existing native memory cap and biological gate. Test fixture imposes an
additional small independent cap (N<=4096, E<=65536,
conservative baseline private layout <=16 MiB), not a new production
admission rule. The specified 29 existing core source **file bytes** are
checked against exact Git blobs before actual source imports. This is not
a proof of complete transitive import identity, Python interpreter or
installed PyTorch/library build identity; use an independently reviewed
pinned checkout and existing environment.

**Preparation peak is deliberately unchanged.** The original constructor
first allocates the full layout. This prototype then releases proven-unused
copies; it is not an allocation-time improvement. It also performs bounded
extra integrity checks. CPU tensor objects may be freed without returning
pages to OS/caching allocator. Live unique backing-store bytes attributable
to group tensors are the measured target; process/RSS/VRAM/peak/latency are
separate later measurements. After real continuation evidence a separate
reviewed candidate may avoid those two allocations in the first place.

## Exact logical storage arithmetic and fabricated measurement

For FP32, each of E grouped edges contributes to private group/outgoing
layout in the original:
- group row ID 8 B, pre 8 B, post 8 B, fixed weight 4 B;
- outgoing stable group-local order 8 B, and one INT64 pointer per source
  boundary for each of G groups (N+1 positions).

Original = 36E + 8G(N+1), compact = 24E + 8G(N+1).
Exact contiguous unique-storage saving if actual independent backing stores
match this source = **12E bytes**. All original graph/guard and actual
plasticity state bytes are separate and unchanged. No change to pointer
or canonical graph index dtype.

Measured local **fabricated independent stdlib byte buffers** for
N=3, E=5, G=4, not actual tensors/engine: 308 B before, 248 B after, 60 B
removed including pointers. A second arithmetic fixture at N=32,E=512,
G=8 removes 6,144 B. Pure tests verify size formula, exact empty layout,
strict cap/error handling and before/after actual packed stdlib buffer
lengths. These do not prove a live backend result.

Actual prospective CPU test uses five known synthetic edges, mixed
delay/polarity groups including parallel E edges in the same group, and
independently counts unique `untyped_storage().nbytes()` of real group and
outgoing backing tensors (deduplicated CPU device/data pointer/size,
tight contiguous storage), plus verifies removed stores cannot alias
canonical graph/guards/other surviving tensors. It must observe actual
308 -> 248 B (60 B), absent strong references and unchanged surviving
arrays. No claim that OS RSS falls by that amount.

Illustrative arithmetic outside the small prototype cap, not run:
- at 65,536 neurons, degree16, 1,048,576 edges, G=8,
  41,943,104 -> 29,360,192 B, saving 12,582,912 B (12 MiB);
- at 131,072 / 2,097,152 edges, G=8,
  83,886,144 -> 58,720,320 B, saving 25,165,824 B (24 MiB);
- 100M edges would save 1.2 decimal GB of these private arrays, **if** a
  future actual allowed layout had exactly the same exposure, semantics
  and storage independence. Degree16 gives 192 B/neuron for these arrays.
  None of these large cases was allocated, and original learning element
  and device guards are unchanged. The prior 712 B/neuron arithmetic
  subtotal counted canonical graph and logical state, *not* this prepared
  private layout; do not subtract the above from it or claim 64GB model
  capacity. Full live state/layout, duplicated private/static guards,
  graph construction, parameters, compiler, tracing, allocation scratch,
  OS and I/O budgets remain. 64GB practical scaling needs independently
  validated resident compression/real allocation and sequential measured
  stages. No approximate low-bit weights or lost dormant neuron state.

## Required validation before any integration

Executed only:

```sh
python -m unittest discover -s tests -p test_compact_active_learning_group_plan.py -v
```

3/3 local pure stdlib tests passed; no actual GPU, model or Torch import,
and no system-memory measurements. The code parses as Python AST.
Nine actual test methods are separately normal-discoverable, mandatory:

```sh
python -m unittest discover -s tests -p test_compact_active_learning_group_cpu.py -v
```

No actual method skips or synthetic replacement if Torch missing: local
actual result remains unknown. The future small CPU tests require exact
original source pins, actual pair, reward, and competitive learning,
independent original active_csr eager baseline and bare original reference
engine. Candidate vs same-mode baseline every full trace and entire
canonical checkpoint must be bitwise equal, including sign. Independent
reference uses existing prepared reference tolerance (analog rtol=1e-4,
atol=2e-3, exact spikes/nonfloating), no relaxation; require full checkpoint
comparison. Five predeclared split points (1,2,3,5,8), both directions
canonical restore, one real disk roundtrip per mode, exact step, graph
fingerprint/identity, unchanged original snapshot, all learned weights,
eligibility, traces, pending E/I, conductance and final state. Retain
nonvacuity, actual changed learning weights, actual arrival/post/history,
eligibility when required, real E and I pending events. For competitive
mode, predeclare first positive reward immediately after paired fast
arrivals and post event; uncapped incoming total must exceed exact initial
cap 1.0, capped respects existing tolerance; if inconclusive, fail/abstain,
do not retune on results. Preserve zero/signed rewards and fixed inhibitory
identity. Test empty graph, invalid/missing learning checkpoint, deliberately
aliased removed weight storage against both non-None learner budget and owned
graph, direct private no-plasticity call rejection before original numerical
body or ring mutation, allowed original
recheck_configuration=True/skip_zero_reward=False exact continuation,
actual graph caller isolation and existing private signed-zero guard,
intermediate overflow rejection before exposing a committed result,
unsupported modes and private mode mutation, and clean ValueError on a
malformed non-tensor storage slot before Tensor dereferences. Restore
original Torch thread count.

No original runtime change, no default, deployment, native/fused claim,
large test, speed claim or remote mutation. Only after real CPU validation
and independent review may a separate opt-in allocation-time/accelerator
proposal be considered; future changes must preserve the actual prior
results and quantitative correctness, resource and biological gates.
