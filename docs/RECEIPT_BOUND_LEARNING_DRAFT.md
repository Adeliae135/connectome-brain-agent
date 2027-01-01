# Manufactured receipt-bound learning candidate V2 (prospective revision)

2027-01-01 UTC. V2 revision after independent reviewer REVISE on V1.
UNEXECUTED, NO PR, second independent review pending. V1 owner-private
handoff remains unchanged. No final merge or CI authorization. No
repository files were changed, no numerical test or scientific run was
performed, and no resource allocation was made. This source draft has
not been reviewed or imported. New source paths only: the isolated
implementation, tests, and this English usage/pin record. This is not a
runtime, default sensory mode, or live action enablement.

Design input: receipt-bound-spiking-learning-prospective-20270101.zip
(9,084 bytes, SHA256
1932ed7d7fd896438444d8763c55ba892ccdbebc26ff044cb0eaa9dfc69ebcee).
Its three files were examined read-only. The original preregistration
and its scientific limitations remain controlling. This draft is a
separate implementation proposal, not evidence of scientific execution.

## Scope and use

ReceiptBoundLearningSession is an opt-in manufactured FP32 CPU
reference boundary. Bind an independently reviewed immutable
configuration, synthetic source digest, mapping, actor and session.
Use one row of 1..16 neurons, 1..256 edges, delays <=16, windows of
1..16 steps, at most 64 windows, 0..5000 pA and no excitatory budget.
No ambient CPU autocast, implicit fallback, held response, bare scalar
reward, live clock, device action, ANN update or real-world task claim.
The actor verifies effect, observation and mapping independently; SHA256
and typed metadata establish integrity, not authenticity or effect.

The actor executes a manufactured command, verifies its acknowledgment,
observation and exact current mapping, then issues an exclusive
preexecution admission token bound to the current canonical anchor,
exact experience, current bytes and optional already-sealed outcome.
Any numerical admission token is distinct from commitment. The actor
owns exclusive stream state. A successful admitted proposal calls only the existing
PreparedLearningCircuit.simulate reference once. The native cached
config_fingerprint is read as a property. The existing owning
reference static graph check and exact wrapper/prepared configuration
fingerprints are rechecked before and after actor callbacks and
numerical work. Config source/geometry/tensor guards are repeated
after copy. Require no CPU/GPU autocast, FP32 default dtype and
highest matmul precision (even though the lane is eager reference). The signed
FP32 outcome of the immediately prior committed experience is
injected only at offset zero of the next valid observed window;
otherwise reward is zero and prior outcome expires. Missing observation
has no fabricated input or time advance. Native delayed three-factor
STDP and all checkpoints stay unmodified. Native emission-time ring
weights precede the same-step reward update; eligibility may include
fresh local events and is not cleared by reward. In-flight events are
not reweighted. Zero reward freezes weights only.

The caller can inspect describe_offer (digest only) and staged_record
(a separate copy, not an authoritative state). An independent actor
reviews the staged candidate and issues a distinct one-use grant.
Commit validates and consumes that grant for exactly the staged digest,
then accepts only the canonical colocated ledger+snapshot reference
reported by the actor; it does not simulate. Commit preflight digest
mismatch before any actor call is non-consuming and can be corrected
only by presenting the original digest. Other definite pre-commit
validation drift after admission, or actor commit False (contractually
no commit), must idempotently terminalize/abort the claimed slot and
resolve the unchanged canonical record. An exception or ambiguous
response from actor commit or canonical read can follow successful
commit: never abort or replay, only resolve. Unknown admission
response similarly never invokes simulation and remains unresolved.
Actor admit False means contractually no token consumed. The explicit
phase state blocks callback reentry even though RLock permits nested
same-thread locking. An ambiguous or failed attempt cannot rerun.
Reconcile reads the terminal canonical record and never calls
simulation; an aborted scope remains terminal. The staged trace is
hashed after making an owned copy, before commit and after actor
callbacks. Normal trace publication requires an independently checked
owned publication copy. Reconcile never returns a recovered trace
regardless of in-process availability; only canonical state and terminal
status are recovered. No staged admission or grant may cross a
checkpoint. A fresh session must open only the actor's authentic,
canonical committed state.

The required trusted actor methods are:

- open(scope, genesis_anchor, genesis_record) -> (anchor, record):
  verify allowed scope and independently determined genesis before
  initial open; return canonical current record or refuse unresolved/
  terminal scope. Never accept caller-minted scope/anchor as authority.
- admit(scope, admission_token, anchor, request) -> True:
  consume one exclusive preexecution token; verify actual synthetic
  applied action and outcome/observation issue ordering. Explicit False
  guarantees no token consumed; exception or other response unknown.
- commit(scope, commit_grant, anchor, request, candidate_anchor, record)
  -> True: consume the separate grant and atomically commit exactly
  the ledger+native state reference. No silent partial commit. Explicit
  False guarantees no commit; exceptions/other responses unknown.
- read(scope) -> (anchor, record): authoritative committed pair.
- abort(scope, request): idempotently terminalize safely claimed failed
  slot after a definite no-commit phase, never roll back a completed
  canonical commit. Reconciliation confirms authoritative state.
- resolve(scope, request) -> (status, anchor, record): COMMITTED or
  ABORTED with canonical state; idempotent nonmutating lookup; refuse
  ambiguous status. PENDING/unknown remains unresolved.

Tests contain only a synchronous, manufactured in-memory actor with
independently initialized allowed scope/config labels and genesis before
open, exact token identity and terminal record. It is without cross-process
durability, concurrent atomicity, persistence,
cryptographic authentication or real-world authority. It is never a
production default. A separate durable authority with exclusive
admission and canonical record+snapshot atomicity is an unresolved
prerequisite to a production, crash-safe claim. The explicit
in-process actor trust boundary is not protection against arbitrary
code with access to the learner's internals.

## Prespecified numerical control

New separate FP32 fixture: 3 neurons (exc, inh, post), capacitance 10
pF (manufactured arithmetic, not biological), three original edge
types (exc weights 0.5/0.5 nS delays 1/3, inhibitory 2 nS delay 2,
all to post), dt=0.2 ms and one substep; one batch row, 12 steps,
window=4; 5000 pA at t0 presynaptic neurons, t2 post, t6 presynaptic
neurons, otherwise 0. No artificially seeded neural/plasticity
history or tune-by-result. Candidate reward is at t4. The t6 pulse
is the separate prospective witness for later emissions using the
new weight. If natural eligibility or spike support fails, report
fixture failure and preserve exact conditions; do not relabel or
tune by result. Verify native exact reference full-vs-split,
zero/absent, positive/negative, skip-on/off, fixed/zero parity,
raw tensors, inhibition preservation, postreward emission, malformed,
held/foreign/stale/gap/replay/missing cases, current dtype/shape/alias/
backing/mutation, actor callback drift, zero simulator call spies, explicit
zero/negative-zero raw outcome bits vs absent receipt, exclusive
synchronous fork admission, terminal failure, invalid grants (including
admission token), staged native/trace drift, callback reentry, canonical
reconciliation and external-anchor restoration with rehashed tamper.
No signed-zero arithmetic performance claim. The independent expected
literal [12,1,3] FP32 tensor is separately specified in the test, not
constructed from the command list. Known SHA256 of its 144 raw little-
endian bytes: 5f28bb7260a940ad4545246f51aede6f3f5e01fa8d92ac78a2daefb8ef533f8d;
canonical tensor digest: f53b8561923dd3200a7ec05458df168a461914d3e6cf82769b0e170d386ce548.
Both are independently computed from literal IEEE FP32 bytes, not a
numerical simulation. All tests remain unexecuted. Do not repeat
previously consumed experiments or weaken existing bounds.

The existing FP64 native fixture and
test_reward_preserves_inflight_events_and_changes_later_emissions
remain independent and unmodified. In the original proposed t4
receipt reward timing the t4 emission occurs before the reward;
no later-weight emission witness follows merely from that FP64
protocol. The new FP32 fixture is a different bounded engineering
case, never a reinterpretation of earlier measured evidence.

## Required independent source review and pins

Pinned repository Adeliae135/connectome-brain-agent base main
ea5ff5214c807783cc6aef2d5b2ffd2b2a4f9de0, tree
57ce5bbb3d2eab4bb97ccd2000f3ce3716932d3b (post-#655 merge, final
verification not asserted here).
Repository-relative Git blob SHA1 pins below were fetched from this
exact base (53/53 exact matches from full nontruncated tree; previous
53-pin V1 manifest unchanged). The legacy-path alias and package-init dependencies,
native state checkpoint, compiled modules imported by the eager
loader, preexisting native reference tests, and current #653
context have been added to the earlier protocol pins. These are
not claims of installed Python/Torch binary closure or execution
qualification. Compiled optional and Metal backends are not used.
Main-agent/perception/runtime source entries are context pins;
the draft must not import or alter live paths. No exact source is
to be staged until final #655 gates, independent second review of
the actual three V2 decoded files and native closure, and ordinary
authorized verification admission. Source-only status remains.

Review items: inspect V2 exact source for strict tensor backing/stride/
layout and signed zero; native trace output layout; owned trace hash;
no post-hash mutable alias; exact receipt type/role/clock; separate
external admission and grant; expiry/replay against authoritative
ledger; definitive abort vs ambiguous commit/read phase; nested callback
reentry; canonical state only on reconciliation; actor must verify
actual observation digest and map current, which does not follow from
typed IDs alone;
source pins and no default-path modifications; observed scientific
limits of both fixtures. The current draft is not a durable actor
or a claim of global exactly-once behavior. The synchronous fake is
not approved for application work.

Git blob SHA1 and repository path:

53f3da0dbb0a9f04cc98b524bffe509185dda917 core/__init__.py
6c76687cb0abccfdada099fd921caa1ccd6e152b core/execution/__init__.py
8297da51dd6f8746130ca6de017f4f67b759cc3f core/dynamics/__init__.py
3a268510c1693681a3b52860a164d145247a2651 core/connectivity/__init__.py
e5be4a0bd3ebfa8dd30cb514f94d3e724a262757 core/plasticity/__init__.py
8f135acb6a6300987414104e8924a502d2c62814 core/_legacy/__init__.py
611654d7f130c5a3f7c8e987afeded9958fbedf8 core/state/__init__.py
928352bde523e8f6fc2327cfcc423e76763546f0 core/_legacy/adaptive_dynamics.py
71fe334b904e7678f63a6080ca8026fb78310630 core/_legacy/heterogeneous_adex.py
510b953ed0242adbc8e6f0cd160a684f3d475378 core/_legacy/heterogeneous_adex_runtime_state.py
3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2 core/_legacy/heterogeneous_adex_circuit.py
a7870d426d7cbbe99f3db9380be639b92d1fc54e core/_legacy/sparse_connectivity.py
4ef67397dff2d5faf791a16d4dab2f409b8c3d28 core/_legacy/delayed_pair_stdp.py
37a295d126c41af59dee604b85e8b0a0c85340ce core/_legacy/synaptic_plasticity.py
6a687db1f50d78e02961207676db892510f0e917 core/_legacy/eligibility_traces.py
adfae430d5df159c7eeaf1bf2ca40d6af9ae2976 core/_legacy/delayed_three_factor_stdp.py
fd9d11aba94fbc426e7a8bc8baf87106072c8cc3 core/_legacy/prepared_heterogeneous_circuit.py
774eed9b675cbbcfae1340e7fd9af4fa3a21f18d core/_legacy/compiled_dynamics.py
609a501d6297c58c92bce46721d0900875865286 core/_legacy/compiled_group_projection.py
c40f633bda0df0280c4ce575d1282ff77a5a163b core/_legacy/compiled_plasticity.py
cd0ea154b8d1b777dd41aca8eae3291966ec37a0 core/_legacy/brain_state.py
fc5ca48c763301601bfe5e7469962593b2a97818 core/dynamics/adaptive_dynamics.py
f67ea2967343bb4ed25e7dec27a5fe2e2207b151 core/dynamics/heterogeneous_adex.py
52bd1333c10cc1ef9a26618acc44e408441bcfa6 core/dynamics/heterogeneous_adex_runtime_state.py
fb3f43d84ffed2abf0539391c293c72ab313eea0 core/dynamics/heterogeneous_adex_circuit.py
00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6 core/connectivity/sparse_connectivity.py
ec5261594801194559354843a10d519c747d7309 core/plasticity/delayed_pair_stdp.py
5a096c64e84ed4c38090d63c1a5881cdd636843a core/plasticity/synaptic_plasticity.py
aa45d4da9692426f17f691990c74e4130fa3a62d core/plasticity/eligibility_traces.py
563a2f8282c0aa63070a9d4de520f28c3773bc34 core/plasticity/delayed_three_factor_stdp.py
8445756e0846bda7d20be29759bc52af1ca4f2ed core/execution/prepared_heterogeneous_circuit.py
d20587a3bb804570c445442f1ad84126957c7e9c core/execution/compiled_dynamics.py
751b0c602da47b8dc79fa6b073f5611f4b889ea0 core/execution/compiled_group_projection.py
062a84da928db0c970c1ca035853cfffe3dc1976 core/execution/compiled_plasticity.py
e7dba6f30b492a448912122d32c16b2902de6bbb core/execution/learning_execution.py
daad017e904e8d639baf3877da8beafcd471f0e2 core/state/brain_state.py
c371c3521efa38ac1e1cd201af739189642190e2 tests/test_delayed_pair_stdp.py
05d1252158706a2ed9930b42f1969c29307c08c7 tests/test_delayed_three_factor_stdp.py
8f098bad4e7b0b37427abe70355ee51ccb1768c2 tests/test_heterogeneous_adex_circuit.py
08ab3dd18241aa8c211831d6d35f633e3df504b5 tests/test_prepared_heterogeneous_circuit.py
46ab629283070360bbf6e5d218cd9b274f60da14 main_agent.py
2ba726c57f39d0952227d389085db6a20f782f43 docs/AGI_ROADMAP.md
1429572323077957545e6485797b85a2b4c9c329 effectors/action_executor.py
dd50b77818c4748b471678fa91b1f95c862cb204 perception/contracts.py
0db1eb37405a82a1fea0377d9194f420717d92aa perception/sensory_agent.py
9bae7b284d0a3b99d41c4fcef540ee0da3105312 perception/sensory_cortex.py
d115c7710193204a33206a4abb10169e8cdb9f5c perception/spiking_thalamic_gate.py
2aa2b514894434aa07119897c2a3af757c5f7347 perception/spiking_cortex_bridge.py
6efaa105f254681417bf26020cccfeecc34a2d1c perception/thalamus_gate.py
3fff8992e899d2667c4122b3670538886f6de662 perception/top_down_learning.py
615507ffe9ff1c4d3ba2398e84fa5e185abcffd0 runtime/daemon.py
479f8f9fad6cd29a0f977a9a86896747927ea386 runtime/persistence.py
f872b354baf713f9c075fa5e7e18104820c74659 runtime/session.py

Additional contextual comparison pin, not imported or run by this draft:
eed3730dd630881650f3dcdd2e08dd6a8dff5e0b tests/test_prepared_learning_circuit.py
