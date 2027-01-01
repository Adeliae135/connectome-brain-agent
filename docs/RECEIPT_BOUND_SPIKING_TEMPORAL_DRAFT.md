# Receipt-bound native excitatory recurrence and feedforward-inhibition temporal pilot
# Prospective Step 1 source-only draft V3 (2027-01-01)

Status: UNEXECUTED / NO PR / independent exact provenance re-pin review pending.
Preserve V1 and V2 private draft bytes unchanged. V2 accurately
labels excitatory recurrence/feedforward inhibition and requires
actual inhibitory output and caller-owned copy isolation. V3 changes
only documentation base/provenance and source/context pins after #658
final completion. Implementation and tests are byte-identical to
independently reviewed V2, with no graph, stimulus, parameter,
readout, comparator, acceptance criterion or workload change.
Proposed files only:
- perception/receipt_bound_spiking_temporal.py
- tests/test_receipt_bound_spiking_temporal.py
- docs/RECEIPT_BOUND_SPIKING_TEMPORAL_DRAFT.md (this file)

Original independently reviewed reference main
a25ee461acb1db3259e7a4a69ac9847d41081a36, root tree
1ec6554f71444ab5995af4485a7f26848b5294ec.
Re-pinned after #658 final completion to exact main
334dd5e5fdd0e5bd1e5836bfb9c20a1c5fe5de1b,
root tree 96fb7b493a474da7e19db6638b96a397b88f1d37 (2340 entries, nontruncated).
The confirmed #658 gate completed all six workflows and nine checks;
its candidate ref was absent and four protected paths unchanged.
All 213 prior pinned blobs exactly match the re-pinned tree and
all three proposed temporal paths remain absent. V3 declares the
three newly merged #658 blobs as context-only provenance below;
neither the implementation nor tests import or depend on #658.
If main moves from this exact head, HOLD for independent re-pin
review before any later PR. No source or runtime mutation, test execution, numerical simulation,
real data, held scoring, compute allocation or fresh experiment performed
for this draft.

## Scope and what replaces what

The owner-approved staged SNN roadmap calls for actual SNN computation
rather than adding another tensor-to-spike converter next to the existing
ANN. The first bounded replacement candidate is the temporal processing
contract, not complete cortex, memory, language or default agent. The
current MultiTimescaleOscillatorySSM in core/cognition/oscillatory_ssm.py
is a learned analog gamma/theta recurrence with [B,H] or [B,T,H] inputs,
matching output, caller-owned (gamma_h,theta_h,step_idx) state and no
native voltage or delayed synaptic event state. main_agent.py uses it
in sensory and text paths. This pilot does not alter those paths, train
an ANN or attempt drop-in replacement across all existing API shapes.

The proposed commit_temporal_window helper calls only the existing
ReceiptBoundLearningSession's public stage/commit/snapshot methods and
returns a bounded, fixed 4-lane readout of actual emitted output spikes
and excitatory synaptic currents, plus owned normal-commit trace for
inspection. Returned feature/trace tensors are caller-owned mutable
copies, not an immutable payload; the authoritative trace digest in
the native ledger and canonical state remain unchanged if a caller
edits those copies. It does NOT call MultiTimescaleOscillatorySSM, ANN sensory
projection, trainable readout, previous-label memory or model-inferred
reward. The functional test passes its native features directly into
actual downstream NeuromodulatorAndMetabolism, HemisphericDualCortex
and VolumeTransmissionField (same frozen prior state and module
weights); it spies against any call to the real agent SSM during the
native arm. A separate unchanged actual ANN SSM arm is exercised on
the same observed information/window chronology, not tuned for this
task and not treated as a trained competence comparison. This pilot
is a bounded, prospective opt-in temporal neural computation and
representation. Even if successful, it does not demonstrate a trained
general SSM substitute, robust cognitive working memory, biological
recurrence, human fit, generalization, speed superiority, or AGI.

This is deliberately not a second bridge/actor framework. The existing
#657 session owns native source scope, receipts, current, canonical
ledger and checkpoints, one numerical call per admitted token, distinct
commit grant and authority-only reconciliation. The helper above only
checks the exact proposed stage/geometry/config/experience/current,
invokes the sole native commit, verifies actual canonical anchor/ledger
trace digest and copied normal-return trace, and computes fixed
readout. On failure before commit a native stage may remain outstanding;
retire this pilot and do not invent a cancellation or grant. On
ambiguous #657 commit use only its existing reconcile API; the helper
never creates a readout/trace from reconciliation. If native commits
but a later readout/snapshot/ownership check fails, native anchor is
consumed and no new representation returns; replaying the same
candidate through this helper is refused by #657 public stage
semantics. This helper owns no live ANN state; caller must abandon the
pilot instance/stream on refusal after proposal rather than retry or
fallback. No durable authority, mixed session, independent runtime
phase machine, hidden actor or checkpoint format is introduced.

## Static native feasibility (not measured)

Existing exact contracts:
- ReceiptBoundLearningSession accepts synthetic little-endian owned
  CPU FP32 current, batch one, 1..16 steps/window, 1..16 neurons,
  1..256 recurrent edges and delays 1..16 steps, 0.05..1 ms dt and
  1..8 substeps, 0..5000 pA, bounded signed third-factor reward,
  maximum 64 TRAIN experiences, no held role. Our 8 neurons, 10 edges,
  7-step max delay, .2 ms dt, one substep, 4-step window and seven
  experiences fit these source-level contracts.
- HeterogeneousCircuitConfiguration requires matching ordered
  pre/post/neuron counts, positive delays, finite conductance params
  and graph, nonnegative weights; DelayedPairSTDP validates initial
  excitatory weights inside declared range. A zero-weight feedback
  edge is allowed, but can learn under nonzero modulation; therefore
  the cut arm always uses explicit zero feedback.
- PreparedLearningCircuit actual chronological kernel consumes due
  excitatory/inhibitory rings, evolves conductance and AdEx neuron,
  emits spikes using PRE-update weights into future ring slots, then
  updates arrival/post traces and eligibility/weights. Three-factor
  learning uses preceding (decayed) pre-arrival and postsynaptic
  traces; simultaneous arrival/post doesn't pair.
- No manually seeded voltage, eligibility, queue or spike history.
  Native genesis is the genuine model initial state. #657's snapshot
  already validates full canonical native state, including rings and
  learned weights. Existing reference code, not a new simulator,
  does all numerical work.

Graph geometry (engineered, emphatically not a measured neuron model):
Ordered neurons: context-a 0, context-b 1, relay-a 2, relay-b 3,
shared cue 4, output-a 5, output-b 6, inhibition 7.
Directed edges (source,target,weight nS,delay outer steps,polarity):
  0,2,100,1,E   1,3,100,1,E
  2,0,100,7,E   3,1,100,7,E
  0,5,30,1,E    1,6,30,1,E
  4,5,30,1,E    4,6,30,1,E
  7,5,2,2,I     7,6,2,2,I
The cut arm zeroes only the two feedback edges, keeping dimensions,
delay ring and all other edges fixed. No reward there. This is two
actual *closed directed excitatory cycles* (0->2->0 and 1->3->1), each
period eight outer steps by edge delays. External current is present
only on chosen context node, shared cue, and inhibitory input; output
and relay cells are never directly driven. Inhibitory node 7 has no
incoming connection and is externally driven; its fixed feedforward
inhibitory edges reach the two output nodes, with actual delivery
expected at t10/t26, after t9/t25 readout. No inhibition-mediated
recurrent cycle, causal inhibitory effect on that earlier readout,
empirical inhibitory balance or interneuron feedback is established.
A separately preregistered next-stage circuit with a genuine closed
E/I recurrent path through interneurons and causal output/learning
controls is required; defer until this engineering pilot qualifies.
Do not infer such evidence from this graph or tune this fixture to
try to provide it. This tiny fixture establishes only a prospective
excitatory engineering recurrence with feedforward inhibition, not
real sensory circuit or long-timescale temporal capacity.

All neurons use AdExParameters(capacitance_pF=10,
exponential_threshold_mV=0), other defaults unchanged; note this is
a deliberately nonphysiological threshold for a transparent
coincidence/loop engineering control. dt=.2 ms, substeps=1, excitatory
and inhibitory decay .1 ms, default reversal potentials. Strong
100 nS edges and weaker 30 nS coincidence contributions have a
simple predeclared margin rationale: at resting -65 mV, ignoring
leak/adaptation/exponential terms initially zero or tiny, a 100 nS
conductance has about 6500 pA, one Euler update about 130 mV; a
single 30 nS conductance has about 1950 pA and 39 mV, insufficient
to reach the 0 mV spike cutoff from rest, while dual 30+30 nS
coincident contribution has about 3900 pA and 78 mV. 5000 pA
external pulse similarly has an approximate 100 mV update from
rest. Conductance decays by exp(-2) per step, intended to keep
isolated pulses short. These are analytical first-step estimates
from source equations only, not whole-trajectory predictions or
executed simulation. Actual residual voltage, adaptation, exact
event order and repeated spike behavior can falsify the witness;
if any test fails, preserve negative result, no post-result tuning
or threshold relaxation. The exact parameter set is frozen once
here before any numerical execution. No biological calibration.

Local rule: three-factor arrival STDP with a_plus=.1, a_minus=.12,
tau_eligibility_ms=10, learning_rate=1 and weight bounds 0..200 nS;
other defaults unchanged. All weights have valid scope and both
weak and strong excitatory weights start inside the bound. Weight
change expectations below are conditional on the actual preregistered
spike timing witnesses, not a claim of established learning.

## Locked manufactured chronology and causal controls

Seven windows, 28 native outer steps (5.6 ms under this engineering
dt; not a claim of cognitive time). Each external observation is a
real manufactured buffer acknowledgement with exact current tensor,
unambiguous source, action/application digest, observation digest,
sequence and timestamp. External actor scopes are independent per
arm with allowed scope/config/genesis before open. The test subclasses
existing synchronous ManufacturedActor only for new command schedule,
scope and independently generated observation; no durable/live
authority, no forged/rehashed grant workaround.
A window without a pulse is a valid explicitly observed quiet
synthetic buffer. It is not a fabricated unavailable observation.

- t0: context A pulses node 0 (or context B pulses node 1), 5000 pA.
  No cue/output/relay drive. Control cue-only has no context pulse.
- t1: hypothesized actual relay spike; first weak context-to-output
  arrival alone should not evoke an output spike.
- t4..7: independent quiet observed window.
- t8: shared cue + inhibition external pulses (nodes 4 and 7) in
  all cued arms; context-only omits cue, keeps inhibition. Actual
  recurrent arrival from relay t1 is expected to fire context
  cell WITHOUT external context drive. Cut should not return.
- t9: expected emitted actual relay spike, and actual context-
  selected output spike at coincident context and shared cue arrival.
- t10: node 7 is required to have emitted an actual spike at t8;
  native inhibitory current at both output cells is required to be
  finite and nonzero at this due event. No invented current value.
  It follows the t9 readout; no causal inhibition claim for t9.
- t12: observed quiet window; optional external signed intervention,
  exactly bound to preceding accepted t8..11 observation and its
  actual command/observation identities. Mode +1 vs -1 deliberate
  signed/wrong-value control, zero explicit, absent separate.
  Not inferred from predicted output or an external task score.
- t16: expected actual recurrence from feedback emitted t9,
  BEFORE reward. Its pending conductance increment is unchanged
  by post-emission weight learning. Full analog/spike traces must
  match reward arms through t16 inclusive.
- t17: relay emission AFTER t12 reward, genuine future feedback
  weight used. No cue, no coincident output spike expected.
- t20..23: valid quiet observed window.
- t24: first recurrent feedback arrival from previous t17 emission
  using postreward weights, actual current contrast. Shared cue
  + identical inhibition again. Same external later inputs across
  A/B, absent/zero/positive/wrong and cut. t25 actual selected output
  readout; compare equal spike fraction where prescribed and actual
  current/fixed feature changes, then actual downstream ANN state.
  Likewise node 7 must emit an actual spike at t24 and deliver finite
  nonzero inhibitory current at both output cells at t26. This
  follows the t25 readout. A/B context identity is not provided
  again in any later input.

Readout uses exactly local offset 1, output nodes 5 and 6, four
lanes [sA,sB,IA/(1000+abs(IA)),IB/(1000+abs(IB))], sA/sB are
actual emitted Boolean spikes cast to FP32 and IA/IB are actual
excitatory currents in pA, current absolute limit 100000 pA.
Not normalized across lanes; no external context label, previous
input, learned weights or actor reward enters readout. It can
represent actual silence/subthreshold readout; it is not calibrated
semantic logits or cognition. Return shape [1,4] compatible with
the tiny actual downstream modules in the engineering test only.
No new default state or hidden fallback.

Eight independent receipt-native arms in one bounded prospective
functional test, seven windows each: A absent, A explicit zero, A
positive, A wrong-negative, B zero, A zero recurrence-cut, cue-only
zero, context-only zero (identical inhibition). All actual observed
TRAIN currents/receipts/actor scopes frozen; no HELD role. Total
56 admitted tiny native calls, 224 outer steps if every arm
passes, plus one independent direct prepared-fixed reference on
the same 28-step A current. The separate short trace-corruption
test calls #657 once then verifies no readout/replay on mismatch.
No heavy benchmarks or duplicate prior scientific experiment.
The same later cue and common input history after the initial
context allow the native recurrence causal contrast. The cut and
context-only controls falsify simple feedforward or context-only
output explanations, rather than declaring the spike map itself
a temporal replacement.

Exact independent literal current shape [28,1,8], little-endian
FP32, 896 raw bytes per arm. Raw byte SHA-256 and #657 tensor ID
computed without a simulator:
  a: f7820ec26d73e02a878e9f1d6b406d5c705ac00f091824c5280ab8bf3c2a94f7
     15fb975341b63b0246b1f547ab4d66530026cb0d7782438525ba038fb2e337aa
  b: 16c47487b1e882776b27f856734f2c590585f939589a72961b8aec8c8211ebb6
     e60753017fb8f890b28e3857d905161da42880dcb9949d35602b490de83dd4d4
  cue_only: bf8bd73e56931844e91f0739c9d46d0a2a05a2826450b79e8745d49cfb7363b2
     c8a973f251671eb1202a197e5ff62bdbe0098df4e45621d78001d1e645af6305
  context_only: 863b26b49739acedee88291799b6107e80c8d44372c34fa48101fc0f88109fda
     2ac748ca3e234f79b4d0a179c19f080e07b3a0c7ffefc398492d1e24461b9b25

Prospective acceptance:
1. Native geometry/validity, identical input hashes, one numerical
   call per each accepted receipt, canonical native/trace identity,
   no gradient/backprop, no external context/output drive.
2. Both context loops genuinely emit later native spikes with
   no repeated context drive, and the same later cues yield different
   output population spikes. Cut, cue-only and context-only lack
   those selected output spikes. Preserve nonsaturation and fixed
   inhibitory edges unchanged. Actual externally driven node 7 spikes
   and nonzero finite native inhibitory currents (inhibitory_current_pA,
   t10/t26, both output cells) are required; no fabricated numerical
   values, no inference of inhibitory feedback or earlier readout
   improvement from these later feedforward arrivals.
3. Before t12 genuine feedback edge 2->0 eligibility negative
   (t0 prior post, t8 arrival; simultaneous arrival/post doesn't
   pair); context/output edge 0->5 positive (t1 prior arrival,
   t9 post). Positive reward depresses feedback and potentiates
   context/output layer edge vs zero, negative reverses both.
   Actual t16 pre-update in-flight spike/current trace exact
   across reward arms; strictly ordered actual postreward
   feedback current at t24 (positive < zero < wrong-negative).
   No claim about t12 or t16 emitted feedback weight effect.
   Later t25 output spikes and fixed features must be genuine;
   actual feature differences and downstream ANN state/field
   differences required; no learned readout or label feature.
4. Zero and absent actual native traces equal direct
   PreparedFixedCircuit trace (separate reference, same graph
   without rule and observed current); no gradient or model update
   in downstream. Separate frozen actual ANN SSM baseline accepts
   identical later observed windows, correct chronology and output
   shape; the matched reset/memoryless SSM comparator must give
   identical output on the identical last cue. This is compatibility,
   not trained ANN competence. No claim of better performance from this test.
5. Corrupted normal commit trace after actual native commit
   produces no feature/trace result and cannot replay; native
   canonical anchor retained. After the actual comparisons, mutate
   returned feature/trace tensors and require fresh public native
   snapshot and authoritative trace digest exactly unchanged; verify
   the caller copies did change. No new numerical workload. #657
   original receipt, precision, actor, restore and refusal checks
   remain intact. This pilot
   does not implement durable coordinated native+ANN state.

If the literal coincidence, exact timing, feedforward inhibitory
transport witness, signed eligibility, recall, native current
ordering, fixed reference parity, copy isolation or actual downstream
effect fails, the preregistered witness is not qualified. Do not tune
the fixture after observing a result; a new prospective hypothesis
would require independent review and separate provenance. The tiny
scope and deterministic engineered loop may simply be insufficient
for learned temporal computation beyond this one controlled prediction
witness. No scientific or functional capability claim until actual
execution and independent acceptance.

## Held-task and integration deferrals

All of the above is a prospective engineering-only TRAIN witness.
No hidden/'HELD'-as-TRAIN data, no held probe, no actual task-performance
claim. A separate read-only freeze-only evaluator must be designed and
reviewed: immutable exact canonical native snapshot/config/learned
weights, no canonical mutation, no outcomes, no learning, no
visibility of held labels before output and no historical held replay.
#657 currently refuses HELD; do not modify or bypass this. A
separately versioned frozen native reference from its snapshot may
be a way forward, with no authority claim and independent hash
verification, but no such evaluator exists here.

Future pilot tasks: balanced context A/B with identical later cue,
variable delay and distractors; held family/sequence disjoint
from train, learned native vs matched fixed/cut/zero/shuffled,
persistence, finite-context table, trained actual ANN SSM baseline
at same observations and comparable resources. Preregister coverage,
accuracy, improvement and retention gates before execution, preserve
all failures and no tuning held. Require actual native causal
learning and held task benefit before replacing any default ANN
temporal computation. Synthetic short-loop output differences alone
are insufficient. If existing 64 experiences/16 neurons/one lane
cannot support that independent protocol, defer rather than widen
scope without review. CPU reference only, no MPS/CUDA assumption,
no live entrypoint/daemon/checkpoint/action changes or ANN removal.
No biological or cognitive equivalence claim.

## Dependency/context manifest

The following original 213 exact Git blob SHA1 pins are copied
unchanged from the #653/#657 independently reviewed conservative
source/context inventory. Each matches the exact newly re-pinned
main tree. They include core Python, perception, current main
agent, actual ANN SSM/cortex, native kernels/fixtures and other
context. They are not a claim of full installed binary closure.
The three #658 additions are separately recorded as context-only
pins to account for the verified parallel integration change; they
add no imports, runtime dependency or implementation change to this
draft. Total 216 existing source/context pins. Verify exact pins and
relevant imports at independent review; HOLD for re-pin if current
main advances.

Git blob SHA1 and path:

67c7a63446eda7559755a90d85351cffbcc9a268 configs/brain_config.yaml
53f3da0dbb0a9f04cc98b524bffe509185dda917 core/__init__.py
8f135acb6a6300987414104e8924a502d2c62814 core/_legacy/__init__.py
928352bde523e8f6fc2327cfcc423e76763546f0 core/_legacy/adaptive_dynamics.py
c133cb98ee537d78ed95e51feca096d8c2a8f3b9 core/_legacy/adaptive_execution.py
f9d2c8e3c0872a1e4a001c1f4a7f878fcac57e8e core/_legacy/adaptive_multiscale_runtime.py
bbcdbac3dc2ca48c2221f17a4f54457d7bdae2d8 core/_legacy/adaptive_resolution.py
48c6e0ee1c32d5e60ce8eec578a0c8b7afe693db core/_legacy/adex_runtime_state.py
0a3f4e1da4075397e7eea8d7ce5c78aa005256d2 core/_legacy/backend_plugins.py
b8d81fc5c518ccb3be709a0ce9f2d8c76bb05d5d core/_legacy/basal_ganglia.py
088714d108f2813bf7d5cdaead24095baa4c2235 core/_legacy/biological_adex_adapter.py
b206360282f2824b9176e66770fd1d1bd1232204 core/_legacy/biological_circuit.py
638d5f0f7c23525ff589506fd43bc52e7fa6e022 core/_legacy/biological_circuit_compiler.py
240635dd82a78fef8c7a067fb6a376cc6e520986 core/_legacy/brain_model.py
cd0ea154b8d1b777dd41aca8eae3291966ec37a0 core/_legacy/brain_state.py
774eed9b675cbbcfae1340e7fd9af4fa3a21f18d core/_legacy/compiled_dynamics.py
609a501d6297c58c92bce46721d0900875865286 core/_legacy/compiled_group_projection.py
c40f633bda0df0280c4ce575d1282ff77a5a163b core/_legacy/compiled_plasticity.py
f981316364d3fca79c13fcc64bcd6afe363dd295 core/_legacy/connectome_moe.py
f89c5ece31f3dd5c5ec3bfc4a3e4f6694e3149a0 core/_legacy/context_sequence_memory.py
f57635148824286511a5120ab4f23f45d6067294 core/_legacy/contextual_recurrent_circuit.py
b6ba276cf2ba6ef1022b61cc610a2a861e715bd2 core/_legacy/coordinated_runtime_checkpoint.py
3ff60bcd4dc9a85361a493ae085fb47601f12656 core/_legacy/cortical_activity_events.py
9868a229711cfc10a9f709d75d4af2e12aee132a core/_legacy/cortical_local_plasticity.py
05a380b6bfd835f34a308d573dac0b5bf89ebdd8 core/_legacy/cortical_memory_attention.py
8edcbfddf6a09627e057cacc4cd86d6b80b268e5 core/_legacy/cortical_memory_retrieval.py
b177a72afd3527ef8a24f7c02d9b9e31252c4b8f core/_legacy/cortical_plasticity_bank.py
d21db8aa7bf87b6ca2e92e117f9fd0f3b8aba75f core/_legacy/cortical_plasticity_runtime.py
e709607a9323f9879c01cc7e258b53a30ff7c781 core/_legacy/cross_scale_feedback.py
5776d5997c4522d47876485b7f2055ee79946b9f core/_legacy/cross_scale_signals.py
4ef67397dff2d5faf791a16d4dab2f409b8c3d28 core/_legacy/delayed_pair_stdp.py
4e3239adf1920d5760de861fb32958b1e320969a core/_legacy/delayed_reward_queue.py
adfae430d5df159c7eeaf1bf2ca40d6af9ae2976 core/_legacy/delayed_three_factor_stdp.py
9f3dadad63e5d340d1b0367031748389e222e5ff core/_legacy/dynamic_circuits.py
6a687db1f50d78e02961207676db892510f0e917 core/_legacy/eligibility_traces.py
39083c69d1c43fac2da7ffea4b03de06c08fcab0 core/_legacy/event_driven_conductance.py
66fe329aee07dd57c26d84a0370973eac578af61 core/_legacy/event_driven_conductance_plasticity.py
4e911489031d24c0f30b1c0db1943d1f247b2fdd core/_legacy/event_driven_lif.py
66ea23039ce828317be477a5072314c3b3a34f1f core/_legacy/event_driven_runtime.py
d224c37ec102f4495efc5d93fb8f17404eeb7cdd core/_legacy/fixed_execution.py
71fe334b904e7678f63a6080ca8026fb78310630 core/_legacy/heterogeneous_adex.py
3b92c15fabad0d4a3fc01381b03932cc6d8d8ad2 core/_legacy/heterogeneous_adex_circuit.py
510b953ed0242adbc8e6f0cd160a684f3d475378 core/_legacy/heterogeneous_adex_runtime_state.py
a71a284bc940380358fc2afcea930cfdfc6b332e core/_legacy/hippocampal_cortical_consolidation.py
e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 core/_legacy/init.py
21f0c40bae76359ecb0ea394f75f943c630b66cf core/_legacy/laminar_connectivity.py
60c49b668cc42f314f5db1953b5266699b62adf5 core/_legacy/learning_execution.py
bf271d2dee7f5b1410ad23af216c30690bb1d7ee core/_legacy/macro_rate_runtime.py
b1f41333d4bdc1067986b61354285f27ca4ae848 core/_legacy/meso_recurrent_executor.py
14b629b0f376a43d6089e79e44d84fe01303b869 core/_legacy/micro_multicompartment_executor.py
ea0991a697f4b7d19d0a224acf96fd2fbf8c7dfd core/_legacy/multicompartment.py
a4189b97911a16971ae717947158b2e0b61b0fec core/_legacy/neural_population_runtime.py
04b18cf9c3c500272c2095bbaf75b1a09d5b6d20 core/_legacy/neural_runtime.py
7b9cfb7aa212c04d9106c939b4f692a83329fb0a core/_legacy/neural_state.py
752e7b01f881c04ed00b516e99e15cddfd7f0de2 core/_legacy/neuron_dynamics.py
a090ea2cd35f3ed5d6c986f1412c2d88049db5fa core/_legacy/online_predictive_model.py
aa37dd0d0022402d25d2c27b3d9af54cedc28ac0 core/_legacy/oscillatory_ssm.py
052dfc5e7a74a2d13708ac40fc8daf29983b17e6 core/_legacy/plasticity_engine.py
86d4112d0edc32179e2abb7757ebeed416a78000 core/_legacy/prediction_error_plasticity.py
c8c5b41ed7604b6a4438b0d4c6ef7d8200b17a5c core/_legacy/predictive_conductance_circuit.py
24aa1a3eb7399e45b386a88e580eecf3af81ae9c core/_legacy/predictive_sparse_runtime.py
fd9d11aba94fbc426e7a8bc8baf87106072c8cc3 core/_legacy/prepared_heterogeneous_circuit.py
77798b93d76c0a8f216a5023b17f699b1adedc1c core/_legacy/recurrent_predictive_conductance_circuit.py
8cd774327459746dd9032f74b49da6820da28dd8 core/_legacy/runtime.py
2aeb8c58796987fb5e76e390abadb25c7543eecc core/_legacy/runtime_state_checkpoint.py
4c14c89fefca78fa012215eeb5609e44ef2ad848 core/_legacy/safety_policy.py
76266e42258e7fa48cf07ff351b28f139b67bd64 core/_legacy/sleep_runtime.py
a7870d426d7cbbe99f3db9380be639b92d1fc54e core/_legacy/sparse_connectivity.py
37a295d126c41af59dee604b85e8b0a0c85340ce core/_legacy/synaptic_plasticity.py
dfaacade8fa7ca1072e551e023ed8b552fc8bc5e core/_legacy/three_factor_population_runtime.py
4192aa299fde884500e1faecfa65fe71540aba4b core/_legacy/tokenizer_io.py
dce937884ef2dd1f28f01532a546c1e5c35feab4 core/_legacy/volume_transmission.py
bf8a38c2d1ee6640785e6a8f82546f896a1004b5 core/_legacy/world_model.py
b9f11280c8ba32e2b4e16c56cac3abb0010743ab core/anatomy/__init__.py
521c34b835ab8e2c4270c89baa963bd140eae380 core/anatomy/biological_adex_adapter.py
42393748b940546dc21b9c0085007673620d11de core/anatomy/biological_circuit.py
74e906f0d1098a0f7ea418cbac6b89dbed8ee7fd core/anatomy/biological_circuit_compiler.py
a46b014ed63239b445e523ce6779bedce4e4cb3f core/anatomy/laminar_connectivity.py
6f629c91609053a9cd850edf7487915802579db0 core/anatomy/observed_motif_fixture.py
967795e13872cacb7dfbb96693fa70459d44c373 core/backends/__init__.py
962e99ea6743351c4d7735cff9f3f1976ebff866 core/backends/genn.py
00177567c2f44f1b3bdcf994586101bdbc146c32 core/cognition/__init__.py
da585fc3c5dc1e9017ccca76e882c91fcbeec8c4 core/cognition/basal_ganglia.py
111d2a5c7d2b154dc595f5e2bfe112b4fe55cd47 core/cognition/brain_model.py
64fd86aa3e98abfc3dd39dde9ab5525929b95711 core/cognition/connectome_moe.py
d970fbe9701328369367f4841e5e394b489b2f47 core/cognition/contextual_recurrent_circuit.py
5fb3d290b53135705cf2785dae96881fa0a5728f core/cognition/dynamic_circuits.py
892834907023524643c4e7c241d73ebbbc1d67a8 core/cognition/online_predictive_model.py
d13328ca3eadba2ad353c9e20cbc0b3d08ef698f core/cognition/oscillatory_ssm.py
8fc88bdfd4404065f7694d7dbdc276b0c92377c4 core/cognition/predictive_conductance_circuit.py
658565f063ffab4750d3a1dd5d92d67ab93dcaf7 core/cognition/predictive_sparse_runtime.py
b4dd720eb78dc37449c52b46316c8efb42399997 core/cognition/recurrent_predictive_conductance_circuit.py
ee01ac3747419550ea3c07ef81918906bf3ecddb core/cognition/tokenizer_io.py
47cb46792000d063dc5f5f0b5e11c4e260c55b8e core/cognition/volume_transmission.py
bc047c02ee6dfdd66365fbd589cdce0c67d18301 core/cognition/world_model.py
3a268510c1693681a3b52860a164d145247a2651 core/connectivity/__init__.py
00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6 core/connectivity/sparse_connectivity.py
5535090c49a50202edd8a1d327f046f9c628bc28 core/cortical/__init__.py
124d4cf7db0d7856ac8682f9ce191aca7a5a0c87 core/cortical/cortical_activity_events.py
2d4f5d48b268d8bda36f39c8b08e8dff1c72ccbe core/cortical/cortical_local_plasticity.py
e8552f3d1dd3b159db6e02f3ff9ae149da116cac core/cortical/cortical_plasticity_bank.py
8eb3783ac5896c083db4c8128f478542d7dccf5a core/cortical/cortical_plasticity_runtime.py
8297da51dd6f8746130ca6de017f4f67b759cc3f core/dynamics/__init__.py
fc5ca48c763301601bfe5e7469962593b2a97818 core/dynamics/adaptive_dynamics.py
6cadf07538b9a8149aa15c0bf2f149f207b86b91 core/dynamics/adex_runtime_state.py
f67ea2967343bb4ed25e7dec27a5fe2e2207b151 core/dynamics/heterogeneous_adex.py
fb3f43d84ffed2abf0539391c293c72ab313eea0 core/dynamics/heterogeneous_adex_circuit.py
52bd1333c10cc1ef9a26618acc44e408441bcfa6 core/dynamics/heterogeneous_adex_runtime_state.py
1106e37291d982c8b07f025da2e9c4a17baf7c99 core/dynamics/multicompartment.py
d3f29fa347638af3200a673a0c9ef7c4a3aaa74d core/dynamics/neural_population_runtime.py
e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b core/dynamics/neuron_dynamics.py
6c76687cb0abccfdada099fd921caa1ccd6e152b core/execution/__init__.py
6ce6660241a4e76936d195a79c2402282fede415 core/execution/canonical_active_csr.py
137c5440c8f09cd25f5b7d3c4abe0957f261efc6 core/execution/canonical_csr_layout.py
d20587a3bb804570c445442f1ad84126957c7e9c core/execution/compiled_dynamics.py
751b0c602da47b8dc79fa6b073f5611f4b889ea0 core/execution/compiled_group_projection.py
062a84da928db0c970c1ca035853cfffe3dc1976 core/execution/compiled_plasticity.py
c0fdfdf641c552062060173bfd12af740253e2e7 core/execution/event_driven_conductance.py
de969ba3ea0f79f09ebfb1d0b2c8f7fea5e5b56e core/execution/event_driven_conductance_plasticity.py
9c52fd3cbfba8a6bb5fbfe9c6e9f8288d1a5423f core/execution/event_driven_lif.py
bb8e6b973d7e245d9459fcaae7f8705d25c157a9 core/execution/event_driven_runtime.py
c86f68bdeea8ae191c8e246a96a08166171f5331 core/execution/fixed_execution.py
e7dba6f30b492a448912122d32c16b2902de6bbb core/execution/learning_execution.py
51a53d8102f5080f4c7b1ccd93fb928dcda297cf core/execution/neural_runtime.py
8445756e0846bda7d20be29759bc52af1ca4f2ed core/execution/prepared_heterogeneous_circuit.py
1733c18c6a29fc92b882c26f96a8f558fd9ad3ac core/execution/receipt_bound_learning.py
580f9a043bb872506a3b9bfc4c7e6aeadbb52b28 core/memory/__init__.py
ba877ee72996ed7ed0b2014a7d0edca12f2814c2 core/memory/context_sequence_memory.py
917d20879d6ee117f4d95d6313bd0ca92a2f8060 core/memory/cortical_memory_attention.py
2a0fb08e638353bfa3f9158f52843d6919ac8b06 core/memory/cortical_memory_retrieval.py
d11c8ccf444ddaca01e71e7c928068e5e308e73e core/memory/hippocampal_cortical_consolidation.py
6adb20d0744953c20928754b73769c29f99c921b core/memory/sleep_runtime.py
9f4023eee246b750a4ffa1b4eb7dae1b26006457 core/multiscale/__init__.py
19d79dd479415c0661a01941519eff459f0be2be core/multiscale/adaptive_execution.py
728a4ad3eb00eac1618d7aba4b9503fdc67ba1ac core/multiscale/adaptive_multiscale_runtime.py
5d7ee8feac080669260e59fb78ca079ced77e924 core/multiscale/adaptive_resolution.py
66cf4c7199828f383f6005747f154295a098641e core/multiscale/cross_scale_feedback.py
45c0a6c1bfa68c737f39010ab1e33b15ff654e73 core/multiscale/cross_scale_signals.py
9bb6a99b501e24afa81c72c880f835c993582f30 core/multiscale/macro_rate_runtime.py
59f9f3c976bfd76483e49446969f176c9f765fff core/multiscale/meso_recurrent_executor.py
1e1f9b65b2e0dd91cf8ab8001dcc20f824e95c41 core/multiscale/micro_multicompartment_executor.py
e5be4a0bd3ebfa8dd30cb514f94d3e724a262757 core/plasticity/__init__.py
ec5261594801194559354843a10d519c747d7309 core/plasticity/delayed_pair_stdp.py
61e768c2b2b1eca46ba739efc2d02f1260427564 core/plasticity/delayed_reward_queue.py
563a2f8282c0aa63070a9d4de520f28c3773bc34 core/plasticity/delayed_three_factor_stdp.py
aa45d4da9692426f17f691990c74e4130fa3a62d core/plasticity/eligibility_traces.py
2d8b76e9387ba587c15b6df46982aa8acbb7db16 core/plasticity/plasticity_engine.py
1007f4b74ed10ade08f5f74de5d82320176dfdcd core/plasticity/prediction_error_plasticity.py
5a096c64e84ed4c38090d63c1a5881cdd636843a core/plasticity/synaptic_plasticity.py
62c3230d0532e73d4a7eb90ae71e7916347ba78a core/plasticity/three_factor_population_runtime.py
4b02c2255a062a116a445efe61979aea007ccdd9 core/runtime_support/__init__.py
b3ba5e0f8f77f912e61b3ce4c83a877b6f984868 core/runtime_support/backend_plugins.py
ed8ae793dde641e6ce03a56533def30854a2e746 core/runtime_support/runtime.py
0e20b1309ed19b5d32ed2e4d291489116a04ff8b core/runtime_support/safety_policy.py
611654d7f130c5a3f7c8e987afeded9958fbedf8 core/state/__init__.py
daad017e904e8d639baf3877da8beafcd471f0e2 core/state/brain_state.py
db76a8bde236006480c403213bbe092bf4fa3673 core/state/coordinated_runtime_checkpoint.py
36e0e201dbc3da79314ebeae512498ae6ccebc06 core/state/neural_state.py
93b64f07d9f5b7575477ec26acaf59207b9ab2eb core/state/runtime_state_checkpoint.py
e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 data/__init__.py
f6d7518508c430489e05e92ae77eadb679afae1d data/connectome_loader.py
2c9d05eb99c03c67b2de5b0e3b5585bff590b848 data/empirical_connectome_generator.py
8497c50072b2669442cf6f85c56941bb79ced46f data/real_connectome_importer.py
2ba726c57f39d0952227d389085db6a20f782f43 docs/AGI_ROADMAP.md
c1d416ab324145de67244913d75c133819c273d9 docs/FIXED_SPIKING_CORTEX_ENTRYPOINT.md
d1e90654da4101c405f3877cc7cb61a9caa0dfd0 docs/RECEIPT_BOUND_LEARNING_DRAFT.md
1429572323077957545e6485797b85a2b4c9c329 effectors/action_executor.py
be19f0dfc0edf86a698f05833724f3dc7e153b89 evolution/adversarial_curriculum.py
df1ed16983fab1aa3eb7b83b65dc153f60d2e382 evolution/neurogenesis.py
451ea3b132c6ee933f2041074331dd296527f304 evolution/persistence.py
46ab629283070360bbf6e5d218cd9b274f60da14 main_agent.py
e91093044854cfc9bd30be30a45da08273ad5bea perception/__init__.py
abfe0af6f975b0d5b2e0344d16eb32db2ef99e5f perception/adapters.py
018adddd479fd9842cdaea3599a1e4dc49869621 perception/alignment.py
3b08ac2be1fc0a014815dad2abf3ee854931c528 perception/audio.py
31a2656f5903a8f4ef6e03b869c7c45139e98e41 perception/capture_adapters.py
dd50b77818c4748b471678fa91b1f95c862cb204 perception/contracts.py
4c98cef87bbc0fe2e0140dc4aefa0f486de06653 perception/cross_modal_association.py
3ff8dcf041c49d8b5fb43c33b50bce8f2d73a20d perception/encoding.py
03b2e937e86c2f1a6dd51199a335cde973a87ebd perception/event_segmentation.py
9a06d8c3d1d6a89659896eef1ef344b62a92d4be perception/hemispheric_prediction_bridge.py
e69de29bb2d1d6434b8b29ae775ad8c2e48c5391 perception/init.py
7b3cf93be6732393e5a340c6fc49a8a7d5560b58 perception/platform_adapters.py
470893f09682ff17779495bf55aa5d7df181cf75 perception/projection_plasticity.py
063be2af6bc22a4a539e023650fb804ce553f0ec perception/sensory_adaptive_dispatch.py
0db1eb37405a82a1fea0377d9194f420717d92aa perception/sensory_agent.py
22e58a91478ced9f8390af9f662af4792c648e5a perception/sensory_archive_replay.py
51bc08d9da0a9885e611383cd5e560c154f2a588 perception/sensory_budget.py
9bae7b284d0a3b99d41c4fcef540ee0da3105312 perception/sensory_cortex.py
c9e8494b2c5077b4e35ab888df3fb327a92ae8ad perception/sensory_encoder_adapters.py
1774dd06aebc9e3c7be9be18fb74d4db5a4c6baf perception/sensory_hippocampal_replay.py
7cf74fdc969095c37ec7c9c128f785d310864ebc perception/sensory_stream.py
2aa2b514894434aa07119897c2a3af757c5f7347 perception/spiking_cortex_bridge.py
d115c7710193204a33206a4abb10169e8cdb9f5c perception/spiking_thalamic_gate.py
7e8433be0b9a960d0724de8ce32591e1f2082b4f perception/stream_capture.py
280405506b10a7490fdbc0687ac96ad73352fa5a perception/system_audio.py
04e91a6242a01e719060dfbb7bfcb54fb71aaeb0 perception/temporal_feedback.py
a6d9a763e6b568069011d43aa717bfbea4d6ced4 perception/temporal_prediction.py
6efaa105f254681417bf26020cccfeecc34a2d1c perception/thalamus_gate.py
3fff8992e899d2667c4122b3670538886f6de662 perception/top_down_learning.py
cb043d00a8ffb078f4163d9dfef5bd7704facc90 perception/top_down_prediction.py
312db53de3c33d963f3c418d6eb85a591b5e5ab0 perception/vision.py
615507ffe9ff1c4d3ba2398e84fa5e185abcffd0 runtime/daemon.py
479f8f9fad6cd29a0f977a9a86896747927ea386 runtime/persistence.py
f872b354baf713f9c075fa5e7e18104820c74659 runtime/session.py
2c93eab27e1d016186a14077cfcdce45c179a661 tests/conftest.py
c371c3521efa38ac1e1cd201af739189642190e2 tests/test_delayed_pair_stdp.py
05d1252158706a2ed9930b42f1969c29307c08c7 tests/test_delayed_three_factor_stdp.py
8f098bad4e7b0b37427abe70355ee51ccb1768c2 tests/test_heterogeneous_adex_circuit.py
08ab3dd18241aa8c211831d6d35f633e3df504b5 tests/test_prepared_heterogeneous_circuit.py
eed3730dd630881650f3dcdd2e08dd6a8dff5e0b tests/test_prepared_learning_circuit.py
c6d013a747db0c42722354ff8e877217b7e5c810 tests/test_receipt_bound_learning.py
950e2068cc3ab95fa75422b08419f2c344d80a92 tests/test_spiking_cortex_bridge.py

#658 added context-only provenance (not imported by this candidate):

749d73b77a536f7e5a88d67c91abd4bcdf28ca54 perception/receipt_bound_spiking_cortex.py
2d0cc70461482bf16609136446c59229de7927d2 tests/test_receipt_bound_spiking_cortex.py
38dc466c92c3c08d6506d1a4636b107280a03237 docs/RECEIPT_BOUND_SPIKING_CORTEX_DRAFT.md
