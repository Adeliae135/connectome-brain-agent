# Endogenous closed inhibitory feedback temporal pilot
# Prospective source-only draft (2027-01-01)

Status: UNEXECUTED / NO PR / independent exact review pending.
Proposed three files only:
- perception/receipt_bound_inhibitory_temporal.py
- tests/test_receipt_bound_inhibitory_temporal.py
- docs/RECEIPT_BOUND_INHIBITORY_TEMPORAL_DRAFT.md (this file)

Exact reference main 1cf783a40bfc681db5c1d65b14e2f9a2f1893aa4,
root tree 7baea06d0450b73017226d2bc780ea7a3edfe2c4 (2343 entries, nontruncated).
#659 final completion verified by project owner workflow, all six
final workflows and nine checks, two temporal tests on each OS;
candidate branch removed, four protected paths unchanged. Existing
#657 and #659 implementations/tests are not changed. No new source
mutation, test/experiment execution, data access, held scoring,
computer allocation, PR, or live flow. Revalidate exact main and
all pins before any later independent approval to stage; if main
moves or any preregistered witness fails, HOLD.

## What exists and the new boundary

#659 now provides a tested bounded manufactured temporal
computation helper on actual #657 receipt-owned CPU AdEx state,
using closed excitatory context/relay loops and EXTERNAL feedforward
inhibition delivered after readout. It explicitly does not establish
closed inhibitory feedback. #659 is not a full temporal SSM,
task-learning, human biology, or default-agent replacement claim.

The present proposed next candidate adds a named fixed native
configuration factory, not another simulator, readout, learning
framework, authority, or live entry point. The same exact eight
ordered neuron IDs, four-step observation window, mapping version,
source/config scope contract, and fixed four-lane representation
API of #659 are reused untouched. The new manufactured graph
contains actual E -> I -> E signed closed paths through node 7,
not an externally driven inhibitor. The code only constructs
the explicit native circuit configuration. It does not mutate the
old configuration or run it. #657 and #659 perform all native
dynamics, local update, receipt admission/commit, canonical
state/trace verification and fixed readout. The fixture's actual
native features go into the exact real downstream frozen cortex/
modulator/volume components; spy refuses ANN SSM call in the
native path. Existing ordinary ANN, #653/#658, #659, checkpoint,
daemon and action routes remain untouched. No separate default
feature processor, hidden fallback or new runtime registration.

Lifecycle scope: little-endian owned CPU FP32, batch=1, 8 neurons,
12 edges, 16 maximum delay, 4 steps/window, .2 ms integration
step and 1 substep, 9 valid independently recorded TRAIN windows
per lane (<=64). #657 current bound 0..5000 pA, exact receipts,
one native call per exclusive admission token, separate commit
grant, canonical snapshot and verified normal-return trace
are unchanged. #659 TemporalContract binds the same geometry/
mapping and new independently permitted synthetic source/config,
commit_temporal_window delegates normal commit and verifies
its canonical ledger and trace. No native result from uncertain
or reconciled-only trace, no retry or invented cancellation.
Caller retires stream on failed stage/commit/readout. No durable
or real authority, no held role, no raw data, no ANN state
mutation or default promotion. This candidate is an engineering
pilot of inhibitory feedback timing, not cognition or physiology.

## Exact locked graph

Node order is imported directly from #659:
0 context-a, 1 context-b, 2 relay-a, 3 relay-b,
4 cue, 5 output-a, 6 output-b, 7 inhibitory.
Edges in the ordered factory (source,target,weight nS,delay steps,polarity):
  0,2,100,1,E   1,3,100,1,E
  2,0,100,7,E   3,1,100,7,E
  0,5,30,1,E    1,6,30,1,E
  4,5,30,1,E    4,6,30,1,E
  2,7,100,8,E   3,7,100,8,E
  7,2,100,16,I  7,3,100,16,I

Two existing excitatory return cycles 0->2->0 and 1->3->1, each
8 steps by delays, and two new negative-feedback cycles
2->7-|2 and 3->7-|3, each 24 steps by delays. The shared
interneuron also has cross-inhibition to the other relay.
It has endogenous excitatory input only; no external pulse
to node 7, no label, no manually seeded voltage/queue/history,
no invented inhibitory emissions. Output and relay cells also
never receive direct external current. This is a genuine closed
directed E-to-I-to-E topology with inhibitory edge polarity.
Whether it produces actual recurrent inhibitory feedback, timing
and downstream behavior is the falsifiable engineering hypothesis.

Four fixed profiles, with identical dimensions, neuron parameters,
delay ring, readout and observed current:
- closed: 12 edges exactly as above.
- recurrence-cut: only 2->0 and 3->1 excitatory return weights
  set to zero; use explicit zero outcome so the cut cannot grow.
- inhibitory-cut: only 7->2 and 7->3 inhibitory weights set zero;
  neuron 7 still receives and can emit endogenous spikes, fixed
  inhibition never learns.
- feedforward: same 100 nS inhibitory source, polarity and d16,
  but target changes from relays 2/3 to outputs 5/6. It is an
  endogenous feedforward inhibitory branch without inhibitory
  recurrence, distinct both from closed feedback and from
  #659 externally driven late feedforward inhibition. Compare
  actual relay spikes/return and target-specific inhibitory
  current at the same arrival to distinguish topology, not simply
  whether an output is suppressed. All cut/feedforward arms are
  zero-reward; no tuning.

All neurons use AdExParameters(capacitance_pF=10,
exponential_threshold_mV=0), other defaults unchanged, .2 ms dt,
1 substep, .1 ms excitatory and inhibitory decay, excitatory
reversal 0 mV. Deliberately nonphysiological inhibitory reversal
-120 mV is an engineering-only fixture constant for the
balanced-current suppression witness. It is not a human
membrane, receptor, or cell-type parameter and must not enter
any biological calibration. No inferred biological timescales,
conductance strengths or E/I balance. #659's previous
nonphysiological engineering values and graph are retained
unchanged in its own source. The new candidate has a distinct
synthetic-source fingerprint and configuration scope.

Static feasibility, not measured: the existing conductance
kernel delivers g_inh from its decay plus exact due ring
increment, then actual synaptic current g*(E_rev - prior_V),
then native AdEx update, spike emissions with PRE-update
weights and subsequent local plasticity. For prior relay voltage
V in the proposed engineering admissibility range [-75,-50] mV,
the approximate simultaneous 100 nS E and 100 nS I term at
first arrival is -200*V-12000 pA; with dt/C=.02 this yields
candidate V about -3*V-240, at most -15 mV in that range,
ignoring the smaller leak/adaptation/exponential terms and
residual currents. Excitation alone at 100 nS has approximate
candidate -V (>0) in that range. This is an analytical
first-step margin rationale only. Actual prior voltage,
trace, delayed recurrence, adaptation and suppression
must satisfy the registered checks; a failed condition
falsifies the witness. No trial parameter selection, current
tuning, later threshold relaxation, rebound claim or numerical
simulation was used in preparing this source. Weight and
inhibition are strong engineering values, not measured cells.

The source factory accepts only exact named profiles, not caller
numerical values. The exact delay16 satisfies #657 current
configuration contract (max16); all edge strengths nonnegative,
excitation <=200 nS, finite reversal/time constants, batch one.
No change to shared native APIs. Three-factor local rule remains
a_plus=.1, a_minus=.12, tau_eligibility_ms=10, learning_rate=1,
weight bounds 0..200 nS, default remaining parameters; learned
excitatory weights only. No inhibitory weight plasticity, no
feedback from an ANN critic or output-generated reward.

## Exact chronological engineering witness

Nine native windows, 36 steps per lane, each explicit buffer
command/application and observation independently digested by
the synchronous existing test-only authority subclass. No
real-world actions, no hidden state, no missing-versus-blank
confusion. A valid zero-pulse command is still an actual
manufactured observation. No held roles.

- t0: A or B context external pulse (node 0 or 1, 5000 pA);
  cue-only/no-drive arms omit it. Actual t1 relay emission
  expected; first weak context output conductance is subthreshold.
- t4..7: valid quiet observed window.
- t8: identical shared cue to node 4 in all cued arms.
  Expect endogenous context return from previously emitted
  relay event, no repeat context drive.
- t9: native context-specific output and relay emission.
  Separately actual endogenous node 7 firing from t1 relay
  emission with d8. Interneuron emits fixed inhibitory edge
  event with d16 scheduled for t25. No earlier inhibitory
  output or external inhibitory pulse.
- t12: observed quiet window. Optional signed intervention
  bound to exact previous observed t8..11 TRAIN buffer/action.
  +1 vs -1 deliberate signed/wrong-value, 0 explicit,
  absent separate; no real task or model-derived reward.
- t16: context feedback from relay t9 emission pre-reward,
  exact pre-update in-flight trace across reward arms. t17:
  actual relay emission after reward; second endogenous
  interneuron emission (from t9) due t33. No shared cue now,
  no coincident output spike expected.
- t20..23: valid quiet observation. Native checkpoint at
  logical step 24 must retain inhibitory ring slot t25%16
  from actual endogenous t9 interneuron emission.
- t24: actual context feedback arrival using t17 postreward
  emission weights. Shared cue same as before, no context
  repeat. Actual signed feedback-current contrast expected.
- t25: first actual inhibitory arrival from endogenous I t9.
  *Closed*, *inhibitory-cut* and *feedforward* zero-reward
  arms must have bit-identical full analog/spike traces
  through t24 and exact t25 excitatory current. Same prior
  voltage, same excitation. In closed, exact native
  inhibitory current at relays is negative; cut zero;
  feedforward relays zero, outputs negative. Due ring and
  actual prior voltage determine recorded inhibitory current:
  I_inh = g_due * (E_inh - V_before); earlier inhibitory
  conductance is zero. Assert exact equality to native trace
  calculated with native FP32 values, no guessed current.
  Require actual prior relay voltage within [-75,-50] mV as
  predeclared margin domain. Require closed relay spike
  suppressed at t25 while inhibitory-cut and feedforward
  emit. In closed, context t24 already emitted the cue-afferent
  output event: selected output remains at t25; this is not
  an earlier readout inhibition claim. In feedforward,
  native output suppression directly at t25 is expected
  despite continuing relay recurrence. I node itself receives
  prior t17 relay emission at t25. No claim of sustained
  termination or arbitrary stability.
- t28..31: valid quiet observation.
- t32: identical shared cue again. Only inhibitory-cut and
  feedforward controls should have endogenous context return
  from t25 relay (d7). Closed lacks that exact t32 recurrence
  witness. The test would fail if rebound/extra spikes negate
  the defined causal comparison, no retry/tune.
- t33: same later observation, native selected output spike
  in inhibitory-cut, not closed. Feedforward receives
  inhibitory delivery directly to output from I t17; report
  positive/negative actual state on the basis of the distinct
  target and recurrence, never infer ablated context just
  from feedforward output silence. No claim permanently
  terminating the loop, later times beyond t35, or favorable
  learned cognition. The criterion concerns exact defined
  slots, not all future outcomes.

Readout exactly #659, no new readout or learned head: local
offset1, output nodes5/6, [sA,sB,IA/(1000+abs(IA)),
IB/(1000+abs(IB))] from actual verified normal commit trace.
No ANN temporal SSM, label, previous context or weight input
in the map. Use actual frozen downstream ANN components
on identical fresh state at t33 (closed vs inhibitory-cut).
Require actual output and state difference. Existing #659
ANN SSM/reset controls and baseline retained intact; no
claim relative temporal-task accuracy or speed. This new
candidate tests one inhibitory-feedback architectural
causal boundary, not redundant global regression or task
benchmark.

## Matched prospective controls and acceptance

Ten independent manufactured lanes, nine accepted windows each
(90 small native calls/360 outer steps total if all pass), one
separate PreparedFixedCircuit fixed native reference on exactly
the same A 36-step TRAIN input. A absent, A explicit-zero,
A positive, A wrong-negative, B zero (same exact later cue),
A recurrence-cut zero, A inhibitory-cut zero, A feedforward
zero, cue-only zero, and no-drive zero. No separate held task/
learning benchmark and no earlier experiment reexecution.
The one prospective functional test covers the complete new
boundary. The actual #657/#659 tests and other suite are
unmodified. All native observations, allowed scopes, causal
time locations and readout predeclared; no experimental score
selected. If ordinary CI eventually executes, preserve every
negative outcome; no manual GPU/remote dispatch.

Independent literal current shape [36,1,8], 1152 raw FP32
little-endian bytes. Raw SHA256 / canonical #657 tensor IDs,
computed from literal positions only, no simulator:
  a: 376fb324986b8c469fc993c7d4e635f3d30136c352c447563849c593b59c8555
     908d66a9f45b0dbc9a2f5ff417c9f126f4058f946756ce9b2f730e1d66646c2b
  b: 9a3776fa26fde84a50f3af96605a5b7866ea74bc5a8756896e9d4ca87327d300
     ec91d76e21a897fce566c7a036f82388192ef368a6dc1a7da6144091c7c7d661
  cue_only: 12ddabb8f81a8ae9ce0460f54a7ff7306a11ab06e52fdb7a165f391ab457660b
     58f4a5e3a44075c3f6c0eee12def81eb6f3a337de0d1f9e07ae94fef9caf1f77
  no_drive: 4cf9816ed1062189ff0c8d427fba5e912cc68fc9af76cf7f08fd255977de3b33
     24f032ed4ecd45ac554d3cc1770805de15da9bf59a1c744b9bb8ab6e7e113efb

Source/test acceptance, all prospective (must all pass):
1. Exact graph profiles and allowed native geometry; no direct
   current to relays, outputs or inhibitory node. Independently
   verified current/experience digests and one native simulation
   call per external admitted receipt, exact canonical trace.
2. Actual initial context and relay emissions, actual later
   recurrent context/relay, same later shared cue and distinctly
   selected output population in A vs B; genuine endogenous
   I spikes t9/17/25 with no external drive, no earlier I
   spikes before t9 or delivered inhibition before t25.
   Native no-drive emits no spikes/inhibition; cue-only emits
   no I or selected output spikes; recurrence-cut loses
   recurrent context and cue-selected readout. No saturation.
3. Exact equality of closed/zero-inhibitory-cut/endogenous
   feedforward actual native traces before t25, exact same
   t25 excitatory current, actual ring pending target arrangement
   and exact inhibitory current from the actual prior voltage.
   Actual closed inhibitory current at relay and suppressed
   relay t25; cut and feedforward no relay inhibition and
   spike t25, hence return t32. Feedforward direct inhibition
   suppresses output at t25 without terminating context return;
   actual t33 direct output inhibition recorded, no claim
   of permanent stop. Closed vs cut actual selected output
   and verified readout at t33 differs under the same later cue.
4. Real arrival-timed signed eligibility before t12 (feedback
   2->0 negative, context-output 0->5 positive), weight direction
   checks for +1/0/-1, inhibitory edges exactly unchanged;
   actual traces through t16 inclusive equal signed arms
   (in-flight pre-update ring), then actual t24 feedback-current
   ordering after t17 postreward emission. Exact same fixed
   t9 I-emission pending ring for signed arms, actual later
   t25 spikes and current/readout changes. No assertion of
   learned inhibitory synapse, positive reward benefit or
   closed-loop real task success. Even if local learning
   witness passes, it is not cognitive skill improvement.
5. Absent and zero native trace exactly match direct prepared
   fixed reference; all zero/fixed/absent weights unchanged.
   Independent actual downstream state and field output changes
   for full vs cut t33, same actual input cue and initial ANN
   state; frozen actual ANN parameters unchanged and no ANN SSM
   call. No hidden ANN fallback, no new live state publication.

These requirements deliberately permit falsification: stronger
inhibition can create rebound, subthreshold accumulation can
change timing, and actual native local reward may not produce
the expected readout contrast. If any trace/timing/current/
eligibility/ownership or actual downstream comparison fails,
HOLD the candidate; do not tune or repeat the same witness
to force qualification. A new hypothesis would require a new
predeclared independent configuration and review. The present
small-scope artificial cavity is not evidence of inhibitory
biology, real cortical stability, broad cognitive control,
time-generalization, full SSM replacement, or AGI.

## Deferrals and source pins

No held data, task or score. A separate frozen-only reference
after independently verified immutable native checkpoint,
TRAIN-only learning, distinct hidden test families and strong
ANN/persistence/context-table/fixed/cut baselines remains
required before claiming temporal learning benefit. #657
currently forbids HELD; do not forge roles or use held data
as training. No actual learned-parameter fit, biological
evaluation, hardware qualification, real clock/action/
feedback actor, graph evolution, mixed runtime/checkpoint
or policy change. No default promotion. Native reference
CPU only, not MPS/CUDA or measured energy/throughput.

Exact existing source/context Git blob SHA1 pins at the
above nontruncated main tree:
- 216 previous #653/#657/#658 inventory pins preserved exact;
  #658 additions are context only, not runtime imports.
- Three newly merged #659 blob pins are explicitly included.
  Existing #659 temporal helper and exact test helpers are
  directly reused; its English documentation is context.
  No source or test from #659 is edited.
- Total 219 exact repository-relative pins verified against
  the full tree. This is a conservative source/context
  inventory, not proof of complete installed binary closure.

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
749d73b77a536f7e5a88d67c91abd4bcdf28ca54 perception/receipt_bound_spiking_cortex.py
2d0cc70461482bf16609136446c59229de7927d2 tests/test_receipt_bound_spiking_cortex.py
38dc466c92c3c08d6506d1a4636b107280a03237 docs/RECEIPT_BOUND_SPIKING_CORTEX_DRAFT.md
ece18c41349b23a66338187e64eca1bfdcad02ee perception/receipt_bound_spiking_temporal.py
21c45a3c20c67900482115863dc13bb44b1b6fe6 tests/test_receipt_bound_spiking_temporal.py
074a958630f649d2bb71a881b15b5770364067c1 docs/RECEIPT_BOUND_SPIKING_TEMPORAL_DRAFT.md
