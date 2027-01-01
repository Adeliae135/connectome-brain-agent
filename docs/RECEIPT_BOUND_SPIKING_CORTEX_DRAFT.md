# Explicit manufactured receipt-bound SNN to ANN representation
# Source-only draft V2 (2027-01-01)

Status: UNEXECUTED / NO PR / independent exact V2 review pending.
V1 private draft superseded; preserve its original bytes for audit.
V2 changes only owned receipt binding and bridge failure/reconciliation
phases plus directly related regression tests. No fixture tuning.
Proposed new files only:
- perception/receipt_bound_spiking_cortex.py
- tests/test_receipt_bound_spiking_cortex.py
- docs/RECEIPT_BOUND_SPIKING_CORTEX_DRAFT.md (this file)

Reviewed base main a25ee461acb1db3259e7a4a69ac9847d41081a36, root
tree 1ec6554f71444ab5995af4485a7f26848b5294ec (nontruncated).
No repository writes, import, execution, scientific measurements,
provider allocation, raw observations or held data.

## Why this exact boundary

#653 already couples actual fixed AdEx SNN fusion to the real ANN
SSM, neuromodulator, dual cortex and field through the explicit
step_encoded_spiking research path. It intentionally rejects learned
SNN state and does not run the live agent policy. #657 separately
implements ReceiptBoundLearningSession, bounded manufactured local
three-factor SNN learning, external admission/commit grants, staged
native checkpoint, authoritative anchor and canonical reconciliation.
Neither is selected by the default daemon. The smallest next
functional step joins these two actual component boundaries, with no
new simulation, actor framework or replacement of fixed SNN state.

The proposed opt-in ReceiptBoundSpikingCortex object directly binds
an exact FullConnectomeAGIAgent, its exact SensoryAgentCoordinator and
the existing ReceiptBoundLearningSession. It is called explicitly from
perception, rather than editing main_agent.py, because existing main
entrypoint pins, inference policy, text path and runtime defaults stay
byte-identical. The real ANN component classes use frozen copies of
the actual bound module weights and their existing state-aware forward
methods. The returned ANN representation/continuation is caller-owned,
not a live model parameter change, policy decision or full default
agent.step. This closes one bounded representation gap, not the entire
two-stack architecture. No backprop, optimizer, Hebbian reward guess,
sensor capture, decoder, world model, critic, or real action is added.
No default promotion.

## Receipt ownership, source bounds and usage

Single exact SCREEN engineering-proxy lane; not a screenshot, external
perception, biological conversion or empirical sensor calibration.
The registered EncoderDescriptor must be manufactured-pulse-vector
version 1, vector width 12, pulse-bit units, no spatial or time-stride
metadata, no normalization. EncodedSensorySignal declares DERIVED
domain and explicit source sequence/timestamp. The manufactured
observation is a fixed binary FP32 [4,3] pulse vector flattened in
time-major order, with +0 or +1 only. Direct mapping is exactly
0/5000 pA to a CPU FP32 [4,1,3] current. No invented observation,
placeholder for absent senses or live clock. One native circuit
configuration, three neurons, four-step window, one batch, at most
64 accepted windows. #657 enforces its original state/edge/delay,
clock, FP32, signed third-factor and external authority bounds.
The bridge does not expose or reinterpret its private native state.

The explicit receipt scope binds independently allowed actor/session/
source/mapping, pinned synthetic provenance and native config
fingerprint. ReceiptCortexContract merely describes this expected
bound identity, never creates authority. The external independently
reviewed actor actually applies a manufactured command to its synthetic
buffer, observes the result, independently computes exact current and
observation hashes, validates requested/applied action and outcome,
and issues the admission token. The observation hash binds scope,
modality, source, sequence, timestamp, encoder ID/version, unit, exact
representation digest and exact current digest. The bridge recomputes
the same deterministic mapping then copies experience and optional
outcome into owned records, checks the exact observation binding and
copy digests before describe_offer/admission, and delegates all native
validation/authority to the existing learner. A digest by itself is
not a receipt or proof of action.

Example research-only order (actor methods conceptual, not included):

    bridge = ReceiptBoundSpikingCortex(actual_agent, coordinator,
        existing_receipt_learner, contract=reviewed_contract)
    current, current_digest, observation_digest = bridge.describe_observation(signal)
    # Actor independently validates actual observation/current and
    # creates accepted experience, optional prior outcome, admission.
    candidate = bridge.propose(signal, experience, outcome,
                               admission_token=admission_token)
    staged = bridge.staged_record(candidate)
    # Separate external actor validates staged record and grants commit.
    result = bridge.commit(commit_grant, candidate)
    copied_ann = bridge.snapshot_ann()

The exact public #657 propose/commit pair performs at most one native
simulation for an accepted token, never a second native call to recreate
a trace. The bridge invokes #657 commit directly (not a caller-provided
trace) and only receives the normal successful committed trace. It verifies
the canonical postcommit anchor, ledger window, receipt and trace digest,
then computes the ANN stage. A missing observation means no proposal,
current, modulation or ANN/native time advance. An explicitly valid
observed zero-command window can advance the native circuit and prior
eligible reward; it is not a fabricated missing/no-op observation.
The outcome of the immediately prior committed observation arrives only
at the next valid window's offset zero under #657 rules. Critic score,
surprise, action proposal, idle/no-go, motor return string and silence are
not outcomes.

## Native readout and fixed causal experiment

Readout is predeclared and fixed in this source. Do not tune using a
result: spike fraction = emitted count / 12; absolute current is the
native excitatory synaptic current magnitude at offset 1, ordered neuron
2, bounded engineering input <=100000 pA. Gain is
0.5 * spike_fraction + 0.5 * abs_current / (100 pA + abs_current).
100 pA is a declared engineering scale, not an empirically recovered
parameter. No normalization across modalities. Thus a learned
conductance/current change can affect the actual ANN even when the
number of emitted spikes is equal. Single-modality normalized rate
would otherwise be identically one for every nonzero count.
The current readout's fixed offset and target are chosen a priori
from the fast edge (delay one, postsynaptic neuron 2). It is not a
claim of a physiological encoding or optimal learned feature.

For observed zero spikes, explicitly abstain in this representation
path; still consume the validated native commit and preserve ANN state.
For nonzero spikes, use actual bounded frozen coordinator projection
and thalamic projection on the exact copied pulse vector. Multiply the
projected embedding by fixed native gain. Reuse #653 binding, precision,
encoder registry and caller-owned ANN state checks; copy exact selected
small actual ANN modules (no aliases to their live storage), then run
the existing SSM, neuromodulator, cortex and volume once on isolated
copies. No live module forward or live parameter/buffer mutation in
this ANN stage. Use copied prior state and compare raw fusion surprise
as #653; publish copied ANN state only after all identity/trace checks.
The bridge refuses training, local hooks, unrelated plasticity/top-down
runtime and altered bindings; assume serialized trusted Python caller.
This is not protection from arbitrary in-process malicious code,
concurrent global hooks, or other code changing live modules.

The prospective new test fixture uses the same declared three-neuron
FP32 AdEx graph and local rule as #657 (10 pF engineering membrane,
fast/slow excitatory .5 nS delays 1/3 to target, inhibition 2 nS delay
2, dt .2 ms/substeps 1), separately pinned synthetic source/config.
Three actual observed windows (12 total steps):
- t0 pre+inh, t2 post pulses, otherwise zero (initial control)
- t4..7 explicit observed quiet command; optional exact outcome at t4
- t8 pre+inh, t10 post pulses, otherwise zero (later observation)
The t9 fast arrival is AFTER both reward and a prior committed
window. It is a new integration-only witness, not replay or relabel
of any previously consumed #657 experiment. No seeded eligibility/
weights, no parameter or input adjustment based on a result.

Independent literal current [12,1,3] exact raw IEEE754 little-endian
144-byte SHA256: 197628e2e0af1362562d4288a6bb1b952435ee2cad8048448a2b3d13069406fd
Canonical #657 Tensor digest: c8a30be1a83d7077a0e36827e5d4ce4b197a75ca98b5155cbf773b8f532e66e9
No simulator was used to calculate these hashes.

The test reuses the existing test-only synchronous ManufacturedActor
authority methods, with a distinct integration scope independently
computed before open, a new actual synthetic buffer and command
schedule. No persistent/external action actor. Same frozen actual
ANN components and current in absent/explicit-zero/positive/wrong-
negative arms. First ANN result and pre-later ANN state must be exact
matched; second quiet observation must create no new ANN result.
Before third observation compare native state excluding learned
weights. Require actual positive-minus-zero and zero-minus-wrong
absolute-current and gain contrasts at t9, identical spike fraction,
and actual later fused, SSM state, cortical state and field-output
differences; fail if only weights differ or observed native effect is
absent. Fixed PreparedFixedCircuit is a separate exact direct native
reference with identical current; zero/absent trace and direct
existing ANN component output/state must match it. Compare unscaled
ANN representation on same later observation/prior as an ungated
control, not full live policy or proof of superiority.
All expected differences are prospective; if any witness fails,
preserve exact result, no tune or relaxation to rescue qualification.

## Publication, failure and clock semantics

This instance starts only at exact #657 native genesis, binds actual
owner objects, one sequence/anchor and separate ANN accepted-window
count. No external caller continuation can replay a committed native
trace through a new adapter. No global/durable uniqueness or full
hybrid checkpoint claim; #657 actor remains the only canonical native
authority. Reentry phases prevent duplicate stage/commit calls on
same object. An explicit candidate digest mismatch is refused
before native commit call. A native-propose exception initially holds the bridge. An exact
validated public #657 snapshot with the prior canonical anchor and
window count proves no outstanding local attempt and no new native
record; a definitive admission False is therefore TERMINAL_UNCONSUMED,
not a fictitious unresolved attempt. This bridge is permanently retired
even though native #657 is IDLE and the unconsumed token still belongs
to the external actor. No local retry. If unchanged settled state cannot
be verified, retain HELD; ambiguous acknowledgment is not False.
A successful native propose followed by bridge stage verification
failure, or a staged_record/precommit binding drift, leaves #657
STAGED; permanently mark this bridge STAGED_RETIRED. This is an
outstanding native stage, NOT an unresolved #657 phase. There is no
public #657 abort/reconcile transition from STAGED. Do not call resolve
or invent a grant, commit, actor abort or private phase change. A
separately reviewed external lifecycle/cancellation design is needed
before reusing that abandoned stage. No retry on this bridge.

Only HELD attempts can invoke reconcile_native_only through the
existing learner's public authoritative terminal lookup. If the
lookup itself fails or authority remains pending, stay HELD without
re-execution. Once #657 reconcile succeeds it has installed canonical
state and cannot be repeated. Mark bridge TERMINAL immediately,
discard its pending stage, and for COMMITTED advance the known
candidate anchor and native-window count exactly once before the
secondary snapshot/record checks. If those secondary checks fail,
still terminal, consumed canonical anchor/count retained, no retry,
trace or ANN publication. ABORTED leaves the prior anchor/count.
A status returned by the exact #657 API has independently verified
the authoritative native anchor and complete native checkpoint; no
new grant, external actor method or private learner change is added.

If native commit returns successfully, its anchor is consumed and
native-window count advances BEFORE any ANN work. If canonical trace
validation, fixed readout, or ANN stage then fails, mark this bridge
terminal, preserve the committed native anchor, preserve previous ANN
state, no second native invocation and no rollback of a successful
canonical commit. The ANN stage operates on copied modules and prior
state; success publishes one new bundle in this in-memory instance.
No recovery of unavailable trace, no fake ANN update after reconcile-
only result, no mixed checkpoint serialization, no default state
change. No crash-atomic persistence claim. Later durable/coordinated
checkpoint would require independent receipt authority and explicit
native-step versus ANN-window logical mapping; existing
core/state/coordinated_runtime_checkpoint.py requires every participant
at one logical step and caller-provided quiescence. Do not silently
paste this state into runtime/session.py/daemon/persistence.

## Verification boundary and dependency manifest

Eleven prospective test functions (thirteen pytest cases with two
paired parameters) cover the unchanged matched actual integration
arms, missing/invalid/held refusal before native call, definitive
admission False/no simulated call/no bridge retry, ambiguous admission
hold/no fake terminal state, owned receipt copy binding before native
description, stage/precommit drift with outstanding native STAGED
record and zero commit/abort/resolve calls, lost acknowledgement and
native-only reconciliation, post-success reconcile snapshot failure
with single anchor/count advance and no second resolution, wrong
grant, committed trace tamper or actual copied ANN stage failure, and
nonalias/replay refusal. No test executed here; no passing result or
scientific claim. Standalone fixed
and #657 tests remain unchanged. Independent source/test review must
verify exact pins, real Torch API, all receipt/call counts, causal
witness support, no fake continuity or default path change before
ordinary 3OS tiny CPU CI only. Do not manually dispatch benchmarks.
Independent biological parameter/actual voltage fit, trained encoders,
held task learning/retention and real outcome authority remain open.
No task learning/generalization/biological equivalence or AGI claim.

The following 213 repository-relative Git blob pins were verified as
present in the exact nontruncated main tree stated above. This is a
conservative selected source/context inventory including all core
Python and perception files, prior #657 pins, existing #653/#657
fixtures and actual main/ANN imports; it is not a verified installed
Python/Torch binary closure or assurance that every optional loader
branch is safe/eager-imported. Independent review must verify the
relevant actual import closure. No pinned source is being modified.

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
