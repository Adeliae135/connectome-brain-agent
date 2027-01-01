# Receipt-bound immutable TRAIN weight lineage and fixed EVAL_ONLY boundary
# Prospective source-only contract (2027-01-01)

Status: UNEXECUTED / NO PR / independent exact review pending.
Three proposed files only:
- core/execution/receipt_bound_weight_lineage.py
- tests/test_receipt_bound_weight_lineage.py
- docs/RECEIPT_BOUND_WEIGHT_LINEAGE_DRAFT.md (this file)

Exact confirmed post-#660 reference main 47b1507dbefbc651637835c212ee06d0ca9bd895,
root tree 1f65af9c4964f2fac203d797569dd71ecaadad7c (2346 entries, nontruncated).
All 239 source/context pins in the accepted task-level native temporal
relation preregistration unchanged. No edits to #657, #659, #660,
native kernels, default ANN agent, receipt role guard, runtime daemon,
checkpoint formats or workflow. No source execution, task run, held
instances, scoring, code execution or Git mutation undertaken here.
This is the missing infrastructure beneath that preregistration,
NOT the high-level relation task graph/readout, environment, dataset
generator, scoring/evaluation implementation, independent durable
authority or actual learning result. Actual task execution remains
HOLD until separately reviewed authority/manifest/readout/lineage
assembly and explicit experiment admission. Re-pin on base advance.

## Public API boundary and deliberately narrow scope

The exact existing ReceiptBoundLearningSession (blob
1733c18c6a29fc92b882c26f96a8f558fd9ad3ac) accepts TRAIN only,
owns the detached native configuration and authoritative actor
record, validates exact shape/backing/clock/identity/config, and
returns normal owned trace on confirmed canonical commit. Its public
snapshot() returns a validated settled (anchor,record) copy iff no
claim/pending attempt, in IDLE or TERMINAL. It has no public reset
carrying learned weights, close/terminate scope command, cross-scope
lineage, HELD evaluation role or arbitrary native-state import.
No private _sim/_c/_record/_phase use in this module or patching
any native learner attribute. Its actor's explicit independent
closure is a NEW external contract, not inferred from local IDLE.
The original actor's canonical record remains unchanged; actor
must permanently close the old scope against further native
admissions. A caller cannot grant itself the capability by hashing
an arbitrary record.

The existing HeterogeneousCircuitConfiguration and pure native
checked_config, initial_native, native_id, checked_record, tensor_id
are reused to validate exact original TRAIN configuration,
fresh genesis, final canonical record and learned weight identity.
They do not alone confer actor authority. New TrainEpisode and
immutable WeightExport describe source/lineage only, not grants.
The independently supplied authority must know the authorized plan,
scope/config/genesis and actual actor-owned final canonical record,
verify full receipt and outcome lineage, own one-use closure and
next-scope admission and maintain its own closed export registry.
No default authority, self-issued token or arbitrary rehashed
weight transfer. Test authority is explicit, synchronous and
manufactured; no production actor nor persistent/durable proof.

PreparedFixedCircuit (blob 8445756e0846bda7d20be29759bc52af1ca4f2ed)
already supplies the numerical no-learning path for EVAL_ONLY:
when plasticity_parameters is None, simulate(current,initial_state=None)
uses fresh native state and no learner/modulator, owns copied graph,
rechecks configuration and validates final state. This module derives
a distinct exact sealed fixed config from the actor-closed exported
weights; it does NOT restore a learning checkpoint into a fixed
config, rewrite native fingerprints, use HELD as TRAIN, call
ReceiptBoundLearningSession for evaluation, or directly access
private prepared model state. No action execution, reward, guessed
score, reference answer or label in frozen evaluator API or native
state. The independent evaluation owner may score a returned trace
using the later separately reviewed task readout; this boundary only
returns normal input-only actual trace and a numerical receipt, not
an answer or score.

Scope is existing #657 manufactured little-endian owned CPU FP32
batch one, 1..16 neurons, 1..256 edges, delays 1..16, window 1..16
for TRAIN, at most 64 TRAIN experiences per episode. Exact current
bound 0..5000 pA. Frozen fixed query horizon <=32 steps and per
evaluator grant <=123 cases, <=3936 outer steps (matching the
registered task proposal maxima, potentially much smaller). Global
plan caps, dataset split, candidate freeze chronology and independent
training/evaluation separation are further actor/evaluator duties;
no authority or lifecycle operation silently expands them.

## Immutable TRAIN export and fresh next-scope contract

TrainEpisode includes explicit digest of preauthorized plan, named
arm/seed/stage, ordinal, prior exported digest, task ID and exact
authority/session/source/mapping/window/expected window count.
kind=TRAIN_EPISODE requires at least one committed TRAIN window.
kind=INITIAL_FIXED is explicitly untrained fresh genesis only,
ordinal zero, stage A, zero windows; useful for unchanged native
fixed baseline, never represented as learned or used to start a
next TRAIN episode. A fixed-initial result on an identical frozen
manifest can be referenced across stages, not scored again to
create artificial evidence. Plan and actor independently fix every
allowed episode and input/outcome identity; local structural
checking isn't authority.

terminal_candidate(config,episode,anchor,record) is a PURE
candidate inspection function, not an export permission. It
validates exact configuration and scope, recomputes true genesis
and native ID, checked_record against exact expected final anchor
and window count, all ledger entries and native checkpoint, and
copies learned weights [1,E] from its actual native state into
immutable little-endian FP32 bytes. Verifies finiteness, exact
dtype/storage, declared weight bounds, unchanged inhibitory
weights bit words, tensor/raw digests, stable record before/after
copy and configuration identity. Canonical metadata binds all
episode identity, source/config, ordered neuron/edge/delay/
conductance/time structure (excluding mutable learned weights
and provenance), explicit rule identity, original genesis anchor
and native digest, final anchor and native digest, exact ledger
and outcomes digests, learned weight tensor/raw identity and
inhibitory identity. WeightExport is frozen dataclass with
metadata and weights bytes, no mutable tensor or native state.
Its digest is SHA-256 of the metadata canonical bytes containing
the immutable weight identity. A valid local digest does not
authorize use; forged consistent bytes can be locally well-formed
but must be refused by the independent authority.

Pseudocode ONLY (public protocol, no actor implementation here):
  # Actor starts with independently preapproved spec/config/scope,
  # exact task and actual receipt authority; TRAIN uses normal API.
  export = export_terminal_weights(learner, original_config, episode,
               authority=lineage_authority, terminal_token=sealed_token)

Actual module obtains settled public snapshot, computes exact
candidate, calls authority.close_train(terminal_token,candidate).
The actor must verify exact expected plan/schedule/episode and
terminal TRAIN state, actual canonical actor-owned record and
anchor, no active unresolved or pending grant, independent allowed
configuration, actual final outcome/receipt history and one-use
token. Only after permanent closure of the original scope
(future admit and open denied) may it return authoritative
(anchor,record). The helper recomputes exact WeightExport from
that actor record and again from fresh settled learner.snapshot,
requiring equality. If closure refused, unknown, throws, actor
record differs, or learner/config state drifts, no export returns;
retire attempt/stream, no retry or invented closure. If the actor
closed but acknowledgment was lost, it alone may retain the
terminal record; no automatic recovered export or authority
resolution in this module. Separate external lifecycle recovery
is a future concern, not a promised durable action.

Next TRAIN:
  nxt = open_next_train(export, original_config, next_episode,
              authority=lineage_authority, next_token=separate_token)
  learner_next = nxt.learner
  config_next = nxt.configuration  # caller-owned, keep source exact

Pure derive_next_train_config validates immutable export/config
self-consistency (not authority), exact predecessor export pointer,
plan/arm/seed, increasing ordinal by one, A->A/A->B/B->B only,
distinct task and session ID, same authority/source/mapping and
window. Actor must verify the exact preauthorized task list,
ordinals and no replay/branch globally, not just immediate
predecessor. Derive provenance digest from previous exporter digest
and next episode metadata, clone exact ordered graph and learned
weight bytes only, preserve identical immutable dynamics and rule,
produce actual fresh initial_native/genesis digest using new
configuration, independently bound next scope. No previous
voltage, adaptation, synaptic conductance, queue, event history,
arrival/post trace, eligibility or RNG/input cursor is carried
into new episode. This is a deliberately fresh episode with only
synaptic weights inherited; old actor record remains unchanged.

authority.authorize_next_train(next_token,export,proposal) must
independently know the closed export and plan, verify exact
record/weight/next config/scope/genesis against its own registry,
consume one exclusive next token once, and return a receipt actor
object preauthorized only for that next scope/genesis. The module
re-derives exact config/proposal to check callback drift, then
opens actual standard ReceiptBoundLearningSession (no constructor
or private phase bypass), verifies public initial snapshot with
empty ledger, exact fresh genesis/native ID, exact weights and
source/config after open. Failure/ambiguity retires request; no
retry or reuse. Caller owns return configuration; keep exact
for subsequent lineage export. Trusted serialized in-process actor
contract; no multi-process persistent transaction or durability
claim. Independently reviewed actual authority implementation
required for experimental lineage. The source test implements
an explicit synchronous closure registry as test-only evidence,
not a real durable/production actor.

## Separately authorized frozen evaluation contract

FrozenEvalSpec binds plan, export, named evaluation arm/seed/
stage, evaluator-only manifest, readout source/version SHA,
fixed scope caps and explicit profile. Exact declared profiles:
fixed (no cut edges), recurrence-cut (unique sorted allowed
excitatory edge indices), inhibitory-cut (unique sorted
inhibitory edge indices). Only independently preauthorized
actor manifest may grant exact cut indices and scope; local
polarity/geometry validation isn't proof of role/topology.
Counterfactual ablation zeros only named weights in new fixed
copy, no plasticity (no regrowth), other weight words unchanged.
Memoryless query-only comparator is an explicit separate
authorized input manifest; no hidden reset inside a query.
Original initial-fixed seal may be evaluated as static baseline.
Task-level parameter/count/retention gates, native signed/zero/
wrong/fixed/cut/memoryless controls, ANN SSM and non-neural
reference remain the original preregistered design. No scores
or actual task implementation in this source.

derive_frozen_config(export,original_train_config,spec) is a pure
candidate derivation, not a grant. Checks immutable export
self-consistency, original allowed ordered graph, initial baseline
genesis if appropriate, exact learned weights/inhibitory identities
and new spec/link. Uses cloned exact FP32 weights (or explicit
frozen ablation) and identical neuron/edge/polarity/delay/time/
conductance structure, removes plasticity_parameters and
excitatory_budget_nS, derives new provenance digest from exact
export and FrozenEvalSpec, computes new fixed config fingerprint,
structure/weight digest and FrozenDescriptor digest. Different
fixed config is authentic new derived config, not editing
prior learned checkpoint fingerprint. Prepares actual public
PreparedFixedCircuit(recheck_configuration=True); no learning
simulator or authority claim is created.

EvalQuery is strictly input-only: role must equal EVAL_ONLY,
case_id, exact input current digest, exact observed query marker
(integer step or None for an explicitly absent query), step_count,
observation_digest computed canonically from locked manifest
digest + case ID + current digest + step_count + query marker.
No target label, selected response, correction, signed outcome,
reward tensor, score, TRAIN receipt, role override, externally
supplied native state or continuation. Current exact bounded
owned contiguous little-endian CPU FP32 [steps,1,N], independent
input-only case grant; caller cannot pass a label as query
metadata or inject a solver result. Manifest digest is a
commitment, not training data, label or numeric input. Independent
evaluation authority prevalidates exact case identity/observation
and all candidate seals; a local query digest alone is not a grant.

Pseudocode ONLY:
  frozen = FrozenEvaluator(export, config, spec, authority=eval_authority)
  # External evaluator preauthorizes the exact input-only case and
  # fixed descriptor, independently knowing the actor's closed export.
  result = frozen.run_case(query, current, evaluation_token=one_use_token)
  # Independent evaluator verifies receipt/trace digest and scores
  # task answer with sealed labels outside this module.
  # No score/target/response re-enters native state or TRAIN.

run_case phase IDLE->CHECKING->ADMITTING->SIMULATING->COMPLETING->IDLE.
Any invalid/refused/uncertain/callback/trace/guard failure terminalizes
this evaluator, no retry, no held re-evaluation on same instance.
Distinct evaluator authority admit_eval(token,export,descriptor,
request) returns exact True only after verifying independent
actor-closed export, evaluator plan/split/case/readout/ablation,
current/observation/clock identity and overall caps, consuming
one case grant on actual canonical evaluator ledger. Otherwise
no native call. A positive grant never authorizes learning or
TRAIN receipt. No labels, response or score in these structs.
Actor must enforce one-use across instances and total plan budget,
including after unknown disposition; local evaluator additionally
tracks exact case IDs and consumed steps, explicit phase and
serialized RLock reentry rejection. Retire stream on ambiguity,
no recovery of trace based on a guessed receipt.

After admission, verify owned exact current and fixed configuration,
descriptor/source/weights and public PreparedFixedCircuit
config_fingerprint again. Sole numerical operation is the normal
actual fixed simulate(owned,initial_state=None), no modulator
argument, learner, state carry, private numerical call or native
TRAIN snapshot mutation. Public full trace fields exact shape/
dtype/backing and digest of owned copy checked using existing
trace_payload_id; actual final HeterogeneousCircuitState must have
plasticity None, exact config and logical step. Use public
to_sections and strict canonical digests of native voltage,
adaptation, conductances and pending ring tensors for fixed final
state digest (distinct schema; native_id of TRAIN requires
plasticity and is not repurposed). No state or weights imported
from result to next query. Authority's complete_eval(request,
receipt) sees only actual fixed trace digest, fixed state digest,
request/descriptor/step identity; must confirm exact True after
its own case ledger completion. No response/label/score in receipt.
After callback reverify configuration, descriptor, received input,
normal returned raw/owned copied trace and fixed state digest.
Only then return numerical receipt and owned mutable trace copies.
Not immutable result tensors, not an actor-authoritative score,
not a recovered trace. Independent evaluator must verify these
returned actual trace bytes and exact authority-confirmed receipt
before task-specific readout/score. If completion succeeds but
receipt return unavailable, case remains consumed; no second
simulation or recovered trace. External evaluator stores
authoritative case ledgers and one-use state; not durable service here.

## Focused prospective tests (not run)

Eight deterministic manufactured boundary test functions only, no
relation graph, training task, real held data or actual task score.
Use the exact existing small #657 test fixture and fixture actor
methods with independent synthetic scope/genesis and one-opening
actor. No external biological/cognitive experiment or previous
held data. In future ordinary CI, a few tiny local learning
fixture commits supply genuine changed native weight words where
needed; separate explicit EVAL_ONLY input fixture is not a held
task/example, never calls receipt learner for eval. Tests spy on
public PreparedLearningCircuit.simulate / PreparedFixedCircuit.simulate
where needed, not learner private attributes, and assert no
numerical call on refusals/replays. No scientific claims from
these tests. No extra task benchmark in unit tests.

- Actual settled learned terminal export from authoritative record,
  old scope permanently denied, exact copied weights and next TRAIN
  fresh actual genesis (all dynamics/learning traces reset, no
  arbitrary state patch), one-use next grant and ordinal check.
- Locally self-consistent forged weight metadata/raw rehash is
  refused by actual independent closed export registry in both
  next TRAIN and frozen eval admission. No authority from digest.
- Explicit untrained initial-fixed genesis export kind/denial of
  wrong terminal token; separately fresh baseline scope, next
  TRAIN derivation forbidden.
- Actual normal frozen fixed trace, fresh genesis per case,
  unchanged authoritative TRAIN record across fixed eval calls,
  no modulator/learner or previous fixed state in invocation;
  authorized cut derivation/polarity check; mutable returned
  trace not aliased, receipt metadata has no score/label,
  same observation across two distinct preauthorized case IDs
  yields exact same trace and fixed state digest. Duplicate case
  refused, no numerical retry.
- Wrong role, fabricated input-observation digest, mutated current
  or wrong eval token all refuse before numerical work; no score,
  no completed case, scope retired.
- Actual fixed completion acknowledgment lost AFTER authority
  records result, no trace returned and no rerun.
- Terminal close acknowledgment lost after external actor closed,
  no candidate export returned; outstanding staged TRAIN native
  attempt cannot reach closure authority or invented abort/commit.
  These last two separate functions in exact test file (eight
  tests total; no forced simulation of the whole research task).
If any contract or fixture test fails, preserve exact failure
for review; no changing preregistered task thresholds or hidden
data as a workaround.

## Actual task HOLD and independent authority limitations

This module does not implement the proposed relation task graph,
training episode schedule/action feedback, truly independent
external plan evaluator, task readout, label-sealed evaluator
or scoring/retention resource harness. The accepted proposal
specifies those graph/role/train/held split seeds, coverage/
balanced accuracy, learning vs matched frozen/no-reward/wrong/
recurrence/inhibitory-cut/memoryless/strong ANN/non-neural gates,
eighth-step TRAIN receipt windows, fixed query case maxima and
all leakage constraints. Preserve all those criteria; no
experimental run yet. Implement and independently verify the
required source/task/evaluator authority and distinct role-
restricted manifests before any later isolated bounded run.
Without independent terminal/next/evaluation authority that
actually knows the plan, owns actor canonical records, enforces
unique grants and protects held labels until all snapshots
freeze, the source candidate is NOT safe to score actual held
tasks. No local rehash can replace independent authority.
No durable/process-concurrent closure, actual actor permission,
memoized held score or crash recovery promised. No default/ANN
removal, MPS/CUDA claim, real data/sensor/action or biology.

## Exact source/context manifest

All 239 prior task preregistration pins match the exact above
post-#660 main. The new module imports the existing canonical
native configuration, #657 receipt helper/public API, actual
PreparedFixedCircuit and strict tensor/record checks. Tests
reuse exact #657 and #659 test-only fixture/control helpers.
Existing #660, ANN SSM and prior negative evidence paths
remain context. No existing pinned source modified. This is
a conservative selected source/context inventory, not complete
installed binary import closure. Verify exact relevant closure
again during independent source review, and HOLD if main moved.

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
74a59b717c8073a29f18686b0ee51ea4144ac2d1 perception/receipt_bound_inhibitory_temporal.py
ead18f9bc739f1070ba3f2382531720e8f0b3cf5 tests/test_receipt_bound_inhibitory_temporal.py
bf2177ebb474d01adb08289f230e76c5301bb209 docs/RECEIPT_BOUND_INHIBITORY_TEMPORAL_DRAFT.md
4f237e6b23abd48635b28c5f4eab55ea8b0cf0be docs/CURRENT_EVIDENCE_AND_INTEGRATION.md
dd0dc2b45ff62738b0db27b04b50990f67737cd8 docs/SNN_VISUAL_MOTION_TRANSFER.md
31bd19097527a2f758eec4d6e4a10d611be75e13 evaluation/snn_visual_motion_transfer.py
8a5d67ea3b30d44343a10acfc7025ecbb4e757e6 tests/test_snn_visual_motion_components.py
f292cd214f63f90a83df0412cfa2d9172f980d6c tests/test_snn_visual_motion_transfer.py
7fd3e3bfbc89e1349b86ca6215b74201641d08df docs/CONTEXTUAL_SPIKE_DISCRIMINATION.md
be056a9e3b31de7d4e117a28b59f56cc52ed9bf0 evaluation/contextual_spike_discrimination.py
07e3ecbeb01e2073c37931abbb29a53840e58dd1 evaluation/results/contextual_spike_discrimination_qc.json
29811c1bb182e84cf0a1375e33b1791356e4d3e9 evaluation/sequential_reward_retention.py
7e4c2c3daf572b275cc8402c3faa4e4c28833941 tests/test_sequential_reward_retention.py
e653bab28adb91c25ea237c7c421273c9edac731 evaluation/delayed_reward_associative_learning.py
51cb5db15fbdc08900f5f4255a384316bdd384dd docs/DELAYED_REWARD_LEARNING_BENCHMARK.md
061e2e342185d507ea58120e84e1c98a05e31ef8 evaluation/delayed_reward_learning.py
380f4f7edeae06413a757e3dfe671ec477ab1704 training/engine.py
ffeb7054641edaf56aaf92b2fdf86375f57fcec5 docs/COORDINATED_RUNTIME_CHECKPOINT.md
d9a4194e31fed62384f4167493228637150f7d3b docs/NEURAL_RUNTIME_BACKENDS.md
97ba798b25b57fd14b300788ea5754983b137376 docs/CROSS_PLATFORM_RUNTIME.md
