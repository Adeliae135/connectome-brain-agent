# Fabricated multi-neuromodulator extracellular field scaffold (prospective)

Status: V2 narrow identity-type correction to source-only candidate. No biological fit, task learning,
actual signal data, default-agent wiring, production authority, performance
measurement, experiment, or test execution by the author. The source pack
contains proposed fabricated numerical tests, not a measured result.

## Scope and existing contracts

The exact reviewed context base is main 37012b33b8eb70dc09fe0cb801c357f7f31f3ea8
after PR #665 was merged. Final CI for that base is an independent root gate.
This candidate adds only:

- core/dynamics/neuromodulator_field.py
- tests/test_neuromodulator_field.py
- docs/NEUROMODULATOR_FIELD_DRAFT.md

The existing core/cognition/brain_model.py NeuromodulatorAndMetabolism is a
trainable Linear(hidden_dim+2,3) followed by sigmoid. The latent vector,
VRAM ratio and latency budget feed the three values. Neither this network nor
the existing main_agent.py use an explicitly quantified neurotransmitter
field. The existing core/cognition/volume_transmission.py VolumeTransmissionField
is trainable Conv1d smoothing of hidden features with learned alpha. Those are
existing ANN functionality, not molecular release, measured diffusion, or an
NO concentration model. They remain byte-identical. This scaffold does not call
nor replace either, any encoder, cortical module, live daemon, checkpoint store,
or action pathway. It adds no optional imports or changes to __init__.

The native delayed three-factor STDP kernel takes one modulatory scalar per
batch row per numerical step. Its input is an explicitly caller-supplied
signal, not inferred neurotransmitter state, and its biological interpretation
is not validated. The receipt-bound learning session applies the independently
sealed outcome scalar at the first step of its authorized observation window.
Nothing added here creates an actor, authorized observation or outcome, a
receipt, a learner, a synapse, a claim, an actual update, or a new live pathway.
The existing receipt / canonical native state / fixed EVAL_ONLY restrictions
remain untouched. The opt-in field numerical proposal is not a valid receipt.

The independently developed receptor-specific synaptic scaffold is a separate
lane: ionotropic receptor conductance and metabotropic effector models do not
consume this field by default. The existing human receptor summary and sensory
receptor context are source-labeled metadata, not model parameters. No receptor
binding-map to concentration, conductance, local spread, gain, polarity, or
learning conversion is performed. A future specifically reviewed interface
must identify receptor subtype/compartment and independently supported mapping,
not merely reuse a transmitter name. No overlapping implementation is intended.

## Biological motivation, NOT a parameter source

Measured human effects depend on receptor and recording context, not a
one-transmitter/one-sign rule. Human neocortical slice recordings demonstrate
different 5-HT responses: 5-HT2A-associated depolarization and 5-HT1A-associated
hyperpolarization. Primary report: Newberry et al., Brain Research (1999),
https://pubmed.ncbi.nlm.nih.gov/10375681/ . Human temporal cortex slice
measurements of calcium-dependent nitric-oxide-synthase activity motivate
keeping NO production distinct from vesicular release, not a particular
clearance or spread rate: Fontana et al., British Journal of Pharmacology
(1997), https://pubmed.ncbi.nlm.nih.gov/9384511/ .
Additional context reviewed separately: human striatal DA/5-HT measurements
(https://pmc.ncbi.nlm.nih.gov/articles/PMC7736619/) and human neocortical
ACh/NE context-specific circuit effects
(https://www.nature.com/articles/s42003-024-06546-2). These studies do not
establish a universal sign or numeric calibration for this implementation.
No parameter, receptor occupancy, source cell localization, concentration
time course, diffusion coefficient, or reward label is taken from those papers.
No human extracellular concentration data were accessed for this candidate.

## Explicit mathematical scaffold

Four fields are required in exactly this channel order:

- dopamine
- acetylcholine
- noradrenaline
- serotonin

An optional fifth is nitric_oxide. All four required channels take an explicitly
caller-supplied nonnegative release-equivalent concentration increment; NO,
if configured, takes a separate explicitly supplied production-equivalent
increment, never a vesicular-release slot. Both are nM-equivalent inputs over
one integration step, treated here as impulses at its start. There is no
endogenous release, spike-to-vesicle inference, NO synthesis enzyme model,
transport saturation, feedback/autoreceptor, binding, receptor occupancy, cell
identity or transmitter cross-conversion. No biological polarity defaults.
A caller must explicitly specify the zero input for a quiet step, and must
provide even zero NO production if NO is included. Missing NO is not measured
zero. All numbers in proposed fixtures are invented engineering values.

For B independent batches, K=4 or5 independent molecules, and S equally
effective-volume sites, C[b,k,s] is a CPU float64 concentration in nM. No
volumetric atlas, physical intersite distances, micrometer radius or measured
diffusion coefficient is implied by those units. The ordered site IDs and
explicit undirected links define a bounded abstract local exchange graph.
The model has no spatial dependence beyond that provided graph, no global
averaging, no channel mixing, no external source at unconnected sites and
no exchange across batches. Sites are equal effective volume by assumption;
the sum of site concentrations is proportional to amount but not total moles.
The channel's explicit k_clear and k_spread are effective rates (ms^-1);
edge scale is a dimensionless relative symmetric exchange multiplier.
Each channel separately identifies an explicit fabricated parameter source,
positive concentration cap, and nonnegative per-step input cap.

One field step of the configured positive dt_ms uses the following ordered
split update for each batch and channel:

  injected_i = C_i + input_i
  cleared_i = exp(-k_clear * dt_ms) * injected_i
  f_ij = dt_ms * k_spread * edge_scale_ij = f_ji
  retain_i = 1 - sum_j(f_ij)
  Cnext_i = retain_i * cleared_i + sum_j(f_ij * cleared_j)

Only the same cleared snapshot is read for all links, so transport advances
one graph hop per numerical step. It is a synchronous convex first-order
exchange approximation, not an exact reaction-diffusion PDE, electrical
conductance, extracellular concentration fit, or proof of biological delay.
The site retention and all exchange terms are nonnegative. Require each row
sum <=1, rejecting unstable dt/geometry rather than silently substepping or
renormalizing. Symmetry with equal effective volumes conserves total site
concentration in exact arithmetic; first-order clearance is the explicit
sink. No hidden normalization, cap clipping, or channel conversion.
Concentration above a declared cap (including immediately after input, before
clearance) is rejected. Nonfinite, negative, wrong dtype/device/shape/clock,
bad cap, unknown provenance kind, geometry or configuration mismatch are
rejected. At hard concentration boundaries or extreme subnormal magnitudes,
FP64 roundoff may cause a conservative rejection; no hidden clipping or
claim of interval arithmetic. No learning or downstream effect on failure.

The step report preserves per-batch/per-channel concentration sums before
input, input increments, clearance loss, before/after exchange, and numeric
exchange residual. A conservative FP64 accumulation check uses
16*eps*(S+edge_count+4)*nonnegative concentration sum; it checks accounting
under bounded operations, not empirical data, accuracy versus a PDE, or a
scientific acceptance threshold. The test suite specifies exact small
hand-calculated witnesses and long quiet continuation within floating-point
tolerance. The output state and reported tensors do not alias caller input
or each other. Original state and drives are never changed. The immutable
configuration consists of tuples/frozen dataclasses and has an exact hash
including source claims. State snapshots and restore are detached CPU FP64,
strict-schema, config+step-bound copies. The caller must serialize concurrent
mutations and own transactional commits externally; this is not a durable or
tamper-hard checkpoint format, actor, authorization engine, or replay system.

Resource protection: max256 sites, max4096 distinct ordered undirected links,
max64 batches, max signed63-bit logical step, max1000ms dt, max1000/ms rates and
max1e9nM concentration. The actual per-channel bounds must be explicitly
supplied by caller, and the stability check is stricter when needed.
These are software/numerical bounds, not claimed physiological ranges.
The pure CPU FP64 implementation is a small auditable reference, not a
performance claim or GPU/scalable backend. It does not schedule steps.

## Explicit learning signal policy: optional, local, bounded

No molecular field directly modifies an existing neuron, synapse or learner.
No DA=reward, ACh=attention, NE=arousal, serotonin=inhibition, or NO=plasticity
assignment is made. No inferred behavioral reward. Any future external caller
that wants a purely numerical signal proposal must supply a separate exact
LearningSignalPolicy bound to the FieldConfig fingerprint, one explicit
site_id, independent fabricated source, and all channels in exact order with
reference concentration, positive scale, and signed coefficient (including
explicit zeros). The absolute coefficient sum must not exceed one.

  z_k = clamp(C[batch,k,site] - reference_k, -scale_k,+scale_k) / scale_k
  proposed_signal = clamp(sum_k(coefficient_k * z_k), -1,+1)

The clamp precedes division, and scale is bounded >=1e-12 nM as a software
numerical bound, not a measured sensitivity. The result is an independently
owned CPU float32 [batch] candidate row, carrying field step, config and
policy identity. It is not a reward, an action outcome, an authenticated
signal or authority grant. No inference or training call is made, including
when the proposed row is nonzero. Never write a field output into a receipt
as if the field itself were an independently observed environmental outcome.
The existing direct numerical learner can be given an exact caller-approved
[time,batch] modulator only in a separately reviewed experiment; temporal
alignment, target policy, independent authorizations, receptor/cell boundaries
and task controls are still required. The receipt-bound session's independently
sealed outcome semantics cannot be bypassed by the field. Including NO in a
policy is an explicit engineering choice, not a biological binding assumption.
No built-in policy, automatic mapping, or default sign is supplied.

## Public API (no existing callers altered)

ParameterSource(kind=FABRICATED_ENGINEERING, source_id, source_sha256):
caller declares an identifier and 64 lowercase hex digest. These are labels
and fingerprint inputs, not proof of source authenticity or permission. Only
fabricated-engineering kind is accepted in V1; a real-data provenance pathway
would need independent review. Fixture source hashes identify their fabricated
labels, not downloaded evidence.

ChannelParameters / FieldEdge / FieldConfig:
all rates, channel caps, link scales, ordered site IDs, time step and provenance
are explicit. No default numeric biological parameter. The source labels
are fingerprinted; identical geometry with different source is a different
configuration.

initial_field(config, batch_size) -> FieldState: zero genesis.
advance_field(config, state, FieldDrive(...)) -> FieldStepResult:
new state and accounting report, no mutation of inputs.
snapshot_field(config, state) -> dict and restore_field(config, dict) -> FieldState:
owned explicit state continuation bound to config and clock, no authority.
propose_learning_signal(config, state, LearningSignalPolicy(...)) ->
LearningSignalProposal: separate candidate number, no application.

The proposed tests demonstrate manufactured one-hop and repeated symmetric
exchange, no cross-channel/batch mixing, explicit optional NO production,
channel-specific clearance and transport, isolated and uniform sites,
accounting and ownership, snapshot continuation and failure cases for geometry,
source, clock, shape, grad, dtypes and caps. Distinct policy signs, local site,
zero policy, clipping and coefficient/source/schema refusals are tested with
fabricated arrays only. There are 22 test functions, prospectively 42 pytest
cases including parameterized channel, malformed edge, dt, release and
strict metadata identity-type tests. V2 refuses equality-only impostors
(including string subclasses) at state/drive/policy digest, policy site,
projection channel, checkpoint schema and checkpoint dictionary keys.
Numerical methods, caps, provenance scope and no-learning behavior are
unchanged from V1. The independent V1 numerical acceptance is static only;
V2 is a narrow correction requiring independent review.
These counts are static and not an execution result.

## Integration and review gate

Independent exact source review must verify the public API, ownership,
positive conservative update, provenance and no-hidden-learning contract,
then ordinary fresh repository tests on approved baseline. No reviewer
may infer experimental performance from constructed cases or replace old
default functionality. The candidate is not executed or merged here.
No local PC, paid resource, shared compute, actual task or human data required.

The companion receptor scaffold can later consume explicitly declared ligand
inputs only through a separately versioned receptor-specific interface. Any
physiological deployment must identify actual ligand kinetics, clearance and
transport compartment geometry and separate data source, including subtype-
specific receptor expression, occupancy/coupling, target and units. A new
biological or task validation needs independent source/role/freeze and
paired controls (zero field, fixed field, per-channel explicit perturbations,
same graph/readout/seed, no held updates) plus ordinary existing gates.
No empirical values, reward inference, global reinforcement substitution,
or automatic promotion merely from this numerical scaffold.

## V2 provenance-only boundary correction

V1 pack preserved in the owner-private archive (not publicly linked).
V1 source SHA256 b4f44420ad3cf64ee5c0a78109902bc72faf0854a0cf57f3f307d4d7d47ee1fe;
V1 tests SHA256 439e750533cbfb3212380d800879be486f46805d855f3b2f903eec425c476bc8;
V1 docs SHA256 c2d2e154067631889715b5328a652dc5f4abd7168240b2ed40907d86714311cd.
Independent source review accepted numerical design but required exact type
checks before comparing identity strings; V2 adds only these checks and
fabricated non-string-equality and string-subclass refusal witnesses. This
prevents malformed metadata from passing ordinary Python equality; it is
not a malicious-Python or external cryptographic authority claim.
No scientific formula, parameter, endpoint, field geometry, checkpoint
schema, numerical resource bound, or policy projection formula changed.
No execution by author. Existing source/context pins are unchanged.

## Exact context pins (Git blobs at reviewed base)

These pins distinguish direct package imports and inspected integration
context. This new source imports only Torch and Python standard library
plus its ordinary package initializers; it does not import any of the
existing neuromodulation, receptor, circuit, learner or runtime paths below.
No broad dependency-tree or ordinary CI pass is claimed.

core/cognition/volume_transmission.py  47cb46792000d063dc5f5f0b5e11c4e260c55b8e
core/cognition/brain_model.py  111d2a5c7d2b154dc595f5e2bfe112b4fe55cd47
main_agent.py  46ab629283070360bbf6e5d218cd9b274f60da14
core/plasticity/delayed_three_factor_stdp.py  563a2f8282c0aa63070a9d4de520f28c3773bc34
core/execution/receipt_bound_learning.py  1733c18c6a29fc92b882c26f96a8f558fd9ad3ac
core/execution/prepared_heterogeneous_circuit.py  8445756e0846bda7d20be29759bc52af1ca4f2ed
core/dynamics/heterogeneous_adex_circuit.py  fb3f43d84ffed2abf0539391c293c72ab313eea0
data/human_sensory_receptor_context.py  0a22e364bbb1ba0861ee384269751084a0550975
data/human_receptor_summary.py  85093cbdd3c4c76b25c668a1ab770fc77cef4867
core/__init__.py  53f3da0dbb0a9f04cc98b524bffe509185dda917
core/dynamics/__init__.py  8297da51dd6f8746130ca6de017f4f67b759cc3f
requirements.txt  e305a932ffede4747efc6a586765ef328c6ab24f
core/plasticity/eligibility_traces.py  aa45d4da9692426f17f691990c74e4130fa3a62d
core/execution/event_driven_conductance.py  c0fdfdf641c552062060173bfd12af740253e2e7
