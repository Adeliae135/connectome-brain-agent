# Opt-in synthetic receptor-specific synaptic dynamics reference

Status: UNEXECUTED / NO PR / INDEPENDENT SOURCE REVIEW PENDING.
This is a source-only, single-target scalar correctness reference for a
future receptor-specific synapse interface. It is not a biological fit,
human receptor density mapping, a speedup, a new default runtime, a
plasticity change or a trained function. No raw/human/held dataset, native
simulation, training, fitting, source/test execution, hardware or paid
resource was used for this source preparation.

## 1. Exact basis and nonbreaking integration scope

Current main 37012b33b8eb70dc09fe0cb801c357f7f31f3ea8, exact tree
f4178f7787b93e5d0ce7953e03aa98ed9cd3fd78, 2366 recursive entries, nontruncated.
This is the actual #665 merge tree; final main CI was pending during
source drafting. Recheck final CI/current main before publication,
and independently re-pin if it changes. The 21 relevant source/context
blobs below are unchanged from previous final main
95cd60f4bcefeefc067637420675ff0b829ba975 and all three proposed paths
are absent from the new main tree.

Current `core/dynamics/adaptive_dynamics.py` defines
ConductanceSynapseParameters (aggregate excitatory/inhibitory reversal
and decay), ConductanceState (excitatory_nS and inhibitory_nS tensors)
and _integrate_conductance_step: decayed old conductance plus nonnegative
event increments in nS, with current g_nS * (E_mV - V_mV) in pA. The
event-driven LIF correctness reference and heterogeneous AdEx reference
and prepared runtime use that aggregate E/I style. Existing sparse
arrival-timed plasticity operates on graph edges, not receptor-specific
states; native delayed three-factor STDP has signed rewards and does
not fit receptor-specific kinetics. No current aggregate E/I parameter
or event is reinterpreted as one of these receptors automatically.

Only additions proposed:
- core/dynamics/receptor_synaptic_dynamics.py
- tests/test_receptor_synaptic_dynamics.py
- docs/RECEPTOR_SYNAPTIC_DYNAMICS_DRAFT.md

No changes to package init or compatibility aliases, graph delays,
native integrators, aggregate E/I current, prepared circuit, checkpoint,
ANN/SNN receipt training, task authority, source intake/registry or
neurotransmitter/neuromodulator field. New code imports only Python
stdlib from an otherwise existing owning functional package.
Explicit caller import only, no runtime wiring and no import-time
registration/data/parameter allocation. One scalar single-target
reference, not a scalable sparse backend or whole synapse graph.

A future opt-in tensor/native adapter would need explicit receptor
per-edge/release mapping, synchronized arrival and membrane ordering,
state/checkpoint identity, measured integration and precision parity,
independent empirical parameter intake, perturbational validation
and frozen control comparisons. Do not simply add these currents on
top of the same aggregate E/I events, which would double-count.
Do not promote default, remove old path or change learning until
separately reviewed functional and numerical evidence warrants it.

## 2. Typed, distinct model contracts (synthetic only)

Receptor enum: AMPA, NMDA, kainate, GABA-A and GABA-B. No generic
glutamate/GABA label coercion, and GABA-A/BZ binding assay is not a
separate channel. Configuration contains an explicitly ordered unique
subset of channels at one target, canonical in that order. Missing
channel means not configured in this synthetic model, not empirical
absence. All parameter numbers are supplied as exact finite Python
float values with units; no defaults. No biological subtype choices,
kinetic/reversal/temperature defaults, source-density numeric input,
or fitted parameter claim.

IonotropicKinetics explicitly binds exact receptor AMPA/NMDA/kainate/
GABA-A to drive decay (ms) and response decay (ms). They share a
deliberately simple two-stage linear response proxy but never share
state or implicit parameters. This is not measured receptor opening,
molecular occupancy, desensitization, saturation, permeability,
subunit/coexpression or conductance waveform; such mechanisms need
separate source-backed models. GABA-A reversal in particular is
explicit, not hardwired inhibitory or universal hyperpolarizing.

GabaBEffectorKinetics is separately typed, only GABA-B, with explicit
metabotropic signal and downstream effector decay (ms). Its response
state controls a synthetic downstream conductance proxy (e.g.
potassium effector in a future admitted model), not an ionotropic
GABA-B pore or chloride current. No G-protein saturation, GIRK
rectification, receptor desensitization or presynaptic release
modulation modeled. Real GABA-B presynaptic inhibition is a different
effect and must not be silently included/double-counted together with
this postsynaptic proxy. No effect on current plasticity, release
field or neuromodulator state.

SynapticCoupling is a separate typed per-channel parameter group:
nonnegative conductance nS per abstract release unit, explicit finite
reversal mV. Independent kinetics and coupling provenance required.
ReceptorArrival is an abstract nonnegative dimensionless engineering
release increment, NOT binding density, molecule concentration,
measured vesicle count, probability or empirical synaptic weight.
Caller supplies exact ordered arrival per configured channel every
step, explicitly 0.0 for no arrival. No implicit missing-as-zero,
polarity mapping or conversion from old conductance events.
Coupling is explicitly independent of response kinetics. This
single-target reference aggregates abstract input for the configured
channel, not individual release sites, receptor contacts or graph edges.

NMDAVoltageBlock is mandatory for configured NMDA. Explicit magnesium
mM, positive scale per mM, positive slope per mV, reference mV, and
typed explicit assumption that required coagonist is available for
this conditional proxy are required, all with separate synthetic
parameter record. No glutamate/glycine/D-serine concentration model,
no coagonist availability inferred from voltage or any dataset;
if assumption unknown do not configure NMDA here. All other modeled
channels explicitly reject voltage-block parameters. Every current
depends on its driving force; only the explicitly parameterized
NMDA response has additional voltage gating. Formula:

    B(V) = 1 / (1 + Mg_mM * scale_per_mM *
                       exp(-slope_per_mV * (V_mV - reference_mV)))

Evaluation uses a stable logistic form; Mg exactly 0.0 explicitly
means unblocked in this artificial model. No implicit constants.
Increasing sampled voltage with positive slope can reduce the
modeled block but never creates a ligand-driven state without
arrival. No claim this chosen form/parameters reproduce human
cell-specific voltage-clamp data; no fitted numerical Mg model.

## 3. Explicit numerical and state boundary

At a step start, each configured channel independently adds the
explicit release increment to its drive. For a fixed positive dt:

    x(0) = previous_drive + release_units
    y(0) = previous_response
    dx/dt = -x/tau_drive
    dy/dt = (x-y)/tau_response

For GABA-B, x/y are abstract metabotropic signal/effector, with its
separate typed constants. For the ionotropic family they are abstract
ligand drive/response. Both are nonnegative engineering state units,
not receptor occupancy and not constrained to [0,1].

Let a=dt/tau_drive and b=dt/tau_response. Analytic update:
x'=x exp(-a); y'=y exp(-b)+x*b*(exp(-a)-exp(-b))/(b-a)
for a!=b. Equal time constants give the exact continuous limit
y'=y exp(-b)+x*b*exp(-b). Implementation uses the equivalent stable
b*exp(-min(a,b))*(-expm1(-|a-b|)/|a-b|) coefficient, with equality
handled explicitly. No Euler time-step fitting. Extreme finite inputs
that overflow intermediate/current/total or cannot advance time
are refused, not silently clipped. Ordinary floating underflow of
exponential tails is allowed; do not assert exact biological zero.

Returned end-of-step ungated conductance = response * explicitly
supplied nS per release unit. Effective conductance = ungated times
NMDA block (otherwise multiplier exactly 1). Current pA =
g_effective_nS * (E_reversal_mV - supplied_sample_V_mV). Positive
means inward/depolarizing by this chosen convention, matching native
aggregate current sign. Reversal may produce either sign even for
GABA-A. Sum via math.fsum, finite guard. Supplied voltage is a single
explicit sampled postsynaptic value used for endpoint readout; this
module does not choose membrane integration order, integrate voltage
or approximate current integral. An adapter must separately specify
arrival timestamps, sampling/integration order and delayed events.

Configuration/record/state dataclasses frozen; exact configuration
fingerprint derived from ordered explicit receptor and exact
parameter record hashes. Genesis creates explicit zero state.
Caller owns and supplies immutable state on every step. Step validates
configuration identities, fields, source bytes/digests, state scope,
strict step/time advancement, all input roster and types before
publication. It returns newly allocated immutable state/readouts,
never mutates caller state, stores global state, performs I/O, or
updates plasticity. Caller can retain or intentionally replay an
artificial state; this is not durable authority or anti-replay
registration for external actions, nor a malicious-Python boundary.

ParameterRecord payload is canonical immutable JSON bytes for exact
group, receptor, synthetic origin, caller record ID and all explicit
field values. Float values use built-in float.hex representation.
SHA-256 checked against actual expected bytes, so a reused record,
wrong field/receptor/kinetic group or altered payload/values fails.
Kinetics, coupling and NMDA block each require their own corresponding
record. build_synthetic_parameter_record deliberately authors new
synthetic records only and does not fetch or authenticate an external
source. Only SYNTHETIC_ENGINEERING origin is admitted. Missing record,
declared EMPIRICAL_PARAMETER_RECORD or RECEPTOR_BINDING_DENSITY origin,
or record mismatch is refused; no empirical admission path. Synthetic
self-authored bytes/hash do not establish independently verified
scientific evidence and must never be used to relabel actual density,
kinetic, cell or receptor-source data. No defaults inferred from
receptor names.

## 4. Biological scope and evidence (mechanism context, no parameters)

The repository's already reviewed Human Receptor Summary is a
descriptive Table S2 schema/intake, not synapse parameters. The source
is Zilles & Palomero-Gallagher (2017), 44 areas and 15 binding assays,
three strata plus whole-depth view, postmortem regional/stratum
fmol/mg protein, [DOI 10.3389/fnana.2017.00078](https://doi.org/10.3389/fnana.2017.00078). Binding density does not
establish individual channel count, synaptic contact count, receptor
coexpression, release, single-channel conductance, effective
conductance, kinetics, receptor activation or inhibitory/excitatory
polarity. No conversion, projection or normalization of these values
is accepted here. No raw or derived table read for this draft.
Existing sensory receptor context is source metadata only, not
anatomical mapping, fitted parameter or runtime admission.

Independent mechanism reviewer identified these useful sources:
- Human L2/3 MTG paired-experiment study, NMDA contribution to unitary
  EPSP amplification/prolongation, spine conductance model-inferred
  and not a universal measured value:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10016070/
- Human neocortical GABA-B pre/post effects, distinct release inhibition
  and slow effector responses:
  https://www.nature.com/articles/s41467-025-59262-8
- IUPHAR/BPS pharmacology GABA-B receptor components/GPCR context:
  https://www.guidetopharmacology.org/GRAC/ObjectDisplayForward?objectId=240
  https://dev.guidetopharmacology.org/GRAC/ObjectDisplayForward?objectId=242
- Human early IPSP chloride dependence:
  https://pubmed.ncbi.nlm.nih.gov/2573696/
- Human neurogliaform compound GABA-A/B responses depend on synaptic
  connection/cell context:
  https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/neuro.04.004.2007/full

These mechanistic citations inform distinctions, not numerical model
parameters; no numerical physiological value has been extracted or
imported. Prospective real parameter evidence must be separately
independently reviewed with exact source artifact SHA, receptor/
subunit/species/tissue/cell identity, synapse locale, recording
temperature/solution/Mg/coagonist/chloride/holding conditions, exact
stimulation protocol, units/reversal/kinetic estimates and
uncertainty, source-to-model correspondence and held validation.
A biological numerical admission adapter is intentionally absent.

## 5. Thirteen prospective synthetic-only tests

The new ordinary unit tests use artificial fixtures only, no native
solver/ANN/SNN training, task, held data, receptor source table,
hardware or actual empirical claims. Test cases:
1. equal-time-constant impulse, independent analytic state/current units;
2. unequal and near-equal two-stage decay split-interval invariance;
3. all five separate ordered states, explicit zero arrivals;
4. independently computed Mg/voltage-block relation and no ligand activation;
5. explicitly zero Mg gives unity block;
6. mandatory NMDA block/coagonist assumption and wrong-channel gate refusal;
7. GABA-B distinct metabotropic type and analytic effector state;
8. GABA-A explicit reversal yields either current sign and zero at reversal;
9. independently literal parameter record bytes/hash and missing/forged/
   density/empirical parameter refusal;
10. invalid numeric parameters, mismatched coupling, duplicate/reordered channels;
11. wrong-state scope/genesis, missing/reordered/invalid arrivals and no
    mutation on failure;
12. invalid dt/voltage and numerical overflow refusal;
13. newly owned state and coupling-only effects, explicit zero coupling.

No tests executed here. Ordinary isolated CI after independent exact
source review only; existing default/runtime unchanged. Pass here
would show bounded synthetic reference mechanics and refusals, not
biological evidence, fit quality, actual sensory perception, receptor
specific learning or task capability.

## 6. Exact source and context pins

These are Git blob pins on the exact main/tree above, all verified
unchanged in both prior and current main. New source import closure
itself is stdlib plus the two existing owning package initializers;
the rest are explicit relevant architecture/context/treatment sources,
not execution dependencies. No raw data, checkpoint or protected
record opened.

53f3da0dbb0a9f04cc98b524bffe509185dda917  core/__init__.py
8297da51dd6f8746130ca6de017f4f67b759cc3f  core/dynamics/__init__.py
fc5ca48c763301601bfe5e7469962593b2a97818  core/dynamics/adaptive_dynamics.py
928352bde523e8f6fc2327cfcc423e76763546f0  core/_legacy/adaptive_dynamics.py
f67ea2967343bb4ed25e7dec27a5fe2e2207b151  core/dynamics/heterogeneous_adex.py
fb3f43d84ffed2abf0539391c293c72ab313eea0  core/dynamics/heterogeneous_adex_circuit.py
52bd1333c10cc1ef9a26618acc44e408441bcfa6  core/dynamics/heterogeneous_adex_runtime_state.py
c0fdfdf641c552062060173bfd12af740253e2e7  core/execution/event_driven_conductance.py
de969ba3ea0f79f09ebfb1d0b2c8f7fea5e5b56e  core/execution/event_driven_conductance_plasticity.py
8445756e0846bda7d20be29759bc52af1ca4f2ed  core/execution/prepared_heterogeneous_circuit.py
e9ae3a27b5de4c5f57a67decdbb4dacb05ab030b  core/dynamics/neuron_dynamics.py
563a2f8282c0aa63070a9d4de520f28c3773bc34  core/plasticity/delayed_three_factor_stdp.py
ec5261594801194559354843a10d519c747d7309  core/plasticity/delayed_pair_stdp.py
aa45d4da9692426f17f691990c74e4130fa3a62d  core/plasticity/eligibility_traces.py
85093cbdd3c4c76b25c668a1ab770fc77cef4867  data/human_receptor_summary.py
0a22e364bbb1ba0861ee384269751084a0550975  data/human_sensory_receptor_context.py
eace2af8e8151fedb3f0b75e945dca6c411b839a  docs/HUMAN_RECEPTOR_SUMMARY.md
ae7a5ce40f6c55f21f9f0ba69219473108603c66  docs/HUMAN_SENSORY_RECEPTOR_CONTEXT.md
4503e9761f063e2bf06af93967432f528284af6a  tests/test_human_receptor_summary.py
9d58222f5849f2a2ef1cef0bdfa96a55453f9b54  tests/test_human_sensory_receptor_context.py
578fa3ae7d49ea42cff22d547a6d99c6685c4f9c  .gitattributes
