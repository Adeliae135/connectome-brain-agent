# Biologically Grounded Cortical Microcircuit Foundation

## Purpose

This document defines the next structural milestone: move from a homogeneous recurrent neuron population to an explicit, evidence-traceable cortical circuit model.

The target is not a literal whole-brain replica. The first goal is a small cortical microcircuit whose layers, projection classes, excitatory/inhibitory populations, synaptic pathways, and cell-model parameters are represented explicitly and can be compared with empirical data.

This is an architecture and data-contract specification. It does not claim that the proposed circuit is already implemented or biologically validated.

## Why a new circuit layer is required

The current recurrent LIF runtime has a population, a directed sparse graph, conductance events, and plastic synapses. It does not encode cortical area, laminar position, projection class, interneuron subtype, thalamic input class, dendritic compartment, or the evidence behind a connection.

A homogeneous population is useful as a simulator baseline, but it cannot express the major structural distinctions that constrain cortical computation. The next step must therefore add anatomical identity and evidence provenance without breaking the existing backend-neutral runtime.

## First pilot: mouse primary visual cortex

Use a bounded mouse primary visual cortex (V1) microcircuit as the first end-to-end structural pilot.

Rationale:
- MICrONS provides a large mouse visual-cortex connectomics resource with structural and functional observations.
- Allen Cell Types provides mouse cortical cell electrophysiology and morphology, including visual-cortex specimens.
- A bounded sensory circuit permits controlled stimulus-response and layer-specific tests before attempting larger-scale human integration.

Species boundary:
- This pilot is a mouse model. It must remain explicitly separate from human H01 and human Allen records.
- Cell physiology/morphology from Allen and connectivity from MICrONS are different datasets. Unless a verified shared cell identifier exists, they may constrain compatible population-level priors but must not be joined as if they describe the same individual cells.
- H01 C3 remains a separate human cortical structural dataset. It is not a substitute for mouse V1 connectivity or for electrophysiology.

The exact MICrONS release, Allen specimen subset, dataset licenses, versions, and checksums must be selected in a separate acquisition manifest before model calibration.

## Circuit representation

### 1. Anatomical identity

Every simulated cell must carry explicit, typed identity fields:

- species and strain/donor where known;
- brain region and subregion;
- cortical area;
- cortical layer (including layer 1 and layers 2/3, 4, 5, and 6);
- excitatory/inhibitory status with evidence and confidence;
- cell class and subtype, when supported;
- projection class (for example, intratelencephalic, corticothalamic, or pyramidal-tract/extratelencephalic where applicable);
- morphology/model family;
- empirical source identifiers and provenance.

Unknown values must remain unknown. Do not infer neurotransmitter identity from morphology alone, and do not infer E/I polarity from H01 integer synapse-type annotations unless a validated mapping is available.

### 2. Population classes

The first pilot should support configurable populations rather than hard-code one universal cortical cell inventory.

Candidate excitatory classes:
- L2/3 intratelencephalic pyramidal populations;
- L4 spiny stellate and/or pyramidal populations, depending on area and dataset;
- L5 intratelencephalic and extratelencephalic/pyramidal-tract populations;
- L6 corticocortical and corticothalamic populations.

Candidate inhibitory classes:
- PVALB-like fast-spiking interneurons;
- SST-like dendrite-targeting interneurons;
- VIP-like disinhibitory interneurons;
- additional LAMP5/NDNF and other classes only when the selected dataset supports them.

These are modeling categories, not a claim that marker names uniquely determine function or that every cortical area has identical proportions and connectivity. Subtype granularity must be driven by evidence and can be coarsened when data are insufficient.

### 3. Laminar and long-range pathways

The circuit schema must represent, rather than assume away, pathways such as:

- thalamocortical input to L4 and other empirically supported target layers;
- L4 to L2/3 feedforward excitation;
- L2/3 to L5/6 and inter-area corticocortical projections;
- L5 output pathways to subcortical targets and other cortical areas;
- L6 corticothalamic feedback;
- local recurrent excitation and inhibition within each represented layer;
- interlaminar inhibitory and disinhibitory pathways.

The familiar L4 → L2/3 → L5/6 motif is a useful starting hypothesis, not a universal fixed wiring diagram. Direct thalamic input to deep layers, area-specific exceptions, feedback pathways, and cell-type-specific motifs must remain representable.

### 4. Typed connectivity

A connection record must distinguish:
- pre- and postsynaptic population/cell identities;
- source and target region/layer;
- synapse count or connection probability, kept distinct from synaptic efficacy;
- synapse location/compartment when known;
- transmission delay and uncertainty;
- neurotransmitter/receptor class only when evidenced;
- structural versus functional evidence;
- species, dataset release, source record, and preprocessing provenance;
- confidence/quality flags and missing fields.

Connectivity priors must not be silently converted into measured synaptic weights. Structural edge existence, connection probability, synaptic strength, and functional influence are separate quantities.

## Neuron and synapse model ladder

1. Keep LIF as a scalable reference and smoke-test model.
2. Add cell-class-specific parameters only when they are traceable to electrophysiology or an explicitly declared prior.
3. Calibrate AdEx or other point-neuron models against held-out current-clamp responses.
4. Add dendritic compartments for experiments where morphology and data justify them; use Arbor/NEURON candidates for detailed cable models rather than pretending a single-compartment LIF cell captures dendritic computation.
5. Keep receptor-specific conductances, short-term plasticity, and neuromodulatory mechanisms as separately testable extensions.

The simulator should allow different model fidelity per cell class. A circuit can mix point-neuron and detailed-cell models only through explicit interfaces and measured approximation boundaries.

## Data integration and evidence policy

For every parameter or edge, record one evidence class:

- **measured:** directly present in the selected dataset;
- **derived:** computed from measured records by a documented transformation;
- **population prior:** inferred from a separate compatible dataset, not cell-matched;
- **model assumption:** selected to make an experiment executable;
- **unknown:** not available.

Do not collapse these categories into one confidence-free number.

Data selection sequence:
1. Select one versioned MICrONS mouse V1 structural/functional release and document its region, modalities, identifiers, access method, and license.
2. Select a bounded Allen mouse V1 cell subset with electrophysiology and morphology; preserve specimen IDs and protocol metadata.
3. Confirm whether cell classes and laminar annotations can be mapped consistently between the chosen sources. If not, keep the datasets as separate constraints.
4. Define a separate human H01 pathway only after validating the C3 annotations, cortical region, cell identities, and synapse semantics relevant to the intended model.
5. Never merge human and mouse cells into one simulated population.

## Implementation sequence

### M1 — Schema and validation
- Add immutable typed records for brain region, cortical layer, cell population, cell identity, connection evidence, and circuit specification.
- Validate species/region compatibility, unique identifiers, layer labels, edge endpoints, and evidence provenance.
- Support explicit unknown/uncertain values.
- Serialize the specification portably and deterministically.

### M2 — Small laminar circuit builder
- Build a small configurable V1 circuit from a declared specification.
- Generate only population sizes and edges explicitly requested by the specification.
- Keep synthetic topology fixtures clearly marked synthetic.
- Do not claim that a generated circuit is an empirical connectome.

### M3 — Runtime adapter
- Map circuit populations to existing neural runtime requests without losing cell-class identity.
- Preserve separate excitatory/inhibitory conductances, event delays, and per-population neuron parameters.
- Keep the existing homogeneous LIF and Pair-STDP/Three-Factor runtimes unchanged as reference baselines.

### M4 — Calibration and validation
- Fit selected cell-model parameters on training recordings and report held-out electrophysiology performance.
- Compare laminar response timing, firing-rate distributions, E/I balance, and stimulus response with empirical observations.
- Run ablations for laminar pathways, inhibitory subclasses, recurrent excitation, and feedback.
- Report uncertainty and model mismatch.

### M5 — Plasticity and homeostasis
- Add homeostatic regulation and cell-/synapse-class-specific plasticity only after the structural circuit is stable.
- Evaluate firing-rate stability, weight saturation, E/I balance, delayed credit assignment, retention, and task performance together.
- Never tune homeostasis solely to achieve a desired firing-rate ratio.

## Acceptance criteria

- No simulated cell or connection loses species, region, layer, or provenance when those fields are available.
- Unknown biological attributes remain unknown rather than being fabricated.
- Synthetic fixtures and empirical-derived circuit specifications are distinguishable in code and reports.
- A small laminar circuit can be built deterministically from a versioned specification.
- The same specification can be mapped to CPU and supported accelerator backends without changing its biological semantics.
- Tests cover malformed identities, incompatible species, invalid layer references, missing provenance, duplicate IDs, and unsupported connection attributes.
- Calibration uses held-out data and reports uncertainty, not only training fit.
- Existing LIF, AdEx, sparse connectivity, STDP, and checkpoint behavior remains regression-tested.

## Scientific limits

A laminar graph is not by itself a functioning cortical model. Real cortical computation depends on cell diversity, dendritic integration, synaptic dynamics, state-dependent modulation, activity, learning, and interactions with other brain systems.

A mouse V1 pilot is a bounded experimental system, not a human brain model. Successful circuit tests would establish only the validated properties measured in those experiments.

## Selected references and data resources

- Allen Institute, Cell Types Database overview: https://celltypes.brain-map.org/
- Allen Institute, Cell Types Database documentation: https://brain-map.org/support/documentation
- Allen Institute, Cell Types Database API: https://brain-map.org/support/documentation/cell-types-database-api
- H01 human cortex release and data caveats: https://h01-release.storage.googleapis.com/landing.html
- MICrONS Explorer: https://www.microns-explorer.org/
- Harris et al., *The organization of the cortical microcircuit*: https://pmc.ncbi.nlm.nih.gov/articles/PMC6342189/
- Review of cortical laminar pathways and exceptions: https://pmc.ncbi.nlm.nih.gov/articles/PMC6402587/

# M1 implementation status: anatomical circuit schema

The first implementation milestone is available in `core/anatomy/biological_circuit.py`.

It adds immutable, backend-neutral records for species, brain regions, cortical
layers, cell populations, connection evidence, circuit connections, and a
versioned circuit specification. Validation covers identifiers, region
hierarchies, species boundaries, connection endpoints, evidence provenance,
and numeric connection metadata. Deterministic JSON serialization and a
SHA-256 fingerprint support reproducible specifications and compatibility
checks.

This is a data model and validation layer, not a circuit simulator or an
empirical V1 reconstruction. Unknown biological attributes remain unknown.
The next milestone is a deterministic builder that consumes an explicit
specification and distinguishes synthetic topology from empirical edges.

## Heterogeneous AdEx reference execution

Independent Allen Sst transfer and passive ablation results show why matching a cell-line or laminar label is insufficient to justify identical neuron parameters. See [replication and independent transfer evidence](ALLEN_INDEPENDENT_VISp_REPLICATION_RESULTS.md). The `HeterogeneousAdExConfiguration` and `HeterogeneousAdExNeuron` in `core/dynamics/heterogeneous_adex.py` provide ordered neuron identity and per-neuron fixed AdEx model parameters, vectorized over [batch, neuron] with the same explicit Euler and spike/reset substep contract as the scalar-parameter reference. The fingerprint includes ordered identities, parameters, timestep and substeps. Parameter vectors are materialized once per active device/dtype pair and never learned by this component.

This is an explicit synthetic/reference execution capability; it does not promote Allen candidate parameters, estimate a cell-class distribution, attach unvalidated values to MICrONS/H01 neurons, or replace the connected population runtime. The next runtime integration must bind ordered identities to checkpoint state and verify numerical parity across heterogeneous connected circuits before enabling empirical profiles.

An illustrative local CPU comparison (PyTorch 2.16.0+cpu, one torch thread, float32, 32 synthetic neurons, one batch, 300 steps at 0.2 ms, one substep, constant 350 pA; C=100+5i pF, gL=5+0.2i nS) matched all spike traces against 32 scalar runs. After one warmup, median of three wall times was 0.0164 s vectorized versus 0.6684 s separate scalar runs (~40.7×). This is a small-loop engineering check, not a benchmark against the existing homogeneous batched runtime, a connected-network speedup, a GPU result, or a biological validation. Hardware identity and repeatability are not established; benchmark separately on target NVIDIA and Apple Silicon machines.

### Ordered heterogeneous checkpoints

`core/dynamics/heterogeneous_adex_runtime_state.py` adds a separate, versioned portable state section for heterogeneous AdEx. It records the logical step, ordered neuron IDs, parameter/timestep/substep fingerprint and [batch, neuron] voltage/adaptation tensors. Export and restore detach and copy the tensors; default restoration preserves dtype unless an explicit floating-point conversion is requested. A changed parameter, neuron ID/order, timestep, substeps, malformed state or mismatched enclosing logical step is rejected. The chunk API emits a new checkpoint and verifies the input checkpoint before resuming. Synthetic CPU tests demonstrate exact one-shot versus disk checkpoint/resumed trajectories and no aliasing; old homogeneous AdEx state format remains unchanged. Connected heterogeneous cortical circuit and synaptic checkpoint integration remains the next separate milestone.

### Connected heterogeneous reference circuit

`core/dynamics/heterogeneous_adex_circuit.py` composes the ordered heterogeneous AdEx model, sparse event projector and existing excitatory/inhibitory conductance kernel. Every edge has an explicit positive integer delay in outer integration steps (no implicit rounding of empirical milliseconds); a spike at step t arrives at t+delay. Conductance current uses the pre-step voltage and is held through numerical substeps. The initial implementation uses fixed non-negative edge weights and bounded dense delay-ring buffers; it is not the production sparse-delay backend or a replacement for the existing recurrent LIF/STDP runtime. It supports float32/float64 where supported by the execution device.

The versioned checkpoint stores voltage and adaptation, separate excitatory/inhibitory conductances, pending delayed events and logical time. The fingerprint binds neuron identities and parameters, edge order, topology, polarity, fixed weights, delays, conductance settings, timestep, substeps and dtype. Synthetic tests verify arrival timing and polarity, independent batch behavior, empty-graph parity, disk-backed exact continuation across in-flight events, rejection of changed configuration and malformed state, and bounded allocation. Plasticity, empirical delays and physiological parameter assignment remain separate validation milestones; no candidate fitted parameters are promoted.

### Explicit sampled-circuit binding to AdEx

`core/anatomy/biological_adex_adapter.py` connects the existing biological population
compiler to the heterogeneous fixed-weight reference. Each referenced
population must have an explicitly ordered tuple of engineering neuron
identities, electrical parameters and same-species (or unknown-species)
model-assumption evidence. The adapter derives graph column order from the
compiler's canonical population offsets, preserves edge evidence and topology
kind, and rejects duplicate/missing identities, unsupported evidence or
mismatched species. Declared source delays must be positive and exact integer
multiples of the outer timestep as decimal values; no implicit rounding or
minimum-delay substitution is performed. A provenance digest binds the source
specification, sampling seed, ordered assignments, parameter assumptions and
delay policy into the runtime checkpoint fingerprint. Unbound circuit
fingerprints remain unchanged. This is a sampled engineering circuit, not a
reconstruction of measured cells or a biological validation. Allen fitted
candidates are not automatically promoted; empirical mapping and held-out
physiological validation remain explicit separate milestones.

### Delayed, opt-in local learning

The reference circuit now supports an optional `PairSTDPParameters` setting
(`plasticity_parameters`, default absent). No backpropagation or optimizer is
involved. The rule in `core/plasticity/delayed_pair_stdp.py` uses an edge's arrival time,
not merely its presynaptic emission time: presynaptic arrival traces are per
edge, postsynaptic traces are per neuron, and the spike-history ring retains
activity for all explicit delays. Earlier arrival plus current postsynaptic
spike potentiates; earlier postsynaptic spike plus current arrival depresses.
Simultaneous events use only prior traces, matching the existing pair-STDP
convention. The conductance already scheduled at emission is not rewritten by
later weight changes. Only excitatory conductance weights are learned using
bounded additive pair STDP; inhibitory weights remain unchanged, and initial
excitatory weights outside the declared bounds are rejected rather than
silently clipped. The default fixed-weight circuit and its prior fingerprint
format are unchanged.

An enabled circuit fingerprint binds the rule and parameters. Checkpoints
retain per-edge arrival traces, post traces, current learned weights and the
boolean delayed spike-history ring in addition to neuron, conductance, and
pending-event state. Bounds, dtypes, shapes, finite values, unchanged
inhibitory weights and impossible future history are validated before
restoration; dynamic state never alters the original anatomical graph.
Synthetic tests distinguish two differently delayed edges from the same source,
verify potentiation/depression and simultaneous-event convention, check
emission-time transmission weights, confirm fixed-weight parity with zero
learning, and demonstrate exact disk-backed continuation and isolation between
batches. This is an engineering reference of local plasticity, not evidence of
biological fitting or task learning. Independent task-feedback, retention and
sample-efficiency comparisons remain necessary before claiming cognitive gain.

### Held-out synthetic cue-association check

`python -m evaluation.arrival_stdp_associative_learning --output association.json`
evaluates a deliberately small three-neuron, two-synapse circuit. The fixed
protocol has four training blocks of 320 outer steps (0.5 ms), matched counts
of brief pulses for two cue cells and an explicit teacher pulse to the response
cell, with one cue temporally paired. Three conditions share the initial
0.5 nS weights: zero-learning training control, arrival-STDP with cue A paired,
and arrival-STDP with cue B paired instead. Learning is disabled in evaluation;
only the final weights are transferred to a fresh circuit with reset dynamics.
Six-pulse test patterns (32 balanced trials, seed 20261223, matched timings for
each cue) use held-out jitter and amplitudes, with no teacher input. A target
spike in the predeclared [5,70) outer-step readout window is the positive
response. Acceptance requires >=75% accuracy, >=25 percentage-point gain over
fixed weights, and a reversed-pairing control preferring cue B.

Initial local 2026-12-23 CPU results (PyTorch 2.16.0+cpu):

| Training condition | Final A/B weights (nS) | TP/TN/FP/FN on A-positive test | Accuracy |
|---|---|---|---:|
| Fixed weights | 0.5 / 0.5 | 0 / 16 / 0 / 16 | 50% |
| Pair A | 8.0 / 0.15387 | 16 / 16 / 0 / 0 | 100% |
| Pair B | 0.15387 / 8.0 | 0 / 0 / 16 / 16 | 0% (reversed preference) |

The fixed protocol passed; the learned preferred edge reached its declared
upper bound, so this only demonstrates retained cue selectivity under the
chosen synthetic stimulus and learning constants. It does not establish
parameter optimality, long-term biological retention, robust generalization,
task-level credit assignment, or cognitive capability. Evaluation deliberately
resets dynamic state and transfers the trained weights only, with no
post-training teacher or test-time updates. No existing model was changed.

### Arrival-timed reward modulation of heterogeneous AdEx circuits

The heterogeneous reference circuit accepts the existing
`ThreeFactorSTDPParameters` in its opt-in `plasticity_parameters` field.
Unlike immediate pair-STDP, each excitatory edge accumulates a signed
eligibility from its own delayed arrival trace and target's post-spike
trace. For an outer step t, the local pair increment uses decayed prior
traces (simultaneous events do not pair); eligibility is then
`e[t] = exp(-dt/tau_eligibility) * e[t-1] + pair_delta[t]`.
The caller must supply a finite, signed `modulator[time,batch]` aligned to
the chunk's logical steps, with the graph dtype/device. The same-step
update is `w[t+1] = clip(w[t] + learning_rate * modulator[t] * e[t])`.
A zero signal freezes weights while eligibility continues to evolve;
reward does not erase eligibility. Positive reward reinforces signed
eligibility and negative reward reverses that change. Inhibitory weights
and their eligibility remain fixed and zero, respectively. In-flight
events retain their emission weights; updates affect future emissions.
No reward inference, automatic scheduling, gradient training or empirical
parameter promotion is implied.

The circuit checkpoint binds a distinct learning-rule fingerprint and
includes per-edge eligibility alongside arrival/post traces, learned
weights, spike history and pending conductance events. Fixed and pair
checkpoint formats and fingerprints remain unchanged. Missing or invalid
eligibility, wrong rule, and a modulator supplied to a nonreward circuit
are errors. The prepared fixed-weight optimization does not support this
mode. Delayed reward is a controlled engineering contract; actual
reward-learning and timing-control efficacy require a separate held-out
experiment.

#### Controlled signed delayed-reward association

`python -m evaluation.delayed_reward_associative_learning --output report.json`
runs a three-neuron synthetic task independent of biological parameter
fitting. Both cue neurons receive identical pulse counts and identical
paired teacher stimulation; reward alone distinguishes them. Four
counterbalanced cue pairs have a positive reward for cue A and negative
for cue B, with the same sign counts and stimulation across the three
reward-delay conditions (4, 20, 60 ms from the final teacher stimulus).
The reversal condition swaps both reward signs; the zero-reward condition
keeps identical stimulation. Weight updates use the explicit eligibility
rule above (8 ms synthetic eligibility constant). All learned weights
are frozen and transferred to reset circuits before 32 balanced held-out
jitter/amplitude-varied trials (seed 20261224, no teacher or reward).

Dot cloud CPU reference result (2026-12-23, PyTorch 2.16.0+cpu, two threads):

| Condition | Cue A weight (nS) | Cue B weight (nS) | A-positive accuracy |
|---|---:|---:|---:|
| Zero reward | 0.5000 | 0.5000 | 50% |
| 4 ms delay | 5.4006 | 0.0000134 | 100% |
| 20 ms delay | 1.1632 | 0.00000181 | 50% |
| 60 ms delay | 0.5045 | 0.4955 | 50% |
| Reversed 4 ms | 0 | 5.4006 | 0% |

All conditions emitted 12 spikes per cue neuron and 24 response spikes
during training. The predeclared engineering acceptance passed: at least
75% accuracy and 25 percentage-point gain over zero reward, reversal
of cue preference, monotonically diminished learned weight preference
with increasing delay, and no long-delay accuracy gain with a weight
preference below 0.1 nS. The 20 ms delay changed weights despite not
reaching the response threshold. Near-zero weights indicate lower-bound
saturation in the short/medium-delay conditions and should not be mistaken
for calibrated biological synapses. The measured reward-delay dependence
applies only to this assumed time constant and task, not biological reward
windows. No autonomous policy, matched backpropagation baseline,
retention-duration result, or general cognitive competence follows.

#### Sequential retention and conflicting labels

`python -m evaluation.sequential_reward_retention --output report.json`
extends the synthetic reward protocol to four cue edges sharing one
response neuron. All conditions first learn A-positive/B-negative using
the previous reward parameters, then continue the same runtime state
through 200 ms of zero-input, zero-reward simulation. The second phase
is duration-matched (800 ms): no input/reward, old cue/teacher exposure
without reward, new C-positive/D-negative association on disjoint edges,
or reversed reward for the old cues. Frozen tests use the same 32
balanced held-out schedules (seed 20261225) before/after, separately
for A/B and C/D, with no teacher or reward.

Dot cloud CPU (2026-12-23, PyTorch 2.16.0+cpu, two threads):

| Phase/condition | Old task accuracy | Disjoint task accuracy | Old backward transfer |
|---|---:|---:|---:|
| After first task | 100% | 50% | n/a |
| Quiet second phase | 100% | 50% | 0 pp |
| Zero-reward old cue exposure | 100% | 50% | 0 pp |
| New disjoint task | 100% | 100% | 0 pp |
| Conflicting old cue rewards | 0% | 50% | -100 pp |

After the common 200 ms gap, the original weights were exactly unchanged
and old-task accuracy remained 100%. The additional quiet and
zero-reward exposure controls likewise preserved all weights exactly.
Disjoint training changed the old edges by at most 1.70e-21 nS (floating
point residual); the new edges learned 5.4006/0.0000134 nS, matching the
original association. Conflicting training instead changed the old
5.4006/0.0000134 nS weights to 0.5000/4.9007 nS and achieved 100%
reversed-label accuracy. Near-zero weights are explicitly noted despite
not exactly touching the lower bound.

All predeclared controls passed. This confirms weight retention under
the specified rule, not biological memory persistence. Disjoint edges
share a response cell but not mutable synapses; no memory capacity or
general transfer claim is established. The conflict deliberately gives
incompatible labels for identical inputs: recovering both tasks requires
context or another distinguishing input; this is not generalized
catastrophic forgetting. A future overlapping but compatible task is
needed to measure interference under genuine shared representations.

#### Compatible overlap and budget-matched rehearsal

`python -m evaluation.overlapping_reward_rehearsal --output report.json`
tests two distinct composite-cue tasks on the same four trainable input
edges. Task 1 pairs AB-positive/CD-negative, task 2 AC-positive/BD-negative.
Both admit a common solution (A alone predicts positive): a frozen
[5.5, 0, 0, 0] nS witness classified both held-out sets at 100%.
Thus forgetting need not occur because labels are incompatible.

After four old-task pairs and a common 200 ms quiet gap, the second
phase compares four new-task pairs with zero reward, four new-task pairs
with signed reward, and two old / two new pairs interleaved with signed
reward. The latter two have the same eight reward events, duration,
teacher stimulation, and total cue exposures, but rehearsal allocates
half the pairs to old data. Each task has the same held-out 32 balanced
jitter/amplitude schedules (seed 20261226) with no teacher, reward or
plasticity during testing.

Dot cloud CPU, 2026-12-23, PyTorch 2.16.0+cpu, two threads:

| Condition | Old accuracy | New accuracy | Mean |
|---|---:|---:|---:|
| Untrained | 50% | 50% | 50% |
| After old training | 100% | 50% | 75% |
| New exposure, zero reward | 100% | 50% | 75% |
| New-only reward training | 50% | 100% | 75% |
| Mixed old/new rehearsal | 100% | 50% | 75% |
| Feasible hand-set witness (not learned) | 100% | 100% | 100% |

Quiet gap and zero-reward control preserved weights exactly. New-only
training changed old-task accuracy by -50 percentage points and achieved
new-task 100%; mixed rehearsal prevented that loss but did not learn the
new task, resulting in no mean accuracy improvement. The respective
weights were [8, 0.5000, 4.9006, 0.0000134] and
[8, 5.4006, 1.2252, 0.0000134] nS; both hit the upper A bound and
nearly zero D bound. In both conditions, an irrelevant-to-that-task
feature can still be strong enough to cause false responses. This is a
genuine shared-edge interference example, not an efficacy claim for
rehearsal or sleep; the protocol checks passed, but the learned joint
solution did not match the feasible witness. Next controls should
measure normalized/competitive plasticity, longer and counterbalanced
training, and matched gradient learning prior to larger networks.

#### Optional bounded synaptic competition

An explicit circuit configuration `excitatory_budget_nS=B` opts the
arrival-timed three-factor reference learner into a per-target
excitatory input cap. This requires a zero lower weight bound and
positive finite B representable in the graph dtype. Initial weights
must satisfy the cap; they are not silently rescaled. After each
ordinary reward-gated weight update and per-edge clipping, for each
batch/target with nonzero modulation, sum its incoming excitatory
weights S and multiply those weights by min(1,B/S), treating S=0 as
a factor of one. Other targets, inhibitory weights, eligibility traces
and already emitted events are unchanged. Zero reward freezes all
weights, even at a numerically tolerated cap boundary. Checkpoint restore
validates the cap, with 16 dtype epsilon relative tolerance for
rounding, and binds the rule and budget in the configuration fingerprint.
Uncapped, fixed and immediate pair modes retain their old fingerprint
and checkpoint contract. This is a local competition constraint,
not a measured firing-rate homeostasis law.

Repeat the identical compatible-overlap protocol with
`python -m evaluation.overlapping_reward_rehearsal --excitatory-budget-ns 6 --output report.json`.
The single engineering cap 6 nS is just above the prior feasible
5.5 nS A-only witness; no empirical parameter promotion. On Dot cloud
CPU (2026-12-23, PyTorch 2.16.0+cpu, two threads), both capped and uncapped
conditions use identical input, reward, exposure, and held-out tests:

| Stage 2 | Uncapped old/new | Capped old/new |
|---|---:|---:|
| Zero reward | 100% / 50% | 100% / 50% |
| New-only | 50% / 100% | 50% / 100% |
| Mixed rehearsal | 100% / 50% | 100% / 100% |

The capped mixed weights were [4.23175, 0.63780, 1.13044, 0.0000123] nS,
sum 6 nS, without a synapse reaching the 8 nS individual maximum.
Both tasks passed the 32-trial held-out tests, versus mean 75% in the
uncapped mixed condition. New-only learning still interfered with the
old task. Competition plus external mixed rehearsal improved this
specific compatible synthetic task; this does not establish general
continual learning, autonomous replay, physiological homeostasis, or
biological fidelity. Additional training schedules, cap sensitivity,
and a matched gradient baseline remain to be tested.

#### Competition sensitivity and a static gradient baseline

Run `python -m evaluation.competitive_reward_robustness --output report.json`
to report every predeclared cap and schedule (no selection on held-out
performance). Each learner has four initial 0.5 weights and identical
episode labels/order: eight old-task episodes followed by eight mixed
episodes, two balanced old pairs and two balanced new pairs in four
orders (OONN, ONON, NONO, NNOO). Pair polarity order alternates and is
counterbalanced by schedule. Two fresh held-out seeds (20261227 and
20261228), eight balanced pairs per task per seed, generate eight
order/seed cases per condition. Caps are none, 4, 6 (prior setting) and
8 nS; no empirical fit is made.

The static gradient comparison uses four non-negative scalar feature
weights, fixed threshold 3.25 (midpoint of untrained 1 and previously
feasible 5.5), one binary-cross-entropy gradient step with rate 1 per
training reward label, and matching bounds/cap. It reads the same cue
identities and labels but not spike timing, teacher currents, or
temporal dynamics. Consequently it is a parameter/exposure-matched
supervised control, not compute-matched backpropagation through the
spiking circuit and not a replacement of any live learning path.

Dot cloud CPU, 2026-12-23, PyTorch 2.16.0+cpu, two threads:

| Cap | Local mean (min–max) | Local joint-perfect cases | Static gradient mean (min–max) | Gradient joint-perfect cases |
|---|---:|---:|---:|---:|
| None | 75% (75–75%) | 0/8 | 100% (100–100%) | 8/8 |
| 4 nS | 68.75% (50–75%) | 0/8 | 62.5% (50–75%) | 0/8 |
| 6 nS | 100% (100–100%) | 8/8 | 100% (100–100%) | 8/8 |
| 8 nS | 100% (100–100%) | 8/8 | 100% (100–100%) | 8/8 |

Means average old and new task accuracy per case, then cases equally.
Both methods fail for a too-tight cap. The previously selected 6 nS
local rule reproduced the joint learning result on every tested order
and fresh test seed; the 8 nS sensitivity condition did too. The
gradient control solved the compatible task even without a cap, so
the local-rule improvement does not establish superiority. All local
quiet-gap weights remained exactly unchanged. Four schedules and two
synthetic seeds are not independent biological replication or evidence
of general cognitive ability. Gradient control has no temporal
simulation, so these results do not justify hardware or energy claims.


## Integration with actual topology and regional learning (2026-12-26)

Keep this mouse V1 pilot and its typed circuit/learning proofs distinct from the human H01 structural graph and FlyWire induced models. The next topology-to-dynamics milestone must bind verified edges with explicit confidence and provenance; unresolved signs and weights remain unknown or declared modeling assumptions. From Phase 3 onward, extend anatomical circuit contracts to hippocampal replay, cortical hierarchical learning, thalamic/basal-ganglia gating and prefrontal control, testing region-specific functions before integration. See [current evidence and region plan](CURRENT_EVIDENCE_AND_INTEGRATION.md) for actual data, source candidates, failed qualification gates, and sensory pathways. This is a plan, not an implemented human whole-brain circuit.
