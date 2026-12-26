# Brain-Inspired AGI Research Roadmap

## 1. North-star objective

The long-term objective is to research and build a **brain-inspired, multimodal, continually learning autonomous system** that approaches general intelligence and can be evaluated against explicit, independently reproducible AGI-oriented criteria.

The project is not claiming that the current prototype is an AGI, a complete brain simulation, or a biologically faithful model. Brain-inspired architecture is the research approach; demonstrated general capabilities are the outcome that must be measured.

The system should ultimately be able to:

- Perceive and temporally integrate text, images, video, screen state, camera input, speech, and environmental audio.
- Form and update internal representations of objects, events, people, tasks, and the surrounding environment.
- Learn from instruction, observation, feedback, and interaction while retaining useful previous knowledge.
- Reason, plan, predict outcomes, use tools, and carry out bounded multi-step tasks.
- Transfer learning to unfamiliar tasks and domains rather than relying only on memorized benchmark patterns.
- Detect uncertainty, recognize failure, recover safely, and explain relevant evidence for its decisions.

There is no universally accepted single AGI test. The project will therefore maintain a transparent evaluation suite rather than declaring AGI from one benchmark or one capability.

## 2. Design principles

1. **Evidence before biological claims.** Distinguish measured biological facts, model assumptions, engineering approximations, and unvalidated hypotheses.
2. **Structure is not function.** A connectome does not by itself specify membrane dynamics, synaptic efficacy, neurotransmitters, plasticity, or learned computation.
3. **Modalities must be grounded and synchronized.** Screen, camera, microphone, system/loopback audio, and text require source metadata, timestamps, sampling details, and missing-input handling.
4. **Learning must be measurable.** Every learning mechanism needs a defined objective, feedback signal, train/validation split, baseline, ablation, and retention/transfer test.
5. **Keep species and scales separate.** Human, mouse, micro-, meso-, and macro-scale evidence must not be silently merged.
6. **Hybrid components are allowed, but disclosed.** Pretrained encoders or external language models may be used as baselines or temporary adapters; their contribution must not be attributed to the brain-inspired core.
7. **Safe agency by construction.** Tool actions use explicit capabilities, scoped permissions, dry-run defaults, confirmation for consequential actions, audit logs, and stop controls.
8. **Reproducibility.** Record dataset versions, licenses, checksums, preprocessing, model configuration, random seeds, hardware, and evaluation results.

## Cross-platform hardware support

Windows with NVIDIA GPUs and macOS on Apple Silicon are first-class development
targets. Linux CPU remains the CI/reference environment.

| Environment | Preferred backend | Required fallback |
|---|---|---|
| Windows x86-64 + NVIDIA GPU | PyTorch CUDA | PyTorch CPU |
| macOS ARM64 + Apple Silicon | PyTorch MPS | PyTorch CPU |
| Linux x86-64 CI/reference | CUDA only on provisioned GPU runners | PyTorch CPU |

Requirements:
- Keep model, tensor, data, and evaluation APIs backend-neutral.
- Centralize device selection (CUDA → MPS → CPU) and validate explicit overrides.
- Provide tested CPU fallback paths for operations unsupported on CUDA or MPS.
- Use pathlib and platform-neutral process/path handling; isolate OS-specific screen,
  camera, microphone, and system/loopback-audio capture behind common interfaces.
- Save portable state-dict checkpoints with explicit `map_location`.
- Record OS, architecture, Python, PyTorch, backend/device, precision, and deterministic
  settings in experiment reports.
- Compare numerical outputs with declared tolerances, not bitwise equality across
  different accelerator kernels.

Validation:
- Run compile and regression tests on Linux, Windows, and Apple Silicon macOS.
- Run CUDA/MPS smoke tests only when matching hardware is available.
- Keep CPU tests mandatory on every CI platform.

## 3. Current repository baseline

The repository already contains research prototypes for several pieces. Their existence must not be confused with validated capability. See the dated [current evidence and region integration plan](CURRENT_EVIDENCE_AND_INTEGRATION.md) for measured results, unresolved gaps, and the latest ordering. The roadmap phase labels are not completion percentages.

| Area | Current repository evidence | Current limitation |
|---|---|---|
| Connectome data | H01 C3 ingestion, quality, spatial, visualization, topology pipeline; neuroscience data registry | H01 C3 is a small human cortical sample, not a whole-brain connectome; structure alone does not provide neural activity |
| Brain-inspired core | Hemispheric expert routing, connectome-shaped masks/routing; explicit `synthetic_demo` inputs or provenance-verified empirical files, astrocyte-like context buffer, neuromodulator outputs | Default config requests empirical mode and refuses missing/unverified inputs. Legacy synthetic examples are not measured matrices; the actual H01 pipeline has not been validated as the live agent core's connectivity prior. Architectural analogies are not proof of biological equivalence or cognitive function |
| Memory | Hippocampal fast-weight memory prototype | Needs explicit episodic/semantic representations, retrieval tests, persistence and interference/retention evaluation |
| World model | Latent transition and value-scoring MLP | Requires task-grounded training data and calibrated prediction/decision evaluation; currently not validated planning |
| Perception | Screen, camera, microphone and system-audio capture foundations; timestamp-aware sensor windows; self-supervised vision and raw-audio encoder baselines | Encoder architectures and training scripts exist, but trained checkpoints and held-out sensory competence are not yet established; audio/vision latent spaces are not yet aligned |
| Language | Byte-level input/output and LLM distillation utility | Not yet evidence of robust language understanding, grounded semantics, or general language competence |
| Action | Action executor with dry-run/inert action descriptions | No general-purpose, safely permissioned desktop control loop is established |
| Learning/evolution | Feedback-gated consolidation and heuristic strategy/evolution modules | Must distinguish genuine learning from parameter mutation; require external/task feedback and retention/transfer tests |

## 4. Research and engineering phases

### Phase 0 — Evaluation and reproducibility foundation

**Goal:** Make every subsequent claim testable.

Deliverables:
- A versioned experiment manifest covering data provenance, model configuration, seeds, compute, and results.
- A common task/evaluation API for perception, prediction, memory, language, planning, and action.
- Unit, integration, regression, and deterministic replay tests.
- Baseline comparisons: simple supervised models, standard multimodal models, and relevant non-neural/algorithmic baselines.
- Ablation switches for connectome priors, recurrent dynamics, memory, plasticity, modality fusion, and agent planning.

Exit criteria:
- Every reported result can be reproduced from a documented command/configuration.
- No prototype component is described as learned or biologically validated without corresponding evidence.

### Phase 1 — Empirical neural data and provenance

**Goal:** Acquire suitable data for calibrating neural models, not merely expand the catalog.

Priorities:
1. Select a bounded, versioned Allen Cell Types subset with morphology and electrophysiology.
2. Select one exact DANDI dataset/version with time-resolved recordings, stimulus metadata, and reusable terms.
3. Select a specific MICrONS release for mouse structure/function comparison, kept separate from human data.
4. Select NeuroMorpho reconstructions with strong cell-type, region, and publication metadata.
5. Use Allen Human Brain Atlas and HCP as contextual molecular or macro-network evidence, not as substitutes for cellular recordings.

Deliverables:
- Dataset-specific manifests, license review, checksums, schema adapters, unit normalization, quality reports, and train/validation/test splits.
- Explicit species, region, preparation, age, protocol, and modality metadata.
- A traceable mapping from each simulator parameter to its empirical source or stated prior.

Exit criteria:
- At least one selected dataset can be ingested deterministically and used in a held-out validation experiment.

### Phase 2 — Neuron and synapse dynamics engine

**Goal:** Move from static graph structure to time-evolving neural activity.

Progressive model ladder:
1. Leaky integrate-and-fire (LIF) for scalable baseline dynamics.
2. Adaptive exponential integrate-and-fire (AdEx) or another validated conductance-based approximation where data justify it.
3. Synaptic conductance, excitatory/inhibitory effects, transmission delays, refractory periods, and cell-specific parameters.
4. More detailed Hodgkin–Huxley-style models only for bounded experiments where the extra biological detail is useful and computationally justified.

Deliverables:
- A simulator interface separating morphology, cell parameters, synapses, external stimuli, and recording outputs.
- Sparse/event-driven execution where appropriate.
- Parameter fitting against electrophysiology and held-out spike/activity traces.
- Numerical stability, time-step convergence, and performance tests.

Exit criteria:
- Reproduce selected held-out electrophysiological response features within predeclared tolerances.
- Report parameter uncertainty and model mismatch rather than hiding them.

### Phase 3 — Synaptic plasticity, learning, and memory

**Goal:** Demonstrate learning from experience, including biologically motivated local learning that does not depend on end-to-end backpropagation.

Deliverables:
- Region-specific anatomical circuit and projection contracts with explicit provenance for hippocampal encoding/replay, cortical hierarchical learning, thalamic/basal-ganglia routing and prefrontal control; validate each before cross-region integration.
- Explicit Hebbian and STDP experiments, with LTP/LTD where supported by the chosen model/data.
- Eligibility traces and three-factor learning rules that combine pre/post synaptic activity with delayed modulatory or reward signals.
- Homeostatic plasticity, inhibitory/excitatory balance controls, and stability constraints.
- Reward-modulated plasticity experiments, clearly separated from unsupervised/local learning.
- Predictive-coding and recurrent/local credit-assignment experiments, compared with gradient-based alternatives.
- Episodic, semantic, and procedural memory interfaces with persistence and retrieval.
- Consolidation experiments that measure retention, interference, forgetting, and transfer.

Backpropagation remains an allowed engineering baseline and may be useful for encoder warm-starts or comparison. It must not be assumed to be the final or mandatory learning mechanism. Biological plausibility is not established merely by removing gradients; every local rule must demonstrate a valid learning signal and measurable capability.

Exit criteria:
- Local-learning methods improve held-out task performance over fixed-weight baselines and are compared fairly with backpropagation baselines.
- Delayed reward can assign credit to causally relevant earlier activity in controlled tasks.
- New learning does not cause unacceptable regression on previously learned tasks, measured by a continual-learning matrix.
- Results report sample efficiency, stability, compute/energy cost, and transfer, not only training loss.

### Phase 4 — Real multimodal perception

**Goal:** Convert raw environment streams into grounded, time-aligned observations.

Input channels:
- PC screen capture and selected application/window capture.
- Camera frames or video streams.
- Microphone input.
- PC system/loopback audio, distinct from microphone input.
- Text, keyboard events, and other explicitly permissioned context.

Deliverables:
- Capture adapters with explicit permissions, device selection, timestamps, frame/sample rates, buffering, and loss reporting.
- Trained or pretrained vision and audio encoders as measurable baselines; later experiments may replace or augment them with learned internal sensory representations.
- Speech recognition, speaker/event detection, scene/object recognition, and temporal event segmentation where needed.
- Cross-modal alignment so a sound, spoken phrase, screen event, and camera observation can be associated with the same time interval.
- Privacy controls, local processing options, and clear recording indicators.

Exit criteria:
- Held-out recognition and temporal alignment tests pass for each modality.
- The system can report missing, ambiguous, or low-confidence observations instead of fabricating input.

### Phase 5 — Multimodal integration and predictive world model

**Goal:** Build a persistent, action-conditioned internal model of the environment.

Deliverables:
- Shared representations with modality-specific encoders and explicit temporal alignment.
- Attention/selection mechanisms tested against distractors and competing sensory streams.
- Predictive objectives for next observation, event continuation, and action-conditioned state transitions.
- Object/event permanence and state tracking across occlusion, camera changes, and interruptions.
- Uncertainty estimates and out-of-distribution detection.

Exit criteria:
- Predict future observations and state changes better than non-temporal and unimodal baselines.
- Transfer representations across tasks and modalities in held-out settings.

### Phase 6 — Grounded language and abstract reasoning

**Goal:** Connect language to perception, memory, and action.

Deliverables:
- A tokenizer and language objective appropriate to the selected architecture.
- Grounded word/concept representations linked to sensory events and memory.
- Instruction following, explanation, question answering, compositional reasoning, and tool-result interpretation.
- Distinguish learned internal capability from outputs delegated to an external LLM.
- Evaluate factuality, calibration, compositional generalization, and robustness.

Exit criteria:
- Performance is measured on held-out compositions and grounded tasks, not only training-like text prompts.

### Phase 7 — Agentic planning and safe action

**Goal:** Let the system pursue bounded goals through observation, planning, action, and feedback.

Deliverables:
- Goal representation, task decomposition, planning, progress tracking, and recovery.
- Action-conditioned prediction and comparison of predicted vs. observed outcomes.
- Explicit tool registry with typed schemas, least-privilege permissions, and audit logs.
- Desktop control for approved screen, mouse, keyboard, and application operations.
- Confirmation gates for purchases, messages, deletion, account/security changes, and other consequential actions.
- Dry-run mode, cancellation, rate limits, and a hard stop mechanism.

Exit criteria:
- Complete unseen multi-step tasks in a controlled sandbox with measured success, recovery, efficiency, and safety.
- Never treat arbitrary model-generated code as trusted executable action.

### Phase 8 — Generality and AGI-oriented evaluation

**Goal:** Test whether capabilities generalize across domains and unfamiliar situations.

Evaluation dimensions:
- Breadth: performance across diverse cognitive and practical task families.
- Adaptation: learning a new task from limited instruction or experience.
- Transfer: applying knowledge across domains and modalities.
- Continual learning: retaining prior skills while acquiring new ones.
- Reasoning: multi-step, compositional, causal, and counterfactual tasks.
- Grounding: consistency between claims and observed sensory evidence.
- Agency: long-horizon task completion, monitoring, and recovery.
- Calibration: uncertainty awareness and appropriate abstention.
- Reliability and safety: robustness to ambiguity, distribution shift, adversarial inputs, and unsafe requests.

Evaluation rules:
- Pre-register task splits and success criteria where practical.
- Include hidden/held-out tasks and independent evaluators.
- Compare against strong current baselines and simpler controls.
- Report failures, confidence intervals, compute/data budgets, and human intervention.
- Do not claim AGI from a single benchmark, demo, or self-assessment.

## 5. Immediate next implementation sequence

As of 2026-12-26, baseline, empirical acquisition and calibration, heterogeneous AdEx, local learning, and exact native-kernel proofs exist; they do not satisfy all biological exit criteria. Proceed in the following order, using [current evidence and region integration plan](CURRENT_EVIDENCE_AND_INTEGRATION.md) for source-specific status:

1. Finish matched activity-aware transport checks; integrate actual topology with bounded recurrent dynamics (first source-verified signs or explicit unknowns, never infer H01 polarity from raw codes). Preserve dense/sparse parity and benchmark full simulation separately from unsigned transport.
2. Improve human held-out firing reproduction with independent, protocol-appropriate data. Keep negative results and withhold parameter promotion until thresholds pass.
3. Starting in Phase 3, require anatomical circuit and projection provenance for learning/memory: hippocampal encoding/replay, neocortical hierarchy, thalamic and basal-ganglia routing, prefrontal control. Implement and validate modules separately before cross-region learning. Maintain measured, predicted and modeled evidence boundaries.
4. Link sensory pathways to timestamped screen/camera/microphone/system-audio streams using validated encoders or source-grounded circuit representations. Compare local learning with matched reference baselines, including backpropagation.
5. Integrate memory, predictive world model, grounded language and executive control with held-out task and transfer evaluation. Only then expand permissioned agentic actions.
6. Continue validated performance optimization at each stage, separating fixed inference, learning, transport, and cognition metrics. Large-model runs use verified free cloud/web resources; GitHub CI remains bounded. No paid substitutions or weakening of integrity gates.

This sequence intentionally prioritizes measurable capability over adding more architecture names or visualizations.

## 6. Definition of progress

A feature is considered implemented only when it has:
- A clear input/output contract.
- A testable objective and reference data.
- Unit and integration tests.
- A baseline and ablation where relevant.
- A reproducible evaluation report.
- Explicit limitations and provenance.

A feature is considered biologically supported only when its mechanism and parameterization are linked to appropriate empirical evidence. A feature is considered generally intelligent only when its capability generalizes to new tasks and environments under independent evaluation.


## 7. Neural simulation backend and hardware execution strategy

The project will use a **backend-neutral Neural Runtime with specialized
simulation engines**, not a single-framework architecture. Framework selection
is a measured implementation decision and may differ by model type and hardware.

### Responsibility split

| Component | Intended responsibility | Status |
|---|---|---|
| PyTorch | High-level learning, memory, reasoning, world model, cognition, portable reference dynamics | Existing baseline; preserve |
| GeNN | NVIDIA CUDA execution for large point-neuron SNNs, sparse synaptic events, and suitable plasticity rules | Candidate; benchmark before adoption |
| Arbor | Morphology-aware multi-compartment neurons and detailed cable/electrophysiology simulation | Candidate; CPU first on Apple Silicon; CUDA/HIP only where supported |
| MLX | Apple Silicon tensor/array operations, custom neural kernels, and learning experiments | Candidate; not a dedicated SNN simulator |
| Brian 2 | Equation-first circuit prototyping, reference models, and optional code-generation experiments | Research/prototyping tool |
| NEST | Large sparse network CPU/MPI execution and future cluster-scale experiments | Future candidate |
| NEURON / CoreNEURON | Detailed biological cell models and large electrophysiology workloads | Specialized candidate |

These are not interchangeable engines. GeNN is aimed primarily at point-neuron
GPU workloads; Arbor and NEURON/CoreNEURON address morphology and multi-compartment
models; MLX is a general Apple Silicon compute framework. No framework is
assumed to be universally fastest or to support every model feature.

### Neural Runtime contract

A backend-neutral layer will own:
- Neuron model definitions and parameter validation (initially LIF and AdEx).
- Explicit neuron, synapse, and plasticity state, including serialization.
- Synaptic connectivity, delays, external stimuli, event queues, and recordings.
- Backend capability declarations (device, precision, supported dynamics,
  delays, plasticity, batching, and recording behavior).
- Deterministic experiment configuration and reproducibility metadata.
- Explicit transfer/synchronization boundaries between simulation and learning.

The existing `core/dynamics/neuron_dynamics.py` and
`core/dynamics/adaptive_dynamics.py` remain correctness/reference implementations.
Specialized engines must match their declared semantics within documented
numerical tolerances before being eligible for runtime dispatch. The first
implementation should wrap and benchmark existing code, not replace it.

### Hardware mapping

- Windows/Linux with NVIDIA: benchmark GeNN CUDA against PyTorch CUDA and CPU.
- macOS ARM64 / Apple Silicon: benchmark PyTorch MPS/CPU, MLX, and Arbor CPU
  (including ARM vectorization where available). Do not assume MLX and PyTorch
  can share device buffers without explicit conversion or synchronization.
- Linux CPU: mandatory reference and CI path.
- AMD GPU or distributed multi-node execution: future optional backends; do not
  compromise the initial Windows/NVIDIA and Apple Silicon support matrix.

### Benchmark and acceptance protocol

All candidate backends must receive equivalent:
- Model equations and parameters, connectivity, initial state, external input,
  timestep, duration, random seed, and recording configuration.
- Warm-up policy, synchronization policy, precision, and hardware disclosure.

Measure:
- Neurons/second, synaptic events/second, simulation steps/second, and wall time.
- Peak host RAM/device memory, initialization/compilation cost, and transfer cost.
- Numerical error and time-step convergence.
- Firing-rate distributions, spike timing, E/I balance, adaptation, synaptic
  currents, and STDP outcomes where applicable.
- Energy/task and latency when reliable measurement is available.

A faster backend is not accepted if it changes the scientific behavior beyond
predeclared tolerances. Report model-specific results; never generalize a single
benchmark to all neural workloads. Include failed or unsupported features in
the report.

### Staged implementation

1. Freeze current PyTorch LIF, AdEx, conductance-synapse, and plasticity behavior
   as reference fixtures and add a common benchmark schema.
2. Define the minimal Neural Runtime API and capability registry without
   introducing mandatory third-party engines.
3. Implement a GeNN proof of concept for a bounded LIF/AdEx point-neuron and
   sparse-synapse workload on NVIDIA hardware.
4. Implement an Arbor proof of concept for a bounded multi-compartment model;
   validate CPU execution on Apple Silicon and supported GPU execution only on
   matching hardware.
5. Implement an MLX custom-kernel experiment for selected tensorized dynamics
   on Apple Silicon; compare with PyTorch MPS and CPU.
6. Add Brian 2 as a model-prototyping/reference adapter if it reduces duplication.
7. Select default backends per workload only after correctness, compatibility,
   and performance results are reviewed. Keep PyTorch as the portable fallback.
8. Consider NEST/MPI, NEURON/CoreNEURON, and heterogeneous distributed
   execution only after single-node scaling and reproducible benchmarks exist.

### Exit criteria

- Linux, Windows, and macOS CPU regression suites remain green.
- Backend adapters expose equivalent contracts and explicit unsupported-feature
  errors; no silent semantic downgrade.
- Numerical and neural-dynamics comparisons pass predeclared tolerances.
- Performance reports include complete environment and workload metadata.
- Optional dependencies are isolated and lazy-loaded; base installation remains
  usable without GeNN, Arbor, MLX, Brian 2, NEST, or NEURON.
- No candidate becomes the default solely because of a vendor benchmark or
  theoretical peak throughput.


## 8. Consciousness-like architecture research track

The project now maintains a separate, theory-aware research track for functional
mechanisms associated with conscious access: recurrent processing, capacity-
limited global broadcast, temporal binding, persistent self/world state,
metacognitive monitoring, memory continuity, and action feedback. This is not a
claim that these mechanisms produce subjective experience. Each mechanism
requires competing baselines, ablations, held-out tasks, and explicit limits on
what its results can establish.

See [Consciousness-Like Architecture Research](CONSCIOUSNESS_LIKE_ARCHITECTURE.md)
for the proposed architecture, falsifiable hypotheses, metrics, and staged
implementation plan. The work is integrated with Phases 4–8 rather than treated
as a shortcut around sensory grounding, learning, or independent evaluation.


## 9. Biological learning architecture and credit assignment

### Objective

Develop learning mechanisms inspired by experimentally studied neural plasticity,
while retaining gradient-based learning as a transparent engineering baseline.
The target is not to remove backpropagation for ideological reasons; it is to
determine which capabilities can be learned through local synaptic information,
recurrent dynamics, eligibility traces, and modulatory signals, and where
gradient-based optimization remains more effective.

A biological-learning implementation must specify the information available
locally at each synapse, the source and timing of modulatory signals, the update
equation, stability constraints, and the task-level learning signal. "Local"
must not be used as a label for an algorithm that secretly depends on a global
error gradient.

### Learning pathways

1. **Hebbian / anti-Hebbian plasticity:** local co-activity-dependent updates,
   paired with normalization or homeostatic controls to prevent unbounded growth.
2. **Pair-based and triplet STDP:** spike-timing-dependent updates with explicit
   pre/post traces and declared event-order semantics.
3. **Eligibility traces:** retain a decaying record of recent synaptic activity
   so a later modulatory event can change the relevant synapses.
4. **Three-factor learning:** combine pre-synaptic activity, post-synaptic
   activity, and a third factor such as dopamine-like reward prediction error.
5. **Homeostatic plasticity:** regulate firing rates and E/I balance without
   erasing task-relevant learned structure.
6. **Predictive coding / local error learning:** test hierarchical prediction
   errors and local recurrent updates against matched gradient-based models.
7. **Developmental and structural plasticity:** only later, after stable
   synaptic learning and checkpoint/rollback behavior are demonstrated.

### Credit assignment experiments

Start with bounded tasks whose causal structure is known:
- delayed-reward temporal association;
- sequence prediction and continuation;
- cue-outcome association with distractors;
- sensory feature learning under changing input statistics;
- continual learning across sequential task distributions.

For each task compare:
- fixed-weight control;
- local Hebbian/STDP;
- eligibility-trace plus three-factor update;
- predictive/local-error learning;
- conventional backpropagation baseline;
- where feasible, a hybrid model with local recurrent learning and a gradient-trained encoder.

Keep parameter count, data exposure, compute budget, and evaluation splits as comparable as practical. Include random-label and shuffled-timing controls to detect spurious correlations.

### Required measurements

- Held-out accuracy or task reward, not training loss alone.
- Learning speed and sample efficiency.
- Delayed-credit performance as a function of reward delay.
- Retention, catastrophic interference, and forward/backward transfer.
- Firing-rate distributions, E/I balance, weight distributions, and saturation.
- Robustness to noise, missing modalities, and distribution shift.
- Wall-clock time, memory use, energy/task where measurable.
- Sensitivity to timestep, trace constants, reward scale, and random seed.

### Integration boundaries

- Keep learning rules independent from the simulator backend through explicit state/update contracts.
- Reuse the existing LIF/AdEx, conductance-synapse, sparse projection, STDP, and resumable runtime-state foundations.
- Ensure checkpoints include all traces, modulatory state, optimizer/baseline state, and pending events needed for exact or tolerance-bounded continuation.
- Do not let a local-learning module silently mutate unrelated model state.
- Preserve a no-learning evaluation mode and deterministic replay fixtures.

### Staged implementation

1. Add a generic eligibility-trace state and update API with unit tests for decay,
   event ordering, batching, and checkpoint/resume.
2. Add a three-factor reward-modulated STDP rule with explicit reward timing and
   signed prediction-error semantics.
3. Establish small controlled delayed-reward tasks and compare against fixed,
   random, and backpropagation baselines.
4. Add homeostatic constraints and measure stability over long simulations.
5. Test local predictive-coding updates in a small recurrent circuit.
6. Expand to sensory representation learning only after unimodal encoders have
   reproducible held-out baselines.
7. Evaluate hybrid learning policies and choose per-subsystem methods from
   measured results rather than enforcing one universal optimizer.

### Acceptance criteria

- Every rule has a documented local information boundary and explicit update
  equation.
- Delayed reward changes only eligible synapses and behaves correctly under
  reward-delay and shuffled-timing controls.
- Learning is reproducible across CPU and supported accelerators within
  declared numerical tolerances.
- Checkpoint/resume preserves plasticity state and produces equivalent
  subsequent updates within declared tolerances.
- Local methods are compared with backpropagation on matched tasks and budgets.
- No claim is made that a biologically inspired learning rule alone establishes
  human-like cognition or consciousness.


## 10. Biologically grounded cortical microcircuit foundation

The cortical circuit research track moves beyond a homogeneous recurrent population to
an explicit, evidence-traceable laminar cortical circuit. The first bounded
pilot is mouse primary visual cortex (V1), selected because structural and
functional connectomics and cell-level physiology/morphology resources can be
studied while keeping species and dataset provenance explicit.

The circuit specification must represent cortical area/layer, excitatory and
inhibitory population classes, projection classes, typed synaptic pathways,
transmission delays, and evidence provenance. The canonical L4 → L2/3 → L5/6
pathway is a starting hypothesis, not a universal fixed wiring diagram. Direct
thalamic input to deep layers, area-specific motifs, local inhibition,
disinhibition, and feedback must remain expressible.

Data sources must not be falsely cell-matched: MICrONS mouse V1 connectivity
and Allen Cell Types physiology/morphology can constrain compatible population
models, but separate datasets are not the same individual cells without a
verified shared identity. Human H01 remains a separate structural pathway and
does not supply missing electrophysiology or mouse V1 semantics.

The staged implementation (with partial proofs already documented in the linked circuit foundation) is: (1) typed anatomical/circuit schema and validation;
(2) deterministic small laminar circuit builder; (3) adapter to existing
backend-neutral neural runtime; (4) held-out electrophysiology and circuit
calibration; (5) homeostasis and cell-/synapse-specific plasticity. Existing
homogeneous LIF/AdEx and plasticity implementations remain reference baselines.

See [Biologically Grounded Cortical Microcircuit Foundation](BIOLOGICAL_CORTICAL_MICROCIRCUIT.md)
for the data contract, population/pathway scope, evidence policy, and acceptance
criteria. This work is a bounded research model, not a whole-brain simulation
or evidence of cognition/consciousness.
