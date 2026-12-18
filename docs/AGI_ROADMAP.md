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

Windows with NVIDIA GPUs and macOS on Apple Silicon are first-class supported development targets. Linux CPU is retained as a CI/reference environment, not as the only supported platform.

### Required execution backends

| Environment | Preferred backend | Required fallback |
|---|---|---|
| Windows x86-64 + NVIDIA GPU | PyTorch CUDA | PyTorch CPU |
| macOS ARM64 + Apple Silicon | PyTorch MPS | PyTorch CPU |
| Linux x86-64 CI/reference | CUDA when an explicitly provisioned GPU runner exists | PyTorch CPU |

Implementation requirements:
- Keep core model, tensor, data, and evaluation APIs backend-neutral; do not make CUDA imports or CUDA-only kernels mandatory.
- Centralize device selection (CUDA → MPS → CPU, with explicit user override and validation) rather than scattering device assumptions across modules.
- Use PyTorch-supported operators and provide CPU fallbacks for operations unavailable or unsupported on MPS/CUDA.
- Avoid hard-coded CUDA device strings, NVIDIA-only dependencies, shell-specific path assumptions, and case-sensitive path assumptions.
- Use pathlib and platform-neutral process/path handling; test file locking, multiprocessing, audio/video capture, and optional dependencies separately on each OS.
- Save checkpoints with portable state dictionaries and metadata; load with explicit map_location. Do not require optimizer/device-specific state to be portable.
- Record OS, architecture, Python, PyTorch, accelerator backend, device name, precision mode, and deterministic settings in every experiment report.
- Treat mixed precision, deterministic kernels, and numerical equivalence as backend-specific capabilities to test, not assumptions.
- Make camera, microphone, screen capture, and system/loopback audio adapters OS-specific behind common interfaces. System audio capture must have an explicit platform adapter and documented permissions; do not assume one library works identically across Windows and macOS.

### Cross-platform validation

- Run compile and regression tests on Windows, macOS, and Linux in CI.
- Add accelerator smoke tests that run only when the matching hardware/backend is available: CUDA on NVIDIA; MPS on Apple Silicon.
- Keep CPU-only tests mandatory on all platforms so CI remains reliable without GPU hardware.
- Compare numerical outputs using declared tolerances rather than requiring bitwise equality across different GPU kernels.
- Publish a support matrix for Python/PyTorch versions and test each supported combination before changing minimum versions.

## 3. Current repository baseline

The repository already contains research prototypes for several pieces. Their existence must not be confused with validated capability.

| Area | Current repository evidence | Current limitation |
|---|---|---|
| Connectome data | H01 C3 ingestion, quality, spatial, visualization, topology pipeline; neuroscience data registry | H01 C3 is a small human cortical sample, not a whole-brain connectome; structure alone does not provide neural activity |
| Brain-inspired core | Hemispheric expert routing, connectome-shaped masks/routing loaded from `data/empirical/*` synthetic example files by default, astrocyte-like context buffer, neuromodulator outputs | The default `data/empirical/*` inputs are synthetic examples, not measured H01/HCP matrices; the real H01 ingestion pipeline is separate and has not yet been validated as the live agent core's connectivity prior. Architectural analogies are not proof of biological equivalence or cognitive function |
| Memory | Hippocampal fast-weight memory prototype | Needs explicit episodic/semantic representations, retrieval tests, persistence and interference/retention evaluation |
| World model | Latent transition and value-scoring MLP | Requires task-grounded training data and calibrated prediction/decision evaluation; currently not validated planning |
| Perception | Screen, camera and microphone capture; thalamic-style modality gate | Fixed random-feature projections are placeholders, not trained visual/audio perception; system audio/loopback capture and timestamp synchronization remain to be engineered |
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

**Goal:** Demonstrate learning from experience rather than static parameter routing.

Deliverables:
- Explicit Hebbian and STDP experiments, with LTP/LTD where supported by the chosen model/data.
- Homeostatic plasticity and stability controls.
- Reward-modulated plasticity experiments, clearly separated from unsupervised/local learning.
- Episodic, semantic, and procedural memory interfaces with persistence and retrieval.
- Consolidation experiments that measure retention, interference, forgetting, and transfer.

Exit criteria:
- Learning improves held-out task performance over fixed-weight baselines.
- New learning does not cause unacceptable regression on previously learned tasks, measured by a continual-learning matrix.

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

After the H01 topology analysis and Brain Data Registry have merged:

1. Establish a reproducible baseline/evaluation harness for the existing prototype.
2. Audit and test the current perception path. Explicitly separate microphone capture from PC system audio/loopback; add timestamps and synchronized stream records.
3. Replace random-feature placeholders in controlled experiments with real vision/audio encoders and establish unimodal baselines.
4. Select one versioned electrophysiology dataset and build the first LIF/AdEx calibration experiment.
5. Connect calibrated neural dynamics to a small, well-characterized circuit before attempting large-scale H01 simulation.
6. Add a task-feedback loop and measure memory, prediction, transfer, and retention.
7. Add and maintain Windows/NVIDIA CUDA and macOS/Apple Silicon MPS execution paths, with CPU fallbacks and cross-platform CI; hardware-specific optimization must not fork the model semantics.
8. Only then expand agentic desktop actions behind permission and safety gates.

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
