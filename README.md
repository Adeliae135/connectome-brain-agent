# Connectome Brain Agent

An experimental research project that models the structure and information-processing principles of the brain with the long-term goal of building **brain-based artificial general intelligence (AGI) with multimodal perception, continual learning, and autonomous action**.

The current code is a research prototype. It does not claim to reproduce the entire human brain or achieve AGI. Brain-inspired architecture is a research approach; general intelligence must be demonstrated through independent evaluation on new tasks and environments.

## Research objective: Brain-Inspired AGI

The long-term goal is to integrate:

- **Vision:** Understand PC screens, camera input, images, and video.
- **Hearing:** Understand microphone speech, PC system/loopback audio, and environmental sounds.
- **Language:** Understand and generate meaningful text and speech.
- **Cognition:** Attention, memory, association, reasoning, prediction, and concept formation.
- **Learning:** Learn from experience and feedback, retain knowledge, and transfer learning.
- **Agency:** Goal setting, planning, tool use, PC control, outcome verification, and recovery.
- **Generality:** Adapt to unfamiliar problems and new environments.

There is no universally accepted single AGI test. The project therefore develops evaluation for generalization, transfer, continual learning, reasoning, multimodal grounding, long-horizon autonomous tasks, uncertainty awareness, and safety.

See the [Brain-Inspired AGI Research Roadmap](docs/AGI_ROADMAP.md) for research phases and exit criteria, and the [Repository Refactoring Plan](docs/REFACTOR_PLAN.md) for architectural migration. The [Current Evidence and Integration Plan](docs/CURRENT_EVIDENCE_AND_INTEGRATION.md) records measured results, outstanding criteria, and region-specific next steps as of 2026-12-26.

## Development principles

1. Distinguish empirical biological facts, model assumptions, engineering approximations, and unverified hypotheses.
2. Do not assume that connectome structure alone explains neural activity or intelligence.
3. Preserve species, brain region, spatial resolution, measurement method, license, and provenance for every dataset.
4. Evaluate learning mechanisms with explicit objectives, feedback, baselines, ablations, and validation data.
5. External pretrained models may serve as baselines or temporary adapters; do not attribute their capabilities to the internal brain-inspired core.
6. PC, camera, microphone, system audio, and external tools require permission, logging, stop controls, and applicable confirmation procedures.

## Current implementation

The repository contains the following research prototypes:

- Hemispheric top-k expert routing and connectivity priors (default `empirical` mode requires verified files and a manifest; synthetic examples are available only through explicit `synthetic_demo` mode).
- Neuromodulator outputs, astrocyte-like context state, and hippocampal fast-weight memory.
- Latent transition models and action-candidate scoring.
- Screen, camera, and microphone capture with thalamus-like modality gating.
- Experimental memory consolidation and strategy/neurogenesis modules, gated by available feedback.
- Byte-level language input/output and LLM distillation utilities.
- Limited action-output interfaces with dry-run defaults.
- Real H01 C3 data processing, quality audits, spatial and topological analysis, soma identity cross-checks, and exact sparse graph transport.
- Recurrent LIF experiments on real FlyWire v783 connectivity at 33, 129, and 257 neurons, a PyTorch reference, and native CUDA/Metal learning kernels.
- A neuroscience data-source registry.

**Important limitations:** The legacy `perception/stream_capture.py` still contains deterministic random-feature placeholders, but it is no longer used by the default CLI or daemon. Real sensory inference is disabled until an explicitly supplied, validated encoder is configured. Vision and audio encoders still require training and independent evaluation, and microphone/system-audio capture must be validated on actual devices. The world model and action scorer have not been sufficiently trained or validated with task feedback; autonomous PC control is not complete. Neuroscientific module names do not establish biological equivalence.

## Empirical connectome pipeline

`data/microconnectome/` contains a pipeline for acquiring, auditing, and graphing publicly available H01 human cortical electron-microscopy connectivity data:

- H01 C3 Avro schema ingestion with original annotations preserved.
- SQLite-backed directed connectivity graphs and quality audits.
- Synaptic spatial density, synapse-location centroid proxies, and connectivity analysis.
- 3D spatial and integrated visualization.
- Disk-backed graph topology analysis.

H01 C3 is approximately 1 mm³ of human cortical tissue, not the whole human brain. Its raw integer synapse-type field is not a verified E/I label and must not be mapped to excitatory or inhibitory polarity. Current spatial centroids are means of observed synapse locations, not somata or true morphological centroids.

`data/empirical/` contains both measured research summaries and legacy connectivity-prior examples. The default empirical mode requires verified source files and a provenance manifest with SHA-256 checks; `synthetic_demo` is a separate generation path. The actual human H01/HCP networks are not yet integrated into the default agent. H01 acquisition, bounded ingestion, and quality analysis are documented in a separate pipeline; scientifically validated integration into the agent core remains future work.

## Brain Data Registry

`data/brain_data_registry.json` tracks neuroscience data sources by species, brain region, resolution, modality, temporal metadata, license-review status, simulator role, and integration status.

See [Brain Data Registry](docs/BRAIN_DATA_REGISTRY.md) for acquisition strategy and scientific data-management principles.

Validate and query the registry:

```bash
python -m data.brain_data_registry --validate-only
python -m data.brain_data_registry --summary
python -m data.brain_data_registry --species human --priority high
python -m data.brain_data_registry --modality electrophysiology
```

Registration does not mean a dataset has been downloaded, licensed for reuse, integrated, or used to train a model. Verify each exact release/version and its license before recording acquisition.

## Installation and execution

Default execution requires verified empirical connectome files and a manifest. Until empirical inputs are prepared, use the explicit `synthetic_demo` daemon path below for development only.

```bash
python -m pip install -r requirements.txt
python train_seed.py
python distill_from_llm.py
python main_agent.py
python chat_daemon.py --test
```

The connectome pipeline requires `fastavro` for Avro input, `scipy` for sparse matrix output, and `plotly` for visualization. See [Microconnectome pipeline](data/microconnectome/README.md) for instructions.

## Tests

```bash
python -m pip install pytest
pytest -q
```

## Scientific and technical limitations

- H01 C3 is a small human cortical sample, not a whole-brain wiring diagram.
- MICrONS is mouse data; never merge it with H01 as if both describe the same human circuit.
- HCP MRI connectivity estimates are macro-scale, not individual synapses.
- EM structure alone cannot establish membrane voltage, spikes, neurotransmitter dynamics, or functional causality.
- A byte tokenizer and small seed corpus do not establish natural-language generation quality.
- The present world model is an MLP candidate scorer without validated task-feedback learning, not an MCTS implementation.
- Sensory projections are not substitutes for pretrained SigLIP or Whisper.
- Without external reward or ground-truth feedback, reward-based self-learning, proposer training, and automatic neurogenesis are not executed.
- Generated Python code is not executed; the existing code validator is not a security sandbox.
- AGI cannot be declared from one demo or benchmark; independent held-out evaluation is required.

## Daemon runtime

The always-on process coordinator is implemented under `runtime/`. It serializes model access, owns the asynchronous input queue, maintains explicit conversation temporal state, and saves checkpoints on shutdown. `chat_daemon.py` is retained as a compatibility entry point. The daemon deliberately serializes model calls. Cortical fast-memory, glial and router state are now explicit session-owned values; independent concurrent multi-session service is not established. Peer checkpoint averaging, web-to-weight imprinting, and unsupported online training are excluded from the daemon's critical path. See [Runtime Architecture](docs/RUNTIME_ARCHITECTURE.md).

Interactive daemon:

```bash
python chat_daemon.py
python chat_daemon.py --test
python chat_daemon.py --data-mode synthetic_demo  # development only
```

## Cross-platform runtime

The runtime utilities in [docs/CROSS_PLATFORM_RUNTIME.md](docs/CROSS_PLATFORM_RUNTIME.md)
provide CUDA → Apple MPS → CPU device selection, explicit accelerator validation,
portable state-dict checkpoints, and reproducibility metadata. CI covers Linux,
Windows, and Apple Silicon macOS; accelerator smoke tests use hardware available
on the runner and do not imply that every model operator is backend-compatible.


## Neural simulation backend strategy

Neural simulation uses backend-neutral reference contracts and measured native CUDA/Metal paths for selected workloads rather than forcing every
workload through one framework. PyTorch remains the reference and high-level
learning/cognition stack; specialized engines will be introduced only after
same-workload correctness and performance benchmarks.

- **PyTorch:** high-level learning, memory, reasoning, world models, and the
  portable reference implementation.
- **GeNN:** candidate NVIDIA CUDA engine for large point-neuron spiking networks
  and sparse synaptic event propagation.
- **Arbor:** candidate for morphology-aware, multi-compartment neuron models;
  CPU support is the initial Apple Silicon path, not an assumed Metal backend.
- **MLX:** candidate Apple Silicon array/learning backend and custom-kernel
  environment; it is not itself a dedicated spiking-neuron simulator.
- **Brian 2:** equation-first circuit prototyping and model validation, with
  optional generated-code/backend experiments.
- **NEST / NEURON-CoreNEURON:** specialized candidates for future distributed
  sparse networks and detailed electrophysiology, not mandatory dependencies.

The common Neural Runtime will define model, state, synapse, stimulus, event,
recording, device-capability, and checkpoint contracts. Backend selection will
be explicit and capability-based. Optional engines will not become core install
requirements until cross-platform packaging and tests are demonstrated.

See [Neural Runtime Backend Strategy](docs/NEURAL_RUNTIME_BACKENDS.md) for the
selection matrix, benchmark protocol, and staged integration plan. Actual GPU learning and fixed-weight rates, and the separate H01 CPU graph benchmark, are indexed in [Current Evidence](docs/CURRENT_EVIDENCE_AND_INTEGRATION.md).
