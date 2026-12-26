# Neural Runtime and Simulation Backend Strategy

## 1. Decision

Use a **backend-neutral Neural Runtime** with multiple specialized execution
engines. Do not replace PyTorch wholesale and do not make every candidate a
mandatory dependency.

The runtime separates:
- High-level learning and cognition.
- Point-neuron and sparse synapse simulation.
- Morphology-aware multi-compartment simulation.
- Apple Silicon tensor/kernel execution.
- Model prototyping and scientific reference implementations.

Framework choice is per workload and hardware, based on reproducible tests. As of 2026-12-26, measured native CUDA and Metal profiles coexist with the PyTorch reference. GeNN, Arbor, MLX and other optional frameworks remain research candidates, not the only path to optimization. See [current evidence](CURRENT_EVIDENCE_AND_INTEGRATION.md) for fixed-weight versus learning rates and the separately scoped graph projection benchmark.

## 2. Framework roles

| Framework | Best-fit role | Hardware / platform notes | Decision |
|---|---|---|---|
| PyTorch | High-level learning, memory, reasoning, world model, cognition; portable reference dynamics | CUDA, MPS, CPU; existing cross-platform project foundation | Keep as core |
| GeNN | Large point-neuron SNNs, sparse event propagation, supported plasticity rules | Primarily NVIDIA CUDA for GPU acceleration; CPU path can be evaluated | First GPU SNN candidate |
| Arbor | Morphology-aware, multi-compartment neurons and cable models | CPU vectorization including ARM; CUDA and experimental HIP where supported; do not assume Apple Metal | First detailed-neuron candidate |
| MLX | Apple Silicon array/tensor compute, custom dynamics kernels, learning experiments | Apple Silicon CPU/GPU unified-memory environment | Apple-specific candidate |
| Brian 2 | Equation-first model definition, circuit prototyping, validation | Python and generated-code options; optional GeNN integration with feature constraints | Prototyping/reference |
| NEST | Large sparse networks and distributed CPU/MPI simulation | Cluster-oriented CPU scaling | Future distributed candidate |
| NEURON / CoreNEURON | Detailed electrophysiology and morphology-heavy models | CPU optimized; GPU support depends on supported build/toolchain | Specialized future candidate |

These tools solve different problems. A point-neuron SNN benchmark cannot establish
that the same engine is best for morphology-heavy models. MLX is not a dedicated
spiking-neuron simulator. Arbor and NEURON/CoreNEURON are not drop-in replacements
for arbitrary PyTorch modules.

## 3. Runtime architecture

### Core contracts

The initial API should describe:
- `NeuronModel`: model identifier, parameters, state schema, integration method.
- `SynapseModel`: connection rule, weight/state, delay, receptor/conductance type.
- `PlasticityRule`: update semantics, required traces/state, reward or feedback input.
- `NetworkSpec`: populations, sparse connectivity, projections, and topology metadata.
- `Stimulus`: time-indexed external current, conductance, or event input.
- `RecordingSpec`: spikes, membrane voltage, adaptation, conductance, and summary stats.
- `SimulationConfig`: timestep, duration, seed, precision, device, and numerical policy.
- `BackendCapabilities`: supported neuron/synapse models, delays, plasticity,
  precision, device types, batch sizes, and recording modes.
- `SimulationResult`: outputs, timing, environment metadata, and validation summary.

Keep model semantics separate from backend-specific buffers and kernels. Runtime
dispatch must be explicit and inspectable. If an engine cannot implement a
requested feature, return a clear unsupported-capability error; never silently
drop delays, plasticity, state variables, or recording channels.

### Reference implementations

Keep:
- `core/dynamics/neuron_dynamics.py` as the LIF reference.
- `core/dynamics/adaptive_dynamics.py` as the AdEx and conductance-synapse reference.

These implementations are not assumed to be the fastest. They are the
portable behavioral oracle for initial adapter tests. Any changes to reference
semantics require explicit versioning and updated fixtures.

## 4. Hardware dispatch policy

| Environment | Initial candidates | Required fallback |
|---|---|---|
| Windows/Linux + NVIDIA | PyTorch CUDA, GeNN CUDA | PyTorch CPU |
| macOS ARM64 / Apple Silicon | PyTorch MPS/CPU, MLX, Arbor CPU | PyTorch CPU |
| Linux CPU CI/reference | PyTorch CPU, Arbor CPU where installed | PyTorch CPU |

Do not claim Apple GPU acceleration for Arbor unless a supported backend is
actually available. Do not assume zero-copy tensor interoperability between
PyTorch and MLX. Measure conversion, synchronization, and host/device transfer
costs. The base package must remain functional without optional engines.

## 5. Benchmark protocol

### Controlled workload

Each comparison must use equivalent:
- Neuron equations and parameters.
- Population sizes, connectivity, synaptic weights and delays.
- Initial membrane/adaptation/synaptic state.
- External stimuli and event schedule.
- Timestep, duration, random seed, precision, and recording configuration.

Record warm-up, compilation, synchronization, and measurement boundaries.
Separate initialization/compilation from steady-state simulation. Record active fraction and graph structure, distinguish graph-only projection from a full neural step, and report inference separately from active plasticity. Large-scale tests run on verified free web/cloud resources, while GitHub CI uses bounded validation fixtures.

### Metrics

Performance:
- Neurons/second, synaptic events/second, steps/second, wall-clock latency.
- Peak host RAM and accelerator memory.
- Initialization and compilation time.
- Host/device and framework-to-framework transfer overhead.
- Energy/task where trustworthy power measurement is available.

Correctness and scientific behavior:
- Numerical error and timestep convergence.
- Spike count, firing-rate distribution, and spike-time error.
- Membrane voltage and adaptation traces.
- Excitatory/inhibitory balance and synaptic current behavior.
- STDP weight changes and plasticity outcomes.
- Determinism/reproducibility under each backend's declared guarantees.

A backend is eligible only if it passes predeclared behavior tolerances. Raw
throughput does not override scientific correctness. Report workload-specific
results and unsupported features.

## 6. Staged implementation plan (reference and candidate tracks)

1. Freeze the existing PyTorch LIF/AdEx/synapse behavior in deterministic
   reference fixtures.
2. Add a benchmark result schema containing workload, hardware, software,
   precision, correctness, performance, and provenance metadata.
3. Define minimal backend-neutral contracts and a capability registry.
4. Qualify existing native CUDA/Metal paths with matched reference state, spike and checkpoint validation; test a bounded GeNN LIF/AdEx point-neuron plus sparse-synapse proof of concept
   on NVIDIA hardware.
5. Build a bounded Arbor multi-compartment proof of concept and validate its
   CPU path on Apple Silicon.
6. Build an MLX custom-kernel experiment for selected tensorized dynamics on
   Apple Silicon; compare against PyTorch MPS and CPU.
7. Add Brian 2 only where it improves model specification or validation.
8. Choose default engines per workload after review; retain PyTorch as portable
   fallback.
9. Consider NEST/MPI, NEURON/CoreNEURON, and distributed heterogeneous execution
   after single-node scaling and benchmark reproducibility are established.

## 7. Dependency and integration policy

- Do not add all candidate packages to base `requirements.txt`.
- Use optional extras or documented environment-specific setup after a candidate
  is selected and its installation matrix is tested.
- Import optional backends lazily; missing packages must not break core imports.
- Keep CUDA-specific code isolated from Apple Silicon and CPU paths.
- Keep MLX-specific code isolated from Windows/Linux paths.
- Maintain Linux, Windows, and macOS CPU CI; add accelerator smoke tests only on
  matching hardware.
- Keep checkpoints portable at the model/state contract level, while recording
  backend-specific metadata and conversion limitations.

## 8. Non-goals and safeguards

- No claim that a framework is universally fastest.
- No claim that a simulator's biological naming establishes biological fidelity.
- No synthetic whole-brain expansion presented as measured data.
- No silent backend fallback that changes model equations.
- No mandatory distributed/cluster runtime in the initial milestone.
- No replacement of the existing correctness baseline before equivalence tests.

## 9. Initial acceptance criteria

The first backend benchmark milestone is complete when:
- LIF and AdEx reference fixtures are deterministic and documented.
- Benchmark inputs and outputs are reproducible across supported CPU platforms.
- Backend capability declarations and unsupported-feature errors are tested.
- At least one candidate adapter is evaluated against the reference on its
  intended hardware.
- Reports include both performance and neural-dynamics equivalence.
- The base project still installs and tests without optional simulation engines.
