# Repository-wide refactoring plan

This is a staged architectural migration, not a one-shot rewrite. Each stage must
leave the default branch testable on Linux, Windows, and Apple Silicon macOS.

## Design invariants

1. A biological measurement, an engineering approximation, a synthetic fixture,
   and an unverified hypothesis are never represented as the same data type.
2. Mutable neural state belongs to an explicit stream/session, not to a shared
   module buffer that silently mixes unrelated conversations.
3. Inference, learning, consolidation, and structural plasticity are separate
   operations with explicit triggers and measurable feedback.
4. Device selection, checkpointing, logging, and process lifecycle have one
   canonical implementation.
5. Sensors and effectors are adapters with validity, timestamps, permissions,
   and failure states. Missing data must not masquerade as a valid zero signal.
6. A module name inspired by neuroscience is not evidence of biological
   equivalence. Empirical fitting requires held-out measurements.
7. No peer-weight averaging, automatic web imprinting, or generated-code
   execution without explicit identity, provenance, validation, and safety
   contracts.

## Migration stages

| Stage | Scope | Acceptance gate | Status |
|---|---|---|---|
| 0 | Strict empirical/synthetic data separation | Missing or unverified empirical inputs fail closed; synthetic mode is explicit | Merged in PR #23 |
| 1 | Daemon/runtime ownership | One async scheduler; serialized model access; clean shutdown; cross-platform CLI; lifecycle tests | Merged in PR #24 |
| 2 | Explicit neural/session state | Astrocyte context, hippocampal fast weights, router fatigue, and SSM state are session-owned; no cross-stream leakage | Merged in PR #25 |
| 3 | Canonical persistence | Versioned schema; topology-aware model restore; named optimizer restore; RNG/config/data provenance; explicit restore report | PR #26 and #27 merged |
| 4 | Unified training and evaluation | Shared training engine, held-out task benchmark, and retention/transfer evaluation | PR #28, #29, and #30 merged |
| 5 | Perception adapters | Timestamped modality packets, validity/error states, OS-specific capture, real encoder baselines, system loopback audio | Packet contracts in PR #35; portable screen/camera/microphone adapter with explicit status reporting in PR #36; timestamped encoder and modality foundations exist; qualified trained end-to-end perception and platform-specific validation pending |
| 6 | Empirical data integration | Dataset-specific acquisition and validation; atlas transforms; explicit neuron identity; no arbitrary neuron-to-hidden mapping | Acquisition and metadata foundations merged; bounded real H01/FlyWire and human physiology proofs exist; integrated human atlas/circuit mapping pending |
| 7 | World model and action loop | Grounded transitions/rewards, uncertainty calibration, multi-step evaluation, permissioned tool execution and audit | Planned |
| 8 | Biological circuit integration | LIF baseline plus AdEx dynamics, conductance-based synapses, E/I evidence, plasticity, and held-out electrophysiology fitting | LIF/AdEx and bounded empirical fitting, delay/local plasticity, and FlyWire induced recurrent proofs exist; human active-spike gate and integrated anatomical regional circuits pending |
| 9 | Package/API cleanup | Thin compatibility entry points; stable module boundaries; remove dead/duplicated modules after reference and migration checks | Planned |\n| 10 | Neural Runtime and simulation backend evaluation | Backend-neutral contracts, PyTorch reference preservation, GeNN/Arbor/MLX proof-of-concepts, equivalence and performance benchmarks | Measured native CUDA/Metal paths plus portable reference; optional third-party candidates remain planned, see backend strategy |

See [current evidence and integration plan](CURRENT_EVIDENCE_AND_INTEGRATION.md) for the 2026-12-26 research status; migration-stage completion alone is not biological validation.

## Core package organization

The staged layout and historical import compatibility contract are documented
in [Core package organization](CORE_PACKAGE_ORGANIZATION.md).

## Current refactoring decisions

### Keep, but move behind explicit APIs

- Chat daemon: retained as the process coordinator under runtime/.
- H01/HCP/MICrONS pipelines: retained as separate dataset-specific data products.
- LIF neuron model: retained as a baseline component; integration into cortical
  computation is a later scientific milestone.
- AdEx and conductance synapses: retained as point-neuron engineering baselines;
  calibrate only against versioned empirical traces.
- Web discovery: may remain a separate retrieval service, but collected content
  is untrusted and is not automatically used for gradient updates.

### Remove from the critical path

- Peer checkpoint parameter averaging: no stable neuron/expert identity
  correspondence exists between independent instances.
- Autonomous web-to-weight imprinting: no independent fact-verification system
  exists.
- Reward-driven online learning and expert growth without task outcomes: no
  grounded reward/quality signal currently exists.
- Arbitrary generated Python execution: not a safe action interface.

### Consolidate

- Device selection: core.runtime.select_device is canonical.
- Process lifecycle and request scheduling: runtime.BrainDaemon is canonical.
- Checkpoint and skill persistence: one versioned, topology-aware persistence
  contract is implemented.
- Training loops: train_seed.py and distill_from_llm.py use one tested engine.
- CLI entry points: chat_daemon.py remains a compatibility wrapper;
  main_agent.py will become a thin compatibility/import surface after the
  model/session APIs are stabilized.

## Merge policy

Each stage is delivered as a focused PR. Merge only after the complete
Linux/Windows/macOS CI matrix passes, relevant regression tests pass, and the
PR documents what is implemented versus still unverified. Do not combine a
large scientific model change with unrelated formatting or file movement.


## Neural simulation backend direction

Do not replace PyTorch wholesale. Preserve the current LIF and AdEx/synapse
implementations as portable correctness references, then introduce a backend-
neutral Neural Runtime. GeNN, Arbor, and MLX are optional measured candidates
for different workload/hardware classes; Brian 2 is a prototyping option, while
NEST and NEURON/CoreNEURON remain specialized future candidates.

The first engineering milestone is a benchmark contract and reference fixtures,
not a dependency migration. Every backend must declare supported dynamics and
must pass numerical and neural-behavior equivalence checks before dispatch.
Performance is evaluated per workload using throughput, memory, initialization,
transfer overhead, latency, and energy where measurable. Unsupported features
must fail explicitly rather than silently changing simulation semantics.

See `docs/NEURAL_RUNTIME_BACKENDS.md` for the complete selection matrix and
staged acceptance plan.
