# Implementation Traceability Matrix

> Status snapshot: 2026-12-20  
> Repository: `Adeliae135/connectome-brain-agent`  
> Audited base: `main` at `c642cba3f0625cd26127abb74776a4460bbcb379`

This document connects previously agreed research requirements to repository evidence, implementation maturity, validation boundaries, and remaining work. A merged PR is evidence that code was merged; it is **not** evidence that a scientific or product-level objective is complete.

## Status vocabulary

- **Implemented** — code is present on the audited base and has focused automated tests.
- **Prototype** — a working baseline exists, but important capabilities or validation are missing.
- **Integrated partially** — component contracts exist, but the complete end-to-end path is not wired.
- **Designed only** — documented or discussed, but no complete implementation was verified.
- **Not verified** — evidence was insufficient during this audit; do not infer completion.
- **Open PR** — implementation exists on a pull request branch but is not part of the audited `main`.

## Executive summary

The repository has a substantial neural simulation foundation: LIF/AdEx populations, conductance synapses, STDP and three-factor learning foundations, sparse event projection, resumable checkpoints, anatomical circuit schemas, and Macro/Meso/Micro execution contracts.

The largest gap against the current project objective—**brain-inspired efficient information processing**—is the missing integration of these components into a runtime that demonstrably avoids work. Sparse connectivity and event projection exist, but they must not be described as a complete event-driven sparse execution engine. A temporal visual predictor exists, but prediction is not yet shown to suppress or reuse computation in the neural runtime. A scheduler exists, but its decisions need to be calibrated against measured end-to-end costs and task quality.

## Requirement traceability

| ID | Requirement | Repository evidence / related work | Status | Remaining work and acceptance evidence |
|---|---|---|---|---|
| BIO-01 | LIF / AdEx neuron dynamics | `core/adaptive_dynamics.py`; AdEx baseline PR #34; recurrent runtime PR #47 | Prototype / implemented foundations | Validate parameter regimes against empirical electrophysiology; report firing-rate, spike-time and numerical error distributions. |
| BIO-02 | Conductance-based synapses and E/I populations | Conductance synapse PR #41; recurrent population and E/I paths | Prototype | Validate excitation/inhibition signs, conductance kinetics, stability and E/I balance against reference data. |
| BIO-03 | Spike-timing-dependent plasticity | Pair STDP PR #42; eligibility/three-factor PR #65; recurrent integration PR #69 | Implemented foundations | Add broader biological reference curves, stability and long-duration learning tests. |
| BIO-04 | Delayed reward assignment | PRs #66–#68 | Prototype | Current synthetic benchmarks do not establish dopamine biology; evaluate on non-synthetic delayed-credit tasks. |
| BIO-05 | Morphology-aware dendritic computation | PR #75; `MultiCompartmentDendriticNeuron` and Micro executor PR #84 | Prototype | Passive dendrites + AdEx soma are approximations, not full HH or empirically reconstructed cells; validate timestep sensitivity and morphology data. |
| ANA-01 | Provenance-aware connectome ingestion | H01 ingestion, quality audit, spatial analysis PRs #2, #4–#15; data registry PR #15 | Implemented pipeline foundations | Verify current datasets, licenses, schema versions, provenance and reproducible data snapshots. |
| ANA-02 | Anatomical circuit schema and compiler | PR #71 and #73; laminar projection rules PR #74 | Implemented foundations | Connect compiled circuits to empirical pathways and quantify uncertainty; distinguish measured, inferred and synthetic edges. |
| ANA-03 | Empirical cell-type/electrophysiology calibration | Allen metadata discovery PRs #32–#33; mouse Cell Types acquisition PR #22; calibration plan PR #21 | Prototype | Metadata discovery/acquisition is not full calibration. Fit and validate cell parameters against held-out recordings. |
| SCALE-01 | Macro/Meso/Micro execution | Adaptive multi-scale runtime PR #81; Macro rate PR #82; Meso LIF PR #83; Micro multicompartment PR #84 | Implemented execution foundations | End-to-end biological state conversion is not automatic. Define and validate state adapters and conserved quantities across resolutions. |
| SCALE-02 | Cross-scale signal coupling | PR #85 | Implemented contract | Projections are caller-supplied engineering mappings, not empirically inferred anatomy. Calibrate and validate each pathway. |
| SCALE-03 | Closed-loop cross-scale feedback | PR #86 | Implemented signal-level coordinator | Requires caller-supplied processors/projections; does not automatically run concrete simulator state. Add integrated simulator test path. |
| SCALE-04 | Iterative cross-scale convergence | PR #87 | Merged; automated CI passed before merge | Numerical fixed-point iteration is not neural time evolution. The iteration-limit path returns the last computed Macro candidate; this is not evidence of biological neural stability. |
| EFF-01 | Sparse connectivity and event projection | PR #45; merged PR #89 `ActiveEventProjector` | Implemented sparse-routing prototype | Builds a CSR-like outgoing index once and returns sparse outputs. Active-edge weight validation avoids scanning all configured edges. Variable output sizing can still synchronize accelerators; no CUDA/MPS speedup is established. Add sparse-vs-dense crossover benchmarks including event construction. |
| EFF-02 | True event-driven neural runtime | Merged PRs #89–#90; incremental state-write optimization in open PR #92 | Partial event-driven path | #90 covers current-based single-compartment LIF; #92 removes full-population clones/scans from event updates. Conductance decay/driving-force integration, residual-conductance active sets, STDP and full recurrent event execution remain unimplemented. Do not call this a complete event-driven SNN. |
| EFF-03 | Dynamic circuit routing / selective activation | Adaptive resolution scheduler PR #76; anatomical compiler PR #73 | Partially integrated | Implement activity/goal-driven circuit selection, inhibition/competition, safe deactivation/reactivation and measured routing overhead. |
| EFF-04 | Predictive processing that skips or reuses computation | Temporal visual prediction PR #62; visual encoder PR #61 | Prototype / not integrated with runtime | Prediction error must gate actual downstream computation. Measure avoided operations, false skips, recovery on surprise and task quality against always-compute baseline. |
| EFF-05 | Adaptive compute allocation | Scheduler PR #76; hardware-calibrated costs PR #79; orchestration PR #81 | Prototype | Calibrate costs on actual target devices; include launch, memory movement and synchronization overhead; optimize quality under compute/latency/energy budgets. |
| EFF-06 | Hardware-aware sparse kernels | Neural Runtime PRs #38–#50; GeNN backend PR #50 | Prototype | GeNN CUDA code generation/execution and speedup are not validated by generic CI. Benchmark CPU, CUDA and MPS separately. |
| MEM-01 | Working / episodic / semantic / procedural memory | Existing fast-weight/dynamic-circuit/sleep-related components | Not verified as an integrated memory system | Define typed memory APIs, provenance/time indexing, retrieval, consolidation, interference and retention tests. |
| MEM-02 | Associative retrieval and computation reuse | No complete integrated subsystem verified | Not verified | Implement content/address-based retrieval, confidence/provenance, cache invalidation and measurable recomputation reduction. |
| MEM-03 | Hippocampal-cortical consolidation analogue | Sleep/consolidation research components | Prototype / not verified end-to-end | Demonstrate replay, consolidation, retention and transfer on controlled continual-learning tasks. |
| PER-01 | Screen, camera, microphone and system-audio acquisition plus validity-aware fusion | Merged PRs #35–#37 and #89; #89 includes the unique #31 `ThalamusAttentionGate` modality-mask behavior | Integrated partially | Keep the merged `SensorPacket`/`SensorBatch` contract. The old monolithic stream-capture path is superseded by #36–#37 platform adapters; no unique capability remains. Verify native capture on real devices. |
| PER-02 | Timestamped multimodal sensor windows | PRs #58 and #60 | Prototype | Address clock drift, bounded identity bookkeeping, resampling/interpolation and long-running stream behavior. |
| PER-03 | Self-supervised visual representation | PR #61 | Prototype | Current baseline is not a mature semantic vision system. Add robust temporal/object/scene objectives and held-out evaluation. |
| PER-04 | Temporal visual prediction | PR #62 | Prototype | Connect prediction to runtime compute gating and evaluate surprise recovery. |
| PER-05 | Self-supervised audio representation | PR #63 | Prototype | Audit session leakage, temporal coverage, resampling quality and robust multi-session evaluation. |
| PER-06 | Audio-visual semantic binding | No complete implementation verified | Not verified | Align modalities in time and meaning; evaluate missing/noisy modality robustness and cross-modal transfer. |
| COG-01 | Language capability | Existing language model/training and tokenizer paths; PRs #28–#30 | Prototype | Benchmark language understanding/generation and compare against modern baselines; clarify whether byte-level tokenization remains a bottleneck. |
| COG-02 | World model and planning | `core/world_model.py` and value/prediction components | Prototype | Train on interactive environments; test long-horizon prediction, counterfactuals, planning and calibration. |
| COG-03 | MCTS / explicit search | No complete verified MCTS implementation | Not verified | Implement a real tree-search algorithm only if it improves decision quality under a measured budget. |
| COG-04 | Attention and global workspace | Consciousness-like architecture research foundation PR #59 | Designed / partial foundation | Implement bounded competition, broadcast, access control and causal ablations; do not claim consciousness. |
| COG-05 | Self-model and metacognition | No complete integrated system verified | Not verified | Track internal state, capabilities, uncertainty, evidence coverage and calibrated abstention. |
| AGENT-01 | Tool use and PC interaction closed loop | Perception and runtime foundations | Not verified end-to-end | Build observe-plan-act-verify-recover loop with permission boundaries and audit logs. |
| AGENT-02 | Long-horizon goals and autonomous recovery | No complete validated system verified | Not verified | Add goal decomposition, resource budgets, checkpoints, interruption and failure recovery benchmarks. |
| PORT-01 | CPU/CUDA/MPS portable execution | PR #19 and Neural Runtime PRs #38–#50 | Prototype | Run hardware-specific numerical conformance and performance suites on real CUDA/MPS devices. |
| PORT-02 | Portable resumable checkpoints | PRs #26–#27 and #52–#57 | Implemented foundations | Test cross-platform restore, schema migrations, corrupted/incompatible states and long-running recovery. |
| EVAL-01 | Reproducible benchmarks | PRs #17, #29–#30, #39, #78 | Partial; #78 open | Keep synthetic microbenchmarks separate from end-to-end task benchmarks. Report confidence intervals, hardware, precision and energy where measurable. |
| EVAL-02 | Compare against existing AI at equal quality | No complete comprehensive comparison verified | Not verified | Compare matched tasks, quality thresholds, data, hardware and latency/energy budgets. Report cost-quality Pareto frontiers. |
| SAFE-01 | Safe execution and provenance | PRs #1 and #23 | Implemented foundations | Re-audit every tool/action path; preserve provenance and require approval for consequential actions. |

## Open and superseded pull requests

Status snapshot after the latest merges (2026-12-20):

| PR | Title | Audit treatment |
|---|---|---|
| #92 | Remove hidden dense work from active-event LIF updates | Replacement for #91, based directly on latest main; contains only the three-file incremental in-place sparse-state update. CI pending. |
| #88 | Add implementation traceability matrix | This document; status snapshot updated against current main. |
| #78 | Measured multi-compartment neuron benchmark | Active candidate; synthetic morphology and no CPU/MPS energy measurement. |
| #51 | GeNN LIF input trace preload through EGP | Active candidate; actual GeNN code generation, CUDA conformance and speedup remain unverified. |
| #31 | Validity-aware multimodal sensor contracts | Closed as superseded: packet/observation contracts replaced by #35, capture path by #36–#37 adapters, and modality-mask behavior merged in #89. |

Merged in the current integration sequence:
- #87 — bounded iterative Macro-Meso-Micro convergence.
- #89 — active-event sparse routing and validity-aware modality masking.
- #90 — lazy current-based single-compartment LIF state updater.
- #31 — closed as superseded after the final diff audit.

PR #91 was closed as superseded by #92 because its original branch replayed the squash-merged #90 changes after retargeting. PR state can change after this snapshot; recheck live PR and workflow status before merging or closing anything.

## Priority order

### P0 — Establish trustworthy baseline
1. Reconcile open PRs #92, #88, #78, #51 and stale #31.
2. Add a single benchmark protocol with dense reference implementations.
3. Profile current runtime for edge scans, dense output allocation, tensor copies, kernel launches and synchronization.
4. Separate measured device results from synthetic estimates.

### P1 — Make sparse execution real
1. Preserve the merged #89 active-edge projector and deterministic event queue; add hardware crossover benchmarks.
2. Validate #90/#92 current-based LIF sparse updates against the dense reference, including mutable-state semantics.
3. Integrate conductance-based synaptic decay and voltage-dependent driving force; maintain neurons with residual conductance in the active set.
4. Integrate event-driven plasticity only after conductance-state correctness is established.
5. Add dense-vs-event crossover benchmarks including event construction, indexing and synchronization overhead.
6. Add CPU first, then CUDA/MPS optimized kernels.

### P2 — Close the predictive-compute loop
1. Add hierarchical prediction and prediction-error signals.
2. Route prediction error to selective downstream circuits.
3. Reuse cached latent/state computations only while validity conditions hold.
4. Measure skipped compute, false-negative errors, surprise recovery and task quality.

### P3 — Memory and learning integration
1. Define typed memory interfaces and provenance.
2. Add associative retrieval and memory reuse.
3. Integrate replay/consolidation and continual-learning retention tests.
4. Compare biological learning rules with gradient-based baselines on matched tasks.

### P4 — Grounded cognition
1. Integrate multimodal sensory streams.
2. Train and validate temporal and semantic representations.
3. Connect world-model prediction to planning and action.
4. Add attention/global workspace and metacognitive calibration.

### P5 — Agentic capability and independent evaluation
1. Implement permissioned observe-plan-act-verify-recover.
2. Evaluate long-horizon tasks and failure recovery.
3. Compare against strong conventional AI baselines at matched quality and resource budgets.

## Required evidence for completion

A requirement must not be marked **Implemented** merely because a class, interface, document, or PR exists. Completion evidence should include:

1. Source code on the target branch.
2. Focused automated tests.
3. Integration test with the actual neighboring subsystems.
4. Reproducible benchmark or empirical validation appropriate to the claim.
5. Explicit limitations and provenance.
6. No regression in checkpoint compatibility, numerical behavior or existing capabilities.

## Scientific and engineering guardrails

- Distinguish empirical measurements, data-derived estimates, synthetic fixtures, engineering approximations and hypotheses.
- Connectome topology alone does not specify neural dynamics, synaptic strengths, learning rules or cognition.
- Sparse/event-driven computation is not automatically faster on GPUs; measure indexing, memory traffic, launch and synchronization overhead.
- Predictive computation must be evaluated for false skips and recovery from unexpected inputs.
- Fixed-point convergence of a software mapping is not evidence of biological neural stability, intelligence or consciousness.
- Consciousness-related functional indicators may be studied, but subjective experience must not be claimed from behavior or architecture alone.
- Preserve existing capabilities while refactoring; use regression tests before replacing implementations.
