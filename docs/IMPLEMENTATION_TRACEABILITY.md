# Implementation Traceability Matrix

> Status snapshot: 2026-12-22  
> Repository: `Adeliae135/connectome-brain-agent`  
> Audited base: `main` at `8e54f65f97e4db616d1411bd74936291e350981c`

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

The repository now includes an active-event conductance/LIF path, event-local three-factor plasticity, online predictive routing, delayed recurrent feedback, a calibrated Dense/Sparse execution controller, and a matched neural-step benchmark. These are meaningful engineering foundations, not yet evidence of lower end-to-end cognitive cost or equivalent task quality. The matched benchmark now compares event extraction, projection, conductance updates and LIF integration; a repeatable main-branch benchmark artifact is being added. Sparse state still has dense backing tensors, and no physical M1 Max/CUDA result has been established.

## Requirement traceability

| ID | Requirement | Repository evidence / related work | Status | Remaining work and acceptance evidence |
|---|---|---|---|---|
| BIO-01 | LIF / AdEx neuron dynamics | `core/dynamics/adaptive_dynamics.py`; AdEx baseline PR #34; recurrent runtime PR #47 | Prototype / implemented foundations | Validate parameter regimes against empirical electrophysiology; report firing-rate, spike-time and numerical error distributions. |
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
| EFF-01 | Sparse connectivity and event projection | PR #45; PR #89 `ActiveEventProjector`; PR #98/#101/#102 benchmarks | Implemented sparse-routing foundation | CSR-like outgoing index and sparse event records are implemented. Projection-only and extraction-inclusive crossover measurements exist on GitHub-hosted Linux CPU; crossover varied between runs. The matched neural-step benchmark in PR #104 is the relevant downstream comparison. No accelerator speedup is established. |
| EFF-02 | Event-driven conductance neural runtime | Merged PRs #89–#97 | Integrated event-driven conductance/LIF prototype | Active-event projection, lazy LIF updates, conductance decay/driving force, residual-conductance active sets, event-local three-factor plasticity and delayed recurrent feedback are integrated. Fixed-step active-neuron integration is not an exact continuous-time solver. Sparse state still uses dense backing tensors; biological calibration and hardware speedup remain unverified. |
| EFF-03 | Dynamic circuit routing / selective activation | Adaptive resolution scheduler PR #76; anatomical compiler PR #73 | Partially integrated | Implement activity/goal-driven circuit selection, inhibition/competition, safe deactivation/reactivation and measured routing overhead. |
| EFF-04 | Predictive processing that skips or reuses computation | PR #95 predictive sparse router; PR #96 online predictive conductance circuit; PR #97 recurrent feedback; PR #99 stable-input suppression test | Integrated sensory-afferent prototype | First observation is mandatory; later low-surprise features can be suppressed from the expensive sensory route. Residual scoring remains dense, predictor is first-order engineering logic, and task-level false-skip/recovery/quality tradeoffs are not yet evaluated. |
| EFF-05 | Adaptive compute allocation | PR #76/#79/#81; calibrated Dense/Sparse controller PR #103 | Prototype / controller implemented | Controller interpolates measured backend-specific cost curves with hysteresis and no universal threshold. It is not wired into every runtime path. Profiles require full-range calibration on each target backend/device; matched downstream benchmark and task-quality validation are still required. |
| EFF-06 | Hardware-aware sparse kernels | Neural Runtime PRs #38–#50; GeNN backend PR #50 | Prototype | GeNN CUDA code generation/execution and speedup are not validated by generic CI. Benchmark CPU, CUDA and MPS separately. |
| MEM-01 | Working / episodic / semantic / procedural memory | Existing fast-weight/dynamic-circuit/sleep-related components | Not verified as an integrated memory system | Define typed memory APIs, provenance/time indexing, retrieval, consolidation, interference and retention tests. |
| MEM-02 | Associative retrieval and computation reuse | No complete integrated subsystem verified | Not verified | Implement content/address-based retrieval, confidence/provenance, cache invalidation and measurable recomputation reduction. |
| MEM-03 | Sleep-inspired episodic replay and consolidation | `evolution/sleep_consolidator.py` implements reward-filtered episodic supervised updates and gradient-square importance-based gradient attenuation; PR #114 adds pressure/stage control, delegates NREM updates to that class, and replays detached episode embeddings into cloned hippocampal fast-weight state | Prototype / partial fast-weight replay; no hippocampal-cortical transfer | Wire a versioned episodic memory adapter and isolated candidate snapshots; validate retention, transfer, interference and predictive calibration on continual-learning tasks. The existing importance mask is an online gradient-square approximation, not a full Fisher estimate. |
| PER-01 | Screen, camera, microphone and system-audio acquisition plus validity-aware fusion | Merged PRs #35–#37 and #89; #89 includes the unique #31 `ThalamusAttentionGate` modality-mask behavior | Integrated partially | Keep the merged `SensorPacket`/`SensorBatch` contract. The old monolithic stream-capture path is superseded by #36–#37 platform adapters; no unique capability remains. Verify native capture on real devices. |
| PER-02 | Timestamped multimodal sensor windows | PRs #58 and #60 | Prototype | Address clock drift, bounded identity bookkeeping, resampling/interpolation and long-running stream behavior. |
| PER-03 | Self-supervised visual representation | PR #61 | Prototype | Current baseline is not a mature semantic vision system. Add robust temporal/object/scene objectives and held-out evaluation. |
| PER-04 | Temporal visual prediction | PR #62 | Prototype | Connect prediction to runtime compute gating and evaluate surprise recovery. |
| PER-05 | Self-supervised audio representation | PR #63 | Prototype | Audit session leakage, temporal coverage, resampling quality and robust multi-session evaluation. |
| PER-06 | Audio-visual semantic binding | No complete implementation verified | Not verified | Align modalities in time and meaning; evaluate missing/noisy modality robustness and cross-modal transfer. |
| COG-01 | Language capability | Existing language model/training and tokenizer paths; PRs #28–#30 | Prototype | Benchmark language understanding/generation and compare against modern baselines; clarify whether byte-level tokenization remains a bottleneck. |
| COG-02 | World model and planning | `core/cognition/world_model.py` and value/prediction components | Prototype | Train on interactive environments; test long-horizon prediction, counterfactuals, planning and calibration. |
| COG-03 | MCTS / explicit search | No complete verified MCTS implementation | Not verified | Implement a real tree-search algorithm only if it improves decision quality under a measured budget. |
| COG-04 | Attention and global workspace | Consciousness-like architecture research foundation PR #59 | Designed / partial foundation | Implement bounded competition, broadcast, access control and causal ablations; do not claim consciousness. |
| COG-05 | Self-model and metacognition | No complete integrated system verified | Not verified | Track internal state, capabilities, uncertainty, evidence coverage and calibrated abstention. |
| AGENT-01 | Tool use and PC interaction closed loop | Perception and runtime foundations | Not verified end-to-end | Build observe-plan-act-verify-recover loop with permission boundaries and audit logs. |
| AGENT-02 | Long-horizon goals and autonomous recovery | No complete validated system verified | Not verified | Add goal decomposition, resource budgets, checkpoints, interruption and failure recovery benchmarks. |
| PORT-01 | CPU/CUDA/MPS portable execution | PR #19 and Neural Runtime PRs #38–#50 | Prototype | Run hardware-specific numerical conformance and performance suites on real CUDA/MPS devices. |
| PORT-02 | Portable resumable checkpoints | PRs #26–#27 and #52–#57 | Implemented foundations | Test cross-platform restore, schema migrations, corrupted/incompatible states and long-running recovery. |
| EVAL-01 | Reproducible benchmarks | PRs #17, #29–#30, #39, #78, #98, #101–#104 | Partial; benchmark coverage expanding | Projection-only, extraction-inclusive and matched conductance/LIF step benchmarks are available. PR #104 adds equivalence-checked matched Dense/Sparse execution. Add a main-branch artifact workflow, repeatability analysis, physical M1 Max/CUDA runs, memory and energy measurement, then task-level evaluation. |
| EVAL-02 | Compare against existing AI at equal quality | No complete comprehensive comparison verified | Not verified | Compare matched tasks, quality thresholds, data, hardware and latency/energy budgets. Report cost-quality Pareto frontiers. |
| SAFE-01 | Safe execution and provenance | PRs #1/#23; open PR #272 adds `core/runtime_support/safety_policy.py`, quarantine enforcement and candidate-update gating | Open PR / partially enforced | Generated-skill registration and adversarial proposer updates are gated. LTM writes, sleep consolidation, general structural/parameter evolution, checkpoint import and external action adapters remain unenforced; this is not a system-wide sandbox. |

## Open and superseded pull requests

Status snapshot after PR #268/#270 merges and during PR #272 (2026-12-22):

| PR | Title | Audit treatment |
|---|---|---|
| #104 | Matched Dense/Sparse neural-step benchmark | Merged as `700bec8b27f923b12b1505359e090a8502daf057`; adds equivalence-checked matched update-path benchmark. |
| #268 | Confidence-aware fail-closed cortical retrieval | Merged as `fd613b734d224562a78bc39d6cb9315937610d09`; relevance/conflict rejection and detached retrieval diagnostics. |
| #270 | Lifecycle-managed multimodal and text input | Merged as `831695ef8cc21a1792d3c19805a81611627bf43b`; mixed encoded senses/text, text-only bypass and recurrent session temporal state. |
| #272 | Fail-closed runtime safety policy and skill quarantine | Open PR; policy foundation and quarantine/candidate-update enforcement are on the PR branch, not yet on main. |
| #103 | Calibrated adaptive Dense/Sparse execution controller | Merged; backend/device-specific measured profiles, interpolation and hysteresis. |
| #102 | Exact-cardinality crossover sweep | Merged; 17-point activity sweep including 0%. |
| #101 | Event-driven CPU benchmark workflow | Merged; main-branch CPU artifact workflow. |
| #100 | Refresh implementation traceability | Stale open PR based on an older main snapshot; superseded by this refresh and should be closed after this PR is opened. |
| #78 | Measured multi-compartment neuron benchmark | Remains an open candidate; synthetic morphology and no physical MPS energy measurement. |
| #51 | GeNN LIF input trace preload through EGP | Remains an open candidate; actual GeNN code generation, CUDA conformance and speedup remain unverified. |

Merged event-driven sequence:
- #89–#90 and #92 — active-event routing and lazy LIF state updates.
- #93 — conductance-driven event LIF.
- #94 — event-local three-factor plasticity.
- #95–#97 — predictive sparse routing, online predictive conductance circuit and delayed recurrent feedback.
- #98–#99 — event-driven benchmarks and stable-input suppression regression.
- #101–#104 — benchmark automation, exact-cardinality sweep, calibrated execution controller and matched neural-step benchmark.

PR #91 was closed as superseded by #92. Recheck live PR and workflow status before merging or closing anything.

## Priority order

### P0 — Establish trustworthy baseline
1. Close stale traceability PR #100 after the refreshed replacement is opened; review remaining #78 and #51 independently.
2. Add a single benchmark protocol with dense reference implementations.
3. Profile current runtime for edge scans, dense output allocation, tensor copies, kernel launches and synchronization.
4. Separate measured device results from synthetic estimates.

### P1 — Make sparse execution real
1. Preserve the merged #89 active-edge projector and deterministic event queue; use the matched neural-step benchmark (#104) and collect backend-specific artifacts.
2. Maintain dense-reference equivalence tests for the #90/#92 lazy state path and #93 conductance path, including mutable-state semantics.
3. Extend the #104 matched benchmark to recurrent feedback, plasticity, predictive routing and compact sparse state.
4. Measure memory traffic, synchronization, energy and task-quality parity on physical M1 Max and CUDA devices.
5. Keep calibrated profiles device-specific; do not transfer CPU crossover thresholds to MPS/CUDA.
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

