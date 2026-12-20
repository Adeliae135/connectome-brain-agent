# Implementation Traceability Matrix

> Status snapshot: 2026-12-20  
> Repository: `Adeliae135/connectome-brain-agent`  
> Audited base: `main` at `d53fadf2ffd6384b5f990515431b64cf53fdd704`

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
| EFF-01 | Sparse connectivity and event projection | PR #45; PR #89 `ActiveEventProjector`; direct benchmark PR #98 | Implemented sparse-routing prototype | Builds a CSR-like outgoing index once and returns sparse outputs. PR #98 measures dense-mask projection against pre-extracted sparse events at several activity ratios. Event extraction remains outside the sparse projector microbenchmark; end-to-end timings are separately reported. Variable output sizing can synchronize accelerators; no CUDA/MPS speedup is established. |
| EFF-02 | True event-driven neural runtime | Merged PRs #89–#94: active-edge routing, lazy current-based LIF state updates, conductance-driven active-set LIF, event-local three-factor plasticity and delayed recurrent event feedback | Integrated event-driven prototype | Conductance states retain active neurons while residual conductance/refractory dynamics require updates; plasticity uses event-local traces/eligibility. The solver is fixed-step active-neuron integration, not an exact continuous-time event solver. Dense state remains in selected traces/eligibility and dense input validation/front-end paths. No production-scale or accelerator speedup is established. |
| EFF-03 | Dynamic circuit routing / selective activation | Adaptive resolution scheduler PR #76; anatomical compiler PR #73 | Partially integrated | Implement activity/goal-driven circuit selection, inhibition/competition, safe deactivation/reactivation and measured routing overhead. |
| EFF-04 | Predictive processing that skips or reuses computation | PR #95 predictive sparse controller; PR #96 online predictor + conductance circuit; PR #97 delayed recurrent feedback; PR #99 stable-input suppression test | Integrated synthetic prototype | First observation is mandatory; repeated stable inputs are suppressed from the expensive sensory route in a deterministic test. The first-order predictor and residual scorer still process dense feature tensors. Measure false skips, surprise recovery, quality retention and total end-to-end cost against always-compute. This is not yet a trained cortical predictive-coding system. |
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
| EVAL-01 | Reproducible benchmarks | PRs #17, #29–#30, #39, #80, #98–#99; #78 remains open | Partial; direct synthetic runtime benchmark added | PR #98 reports warmup/repeated wall times, environment metadata, backend-specific memory observations and logical event counters for dense/sparse projection, conductance LIF, event-local plasticity and the recurrent predictive circuit. PR #99 asserts stable-input routing suppression. Counters are not FLOPs; synthetic CPU CI is not device performance evidence. Add confidence intervals, event extraction-inclusive crossover tests, actual M1/CUDA measurements and task-quality/energy evaluation. |
| EVAL-02 | Compare against existing AI at equal quality | No complete comprehensive comparison verified | Not verified | Compare matched tasks, quality thresholds, data, hardware and latency/energy budgets. Report cost-quality Pareto frontiers. |
| SAFE-01 | Safe execution and provenance | PRs #1 and #23 | Implemented foundations | Re-audit every tool/action path; preserve provenance and require approval for consequential actions. |

## Open and superseded pull requests

Status snapshot after PR #99 merge (2026-12-20), verified against GitHub:

| PR | Title | Live status / audit treatment |
|---|---|---|
| #51 | Preload GeNN LIF input traces through EGP | Open. Actual GeNN code generation, CUDA conformance and speedup remain unverified. |
| #78 | Add measured multi-compartment neuron benchmark | Open. Synthetic morphology and no CPU/MPS energy measurement; review benchmark methodology before merge. |
| #88 | Add implementation traceability matrix | Merged; this document is being refreshed to reflect PRs #89–#99. |
| #90 | Add lazy active-event LIF state updater | Merged. |
| #91 | Remove hidden dense work from active-event LIF updates | Closed unmerged as superseded by #92. |
| #92 | Remove hidden dense work from active-event LIF updates | Merged; incremental in-place sparse-state update. |
| #93–#97 | Conductance, event-local plasticity, predictive and recurrent integration | Merged; see EFF-02 and EFF-04 rows. |
| #98 | Add direct benchmarks for event-driven neural runtime | Merged; synthetic direct-execution benchmark suite. |
| #99 | Test predictive routing suppresses stable sensory inputs | Merged; deterministic stable-input suppression assertion. |

Also merged in the integration sequence:
- #87 — bounded iterative Macro-Meso-Micro convergence.
- #89 — active-event sparse routing and validity-aware modality masking.
- #90/#92 — lazy current-based LIF state updates without hidden full-population state copies.
- #93 — conductance-driven active-set LIF.
- #94 — event-local three-factor plasticity.
- #95/#96/#97 — prediction-error routing, online predictive sensory circuit and delayed recurrent feedback.
- #98/#99 — direct runtime benchmarks and predictive suppression behavior test.
- #31 — closed as superseded after the final diff audit.

PR state can change after this snapshot; recheck live PR and workflow status before merging or closing anything.

## Priority order

### P0 — Establish trustworthy baseline
1. Reconcile the remaining open PRs #78 and #51; #88/#92 are merged and #31 is superseded.
2. Add a single benchmark protocol with dense reference implementations.
3. Profile current runtime for edge scans, dense output allocation, tensor copies, kernel launches and synchronization.
4. Separate measured device results from synthetic estimates.

### P1 — Make sparse execution real
1. Preserve the merged #89 active-edge projector and deterministic event queue; extend #98 with event-extraction-inclusive crossover measurements on real hardware.
2. Validate #90/#92 current-based LIF and #93 conductance LIF sparse updates against dense references, including mutable-state semantics.
3. Extend #93 conductance validation across longer trajectories, threshold-edge cases and numerical error budgets; residual-conductance active sets are implemented as a prototype.
4. Validate #94 event-local plasticity over longer delayed-reward and stability tasks; do not infer biological dopamine dynamics from the scalar modulator.
5. Add dense-vs-event crossover benchmarks including event construction, indexing and synchronization overhead.
6. Add CPU first, then CUDA/MPS optimized kernels.

### P2 — Close the predictive-compute loop
1. Extend #95–#97 beyond the first-order predictor with hierarchical learned predictions and calibrated uncertainty.
2. Expand #96–#97 selective routing beyond a synthetic sensory-afferent circuit and validate recurrent feedback.
3. Reuse cached latent/state computations only while validity conditions hold.
4. Measure avoided end-to-end compute, false-negative errors, surprise recovery and task quality against an always-compute baseline; PR #99 currently covers only stable repeated input.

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
