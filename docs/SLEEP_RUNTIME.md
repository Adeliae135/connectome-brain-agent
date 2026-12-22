# Sleep-Inspired Runtime Foundation

## Purpose and boundary

This module provides an engineering control layer inspired by selected sleep
functions. It is not a biological sleep simulator, EEG/REM classifier, or
claim of consciousness. Stage labels are schedule labels, not inferred
physiological states.

## Existing consolidation implementation

The repository already contains `evolution/sleep_consolidator.py` and its
`SleepConsolidator`. That implementation performs supervised updates from
episodic tuples only when reward exceeds its configured threshold, tracks a
gradient-square parameter-importance approximation, attenuates gradients for
important parameters, clips gradients, and constrains parameter norms.

This PR does not duplicate that optimizer/update algorithm. Instead,
`SleepConsolidationRunner` delegates NREM-like replay work to the existing
`SleepConsolidator.consolidate()` method. It rejects AWAKE and REM-like stages
for this existing replay path. The runner now requires an explicit live-model
reference and replay provenance. At the concrete optimizer boundary,
`SleepConsolidator` rejects the live model itself and any candidate parameter or buffer
storage shared with the live model, including shared module instances. It also
verifies that the optimizer only references candidate parameters.

Before the first update it snapshots candidate weights, optimizer state, and
the importance mask. Exceptions, non-finite losses/gradients/weights, and
non-finite optimizer state trigger rollback of those mutable components.
Replay count and total candidate parameter elements are bounded. The policy
enforces UPDATE_CANDIDATE with provenance, actual storage-isolation checks,
rollback availability, and resource bounds; no human approval is required.
Snapshot IDs remain audit metadata, not proof of isolation.

The update path is now protected when invoked through SleepConsolidator.
Direct optimizer mutations elsewhere in the repository are not automatically
covered by this boundary.

The legacy consolidator is not a hippocampal-cortical memory system: it uses a
reward-filtered episodic buffer and cerebellum supervised loss. Its importance
mask is a gradient-square online approximation, not a full Fisher estimate.
These limits remain explicit.

## Sleep pressure

`SleepSignals` contains normalized [0, 1] measurements: experience load,
unconsolidated-memory load, prediction-error load, memory-conflict load,
elapsed-awake fraction, and urgency.

`SleepPressureController` computes a weighted sum and smooths it with an EMA.
A trigger requires pressure to remain above threshold for a configured number
of consecutive observations. High urgency defers sleep; cooldown prevents
repeated triggers. Weights and thresholds are engineering priors requiring
calibration against task-level outcomes.

The caller owns observation cadence and supplies strictly increasing step
indices. No background thread or wall-clock sleep schedule is started.

## Stage schedule

`SleepStageManager` advances through caller-specified durations:
- NREM_SLOW_WAVE — slow-wave-like replay/consolidation window.
- NREM_SPINDLE — spindle-like selective replay window.
- REM — REM-like associative exploration window.

These are scheduling labels, not physiological stage detection. No neural
oscillations, hippocampal sharp-wave ripples, EEG, or neuromodulator dynamics
are generated. REM-like associative recombination remains future work.

## Replay selection

`ReplayMemory` and `MemoryReplaySelector` rank replay metadata by importance,
recency, uncertainty and conflict, with a replay-count penalty. Selection is
deterministic and preserves provenance. The hippocampal tensor replay buffer
uses this selector. The legacy `SleepConsolidator` remains a separate reward-
filtered tuple-buffer path and does not consume these tensor traces.

## Consolidation quality gate

`SleepEvaluationPolicy` compares externally measured baseline and candidate
scores for retention, generalization, interference burden and predictive
calibration. Retention, generalization and calibration are higher-is-better;
interference is lower-is-better. A candidate is accepted only if no metric
regresses beyond its configured tolerance.

This is an evaluation decision only. It does not deploy a candidate, mutate a
live memory store, or implement rollback. The caller must retain the baseline
artifact and promote accepted candidates only through a separate approval
path.

## Not yet implemented

- Versioned episodic/semantic/procedural memory adapters and payload replay.
- Hippocampal-cortical replay/consolidation and teacher/student transfer.
- Synaptic downscaling with protected salient connections.
- REM-like associative recombination and controlled novelty generation.
- Sleep-state neural oscillations or neuromodulator dynamics.
- Automatic scheduling in the daemon or integration into main_agent.py.
- Persistent cycle checkpoints and crash recovery.
- Continual-learning benchmarks for retention, transfer, interference,
  calibration, latency, memory use and energy.

## Validation

Unit tests cover pressure debounce, urgency deferral, cooldown, deterministic
stage transitions, replay ranking/provenance, capacity eviction, slow-wave
stage enforcement, fast-weight state isolation, real legacy consolidator
delegation, snapshot ID guards, and rejection of quality regressions. Synthetic tests validate software contracts only;
they do not establish biological fidelity or cognitive improvement.


## Hippocampal fast-weight episodic replay (incremental implementation)

The runtime now includes `EpisodicTensorTrace`,
`HippocampalEpisodicReplayBuffer`, and `HippocampalReplayRunner`.

- Each trace stores a detached CPU copy of one `[batch, hidden]` input
  embedding plus importance, recency, uncertainty, conflict, creation step,
  replay count and provenance.
- The buffer is capacity-bounded and evicts the oldest trace when full.
- Selection uses the same deterministic metadata ranking and replay-count
  penalty as `MemoryReplaySelector`.
- `HippocampalReplayRunner` permits this operation only in the configured
  `NREM_SLOW_WAVE` stage.
- Replay clones the caller's `HippocampalMemoryState`, then applies the
  existing `HippocampalFastMemory.update()` rule to the clone under
  `torch.no_grad()`. The baseline state and module parameters are checked
  for non-mutation in the report and tests.
- Batch/hidden shape incompatibilities are reported as skipped traces.

This is an actual fast-weight state replay path, not merely metadata ranking.
However, it is still limited to self-associative hippocampal fast weights:
there is no cortical teacher/student transfer, semantic memory consolidation,
temporal sequence replay, reward-conditioned reconstruction, or learned
replay trajectory. It does not mutate the persistent model weights. The caller
must explicitly persist or install the returned candidate state at a safe
runtime boundary.

The buffer currently stores embeddings only. It does not establish semantic
meaning, and provenance is caller-supplied metadata. This is an engineering
approximation inspired by hippocampal replay, not a validated biological
hippocampal replay model.


## Longitudinal sleep-cycle observability

The lifecycle records a bounded history (128 completed cycles by default) and
persists it in lifecycle checkpoints. Each completed cycle records its trigger
step and smoothed sleep pressure, replayed and skipped trace counts, cortical
transfer example/update counts and losses when transfer ran, promotion outcome
and measured promotion-evaluation time when an independent holdout evaluation
ran, plus end-to-end cycle wall-clock duration.

The runtime exposes these aggregates through
`ContinuousBrainLifecycleRuntime.sleep_cycle_metrics`:

- replay success rate over traces actually attempted by replay;
- cortical transfer cycle/example/update totals;
- promotion evaluation count, promotion count/rate and median relative gain;
- cumulative promotion-evaluation time and total/median/mean cycle wall time.

Cycles without an independent holdout are recorded as not evaluated, not as
failed promotions. The history is bounded and checkpoint round-trips preserve
its records. Older lifecycle checkpoints without this field restore with an
empty metrics history.

Wall-clock duration is an operational latency measure only. It is not an
operation count, energy measurement, or hardware-independent compute metric.
The replay success rate measures replay-runner trace handling, not memory
retention or cognitive quality. Retention, generalization, interference and
calibration still require independent benchmark datasets and explicit
evaluation adapters. Adaptive sleep frequency and replay-budget control are
not enabled by these metrics alone; they require validated outcome signals and
separate bounded-control policies.


## Evidence-gated adaptive replay budget

`evolution.adaptive_sleep_control.AdaptiveReplayBudgetController` provides
a bounded replay-count policy, but it is deliberately not wired into the live
lifecycle by default. A caller must supply an independent
`ReplayBudgetObservation` containing baseline/candidate retention,
generalization, interference and predictive-calibration scores, a stable
evaluation protocol and dataset version, a minimum-sized holdout, and explicit
training/holdout provenance. Overlapping provenance is rejected.

The controller requires three consecutive accepted evaluations with a
material quality gain before increasing replay count, and two consecutive
quality regressions before decreasing it. Both changes are bounded by the
configured minimum/maximum and adjustment step. A protocol or dataset-version
change resets the evidence streak. Evaluation IDs cannot be reused while
present in the bounded history. Controller state is checkpointable and
configuration-version checked.

This policy changes replay count only. It does not change sleep frequency:
quality correlation alone does not establish that changing cycle cadence
causes better retention or generalization. Runtime integration should wait
until benchmark adapters produce reproducible, leakage-resistant outcomes.
Synthetic unit tests validate controller contracts, not cognitive benefit or
biological fidelity.
