# Sleep-Inspired Runtime Foundation

## Purpose and boundary

This is an engineering workflow inspired by selected sleep functions, not a
biological sleep simulator, EEG/REM classifier, or claim of consciousness.
Stage labels are marked as "like" because the scheduler is deterministic and
caller-configured.

The first version provides sleep-pressure estimation, trigger debounce and
cooldown, stage scheduling, priority-based replay selection, and post-process
quality evaluation. It does not read or mutate the live agent model or memory.

## Trigger policy

SleepSignals contains normalized [0, 1] measurements: experience load,
unconsolidated-memory load, prediction-error load, memory-conflict load,
elapsed-awake fraction, and urgency.

SleepPressureController computes a weighted sum and smooths it with an EMA.
A trigger requires pressure to remain above threshold for a configured number
of consecutive observations. High urgency defers sleep; cooldown prevents
repeated triggers. Weights and thresholds are engineering priors requiring
calibration against task-level outcomes.

The caller owns observation cadence and supplies strictly increasing step
indices. No background thread or wall-clock sleep schedule is started.

## Stage schedule

SleepStageManager advances through caller-specified durations:
- NREM_SLOW_WAVE — slow-wave-like replay/consolidation window.
- NREM_SPINDLE — spindle-like selective transfer window.
- REM — REM-like associative exploration window.

These are scheduling labels, not inferred physiological stages. No neural
oscillations, hippocampal sharp-wave ripples, EEG, or neuromodulator dynamics
are generated.

## Memory replay

ReplayMemory contains metadata only; payload retrieval remains the memory
adapter's responsibility. MemoryReplaySelector ranks items by importance,
recency, uncertainty and conflict, with a replay-count penalty. Selection is
deterministic and preserves provenance. It does not replay, rewrite, merge,
or delete memory payloads.

A future replay executor should resolve selected IDs through a versioned
adapter, preserve payload/version provenance, run in an isolated candidate
workspace, and retain the original snapshot until evaluation passes.

## Consolidation quality gate

SleepEvaluationPolicy compares externally measured baseline and candidate
scores for retention, generalization, interference burden and predictive
calibration. Retention, generalization and calibration are higher-is-better;
interference is lower-is-better. A candidate is accepted only if no metric
regresses beyond its configured tolerance.

This is an evaluation decision only. The module does not deploy a candidate,
mutate the live memory store, or implement rollback. The caller must retain
the baseline artifact and promote accepted candidates only through a separate
approval/deployment path.

## Not yet implemented

- Actual episodic/semantic/procedural memory adapters and payload replay.
- Hippocampal-cortical replay/consolidation algorithms.
- Synaptic downscaling with protected salient connections.
- REM-like associative recombination and controlled novelty generation.
- Sleep-state neural oscillations or neuromodulator dynamics.
- Automatic scheduling in the daemon.
- Persistent cycle checkpoints and crash recovery.
- Continual-learning benchmarks for retention, transfer, interference,
  calibration, latency, memory use and energy.

## Validation

Unit tests cover debounce, urgency deferral, cooldown, monotonic step indices,
deterministic stage transitions, replay ranking/provenance, and rejection of
quality regressions. Synthetic tests validate software contracts only; they
do not establish biological fidelity or cognitive improvement.
