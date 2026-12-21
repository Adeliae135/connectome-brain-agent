# Consciousness-Like Architecture Research Track

## Purpose and epistemic boundary

This document adds a research track for mechanisms associated with conscious
access and integrated cognition. It does **not** assert that implementing these
mechanisms creates subjective experience, sentience, or phenomenal
consciousness. There is no accepted engineering test that can establish such
experience in an artificial system.

The engineering target is narrower and testable: build a persistent,
recurrent, multimodal cognitive architecture with global information access,
selective attention, self-state estimation, metacognitive monitoring, and
closed-loop interaction. Report these as functional capabilities, never as
proof of subjective experience.

## Theoretical lenses (not settled facts)

The architecture should support competing hypotheses rather than hard-code one
theory as the answer:

- **Global Neuronal Workspace (GNW):** test whether selected representations
  become globally available to otherwise specialized subsystems through a
  capacity-limited broadcast mechanism.
- **Recurrent Processing:** test whether local and long-range feedback improves
  perceptual stability, integration, and resistance to masking or interruption.
- **Predictive Processing:** test whether hierarchical predictions and
  prediction errors improve state estimation and action-conditioned learning.
- **Integrated Information Theory (IIT):** treat integration/irreducibility
  measures as theory-specific research metrics, not a universally accepted
  consciousness detector. Avoid claiming that a high score proves experience.

These approaches are related but not interchangeable. Experiments must state
which theory motivates each hypothesis and what observation could falsify it.

## Functional architecture

### 1. Modality-specific sensory pathways

Each input pathway must preserve source, timestamp, sequence, sampling
parameters, validity, and confidence. Vision, screen, microphone, system audio,
and language should have separate encoders before fusion. Missing or invalid
inputs remain explicitly missing; they must never be replaced with zero vectors
or random projections and then treated as observations.

### 2. Temporal binding and recurrent integration

Introduce a shared event-time representation with bounded windows, explicit
clock domains, late/out-of-order packet handling, and modality-specific
availability masks. Recurrent processing should allow selected information to
be revised by later evidence. Evaluate latency and temporal-binding error.

### 3. Attention and global workspace

A workspace should be a capacity-limited, competitive state rather than a
simple concatenation layer. Candidate contents may include perceptual events,
memory retrievals, goals, prediction errors, and language concepts.

A candidate implementation should expose:
- candidate representations and their provenance;
- competition scores and the selected item(s);
- broadcast recipients and per-recipient delivery status;
- workspace persistence/decay and interruption behavior;
- explicit capacity and scheduling policy.

The workspace must not become a single hidden vector that silently erases
modality identity or uncertainty. Specialized systems should retain their own
local state while receiving selected broadcast content.

### 4. Persistent self/world state

Maintain distinct but interacting state estimates:
- **World model:** estimated external entities, events, dynamics, and uncertainty.
- **Self model:** the agent's own current computational state, active goals,
  available tools, action history, limitations, and confidence.
- **Body/interface model:** available sensors and effectors, their permissions,
  health, latency, and observed consequences.

The self model is an internal operational model, not evidence of a self or
subjective identity. It must be updated from actual tool outcomes rather than
self-generated claims.

### 5. Metacognitive monitoring

Track confidence, uncertainty, evidence coverage, prediction error, and
known failure modes. Permit abstention and requests for additional evidence.
Evaluate calibration and whether confidence changes appropriately after
contradictory observations.

### 6. Memory and continuity

Separate working, episodic, semantic, and procedural memory interfaces. Record
event time and provenance. Test whether memories causally influence later
decisions, whether they can be corrected, and whether consolidation preserves
important information without uncontrolled interference.

### 7. Motivation, goals, and action feedback

Represent explicit goals, priorities, and resource constraints. Action selection
must be based on predicted outcomes and observed feedback. Consequential
external actions remain permission-gated, auditable, cancellable, and default
to dry-run until separately validated.

## Experimental programme

Each mechanism requires a baseline, ablation, held-out tasks, and reproducible
configuration.

| Hypothesis | Experiment | Required controls |
|---|---|---|
| Global broadcast improves cross-task availability | Make a selected visual/audio event available to memory, planning, and language tasks | Local-only routing; unrestricted broadcast; random broadcast |
| Recurrent feedback improves perceptual stability | Mask, interrupt, or gradually reveal sensory sequences | Feed-forward encoder; recurrent model with feedback disabled |
| Temporal binding improves event association | Present synchronized and deliberately offset audio/video events | Single-modality; shuffled timestamps; fixed-window baseline |
| Self-state tracking improves reliable agency | Change tool availability, permissions, or action outcomes mid-task | No self-state model; stale self-state; oracle state |
| Metacognition improves abstention | Evaluate ambiguous and out-of-distribution inputs | Uncalibrated confidence; always-answer; random abstention |
| Memory continuity improves adaptation | Interrupt tasks, restore checkpoints, and test delayed recall/transfer | No memory; reset memory; shuffled episode provenance |

Metrics should include task accuracy, cross-modal association accuracy, temporal
alignment error, broadcast latency, workspace occupancy, calibration error,
selective risk/coverage, memory retrieval precision/recall, retention, transfer,
and action recovery. Report compute and intervention budgets.

No single metric, including an information-integration score, is sufficient to
infer subjective experience.

## Implementation sequence

1. Finish reliable raw sensor packet capture and explicit encoder contracts.
2. Remove unvalidated random-feature projections from default execution paths.
3. Train and evaluate modality-specific encoders with self-supervised and
   task-grounded objectives; pretrained models may serve as disclosed baselines.
4. Add timestamp-aware multimodal windowing and missing-modality handling.
5. Implement a capacity-limited global workspace with inspectable competition
   and broadcast traces.
6. Add persistent self/world state and metacognitive calibration.
7. Integrate memory and action feedback, then run ablations and held-out tests.
8. Compare predictions of GNW, recurrent-processing, predictive-processing,
   and other selected theories without assuming any one is settled.

## Current implementation status

As of this research track's creation:
- The repository has neural dynamics, conductance synapses, STDP, recurrent
  population, checkpoint, sensor packet, and encoder-interface foundations.
- A trained vision/audio encoder is not yet present.
- The daemon's default CLI must not treat random projections as perception.
- A global workspace, operational self model, and calibrated metacognitive
  subsystem are design targets, not completed capabilities.
- No evidence of subjective experience is claimed.
