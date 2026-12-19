# Biological Learning Architecture and Credit Assignment

## Purpose

This research track investigates learning mechanisms inspired by biological
synaptic plasticity. It retains gradient-based learning as a baseline and
engineering tool while testing whether local synaptic mechanisms can support
useful representation learning, temporal association, delayed reward, memory,
and transfer.

The goal is not to remove backpropagation as an article of faith. The goal is
to measure which learning capabilities can emerge from local activity,
recurrent dynamics, eligibility traces, and modulatory signals, and where
gradient-based optimization remains more effective.

Biological plausibility is not established merely by using spikes or removing
gradients. Every method must state its local information boundary, learning
signal, update equation, stability controls, and empirical limitations.

## 1. Learning principles

### Hebbian and anti-Hebbian plasticity

A synapse changes according to correlations between pre- and post-synaptic
activity. Unconstrained Hebbian updates can cause runaway potentiation, so
normalization, weight bounds, inhibitory control, or homeostatic mechanisms
must be evaluated alongside the learning rule.

### Spike-timing-dependent plasticity

Pair-based STDP uses the relative timing of pre- and post-synaptic spikes.
The implementation must make trace decay, simultaneous-event ordering,
weight bounds, batch independence, and event transmission semantics explicit.
Triplet or rate-dependent variants should be separate models rather than
silent modifications of the pair-based rule.

### Eligibility traces

A synapse maintains a decaying state representing recent activity that may
become relevant to a later outcome. An eligibility trace is not itself a
reward signal; it provides a temporal bridge between local activity and a
delayed modulatory event.

A generic conceptual form is:

[
rac{de_{ij}}{dt} = -rac{e_{ij}}{	au_e} + F(x_i, y_j)
]

where (e_{ij}) is the eligibility state, (x_i) and (y_j) represent
pre- and post-synaptic activity, and (F) is a declared local coincidence
rule. The exact rule must be selected and tested rather than assumed.

### Three-factor learning

A third factor modulates local eligibility. A simplified update is:

[
Delta w_{ij} = eta , M(t) , e_{ij}(t)
]

where (M(t)) is a modulatory signal, such as a reward prediction error, and
(e_{ij}) is the synapse's eligibility. The sign, scale, delay, baseline, and
normalization of (M(t)) must be specified. Dopamine biology is richer than a
generic scalar reward, so this equation is an engineering abstraction.

### Homeostatic plasticity

Homeostatic mechanisms regulate activity and stability over longer timescales.
They should be measured for their ability to prevent runaway firing or weight
saturation without suppressing useful task learning. Excitatory/inhibitory
balance is a measurable network property, not a fixed universal ratio.

### Predictive and local-error learning

Predictive coding and related local-error approaches should be explored as
alternatives or complements to global gradient propagation. Their objectives,
settling dynamics, feedback pathways, and convergence conditions must be
documented. A local prediction error should not be described as biologically
equivalent to a known neural teaching signal without evidence.

## 2. Credit assignment problem

Local plasticity naturally captures local correlations, but long-horizon tasks
require determining which earlier synapses contributed to a later outcome.
This is the central challenge for a learning system that does not use
end-to-end backpropagation.

The initial experimental ladder is:

1. Immediate association with local Hebbian/STDP rules.
2. Short-delay association with decaying eligibility traces.
3. Delayed reward with three-factor modulation.
4. Multi-step sequences with distractors and intervening events.
5. Continual learning across task changes, measuring retention and transfer.
6. Action-conditioned learning where predicted and observed consequences
   provide the modulatory signal.

Use tasks with known causal structure before applying the methods to raw
multimodal streams.

## 3. Fair comparison protocol

Every task should include, where applicable:

- Fixed-weight and random-weight controls.
- Local Hebbian/STDP baseline.
- Eligibility-trace plus three-factor learning.
- Predictive/local-error learning.
- Conventional backpropagation baseline.
- A hybrid baseline with gradient-trained sensory front end and local
  recurrent/plastic core.

Match parameter count, data exposure, number of interactions, compute budget,
and evaluation splits as closely as practical. Report unavoidable mismatches.
Include shuffled reward timing and random-label controls.

Measure held-out task reward/accuracy, sample efficiency, reward-delay tolerance,
retention, interference, transfer, firing-rate distributions, E/I balance,
weight saturation, noise robustness, wall-clock time, memory, and energy/task
where reliable.

## 4. Runtime and checkpoint requirements

Learning mechanisms must be backend-neutral and use explicit update/state
contracts. They should integrate with the existing neural runtime without
depending on a particular CUDA, MPS, or CPU implementation.

Portable checkpoints must include all state required to continue learning:
synaptic weights, pre/post traces, eligibility traces, modulatory state,
homeostatic state, pending events, logical step, and relevant configuration
fingerprints. Restore must reject incompatible topologies or learning
parameters. Interrupted and uninterrupted runs must produce equivalent
subsequent state within declared numerical tolerances.

A no-learning mode and deterministic replay fixtures are required for every
experiment.

## 5. Implementation sequence

1. Generic eligibility-trace state and update API.
2. Three-factor reward-modulated STDP with explicit delayed-reward semantics.
3. Small delayed-credit benchmark tasks and matched backpropagation baselines.
4. Homeostatic plasticity and long-run stability experiments.
5. Local predictive-coding learning in a bounded recurrent circuit.
6. Sensory representation learning only after reproducible unimodal encoder
   baselines and held-out validation exist.
7. Hybrid learning and per-subsystem method selection based on measured
   capability and cost.

## 6. Scientific boundaries

- STDP is one family of plasticity mechanisms, not a complete theory of
  biological learning.
- A reward-modulated local rule is not automatically equivalent to biological
  dopamine signaling.
- Predictive coding is a family of models with unresolved implementation and
  empirical questions.
- Backpropagation is not biologically faithful in its standard form, but it
  remains a useful engineering and performance baseline.
- Better benchmark scores do not by themselves establish human-like learning,
  intelligence, consciousness, or subjective experience.
