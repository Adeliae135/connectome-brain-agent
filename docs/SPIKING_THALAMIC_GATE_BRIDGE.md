# Opt-in fixed spiking sensory-fusion boundary

## Status and scope

This is an **unqualified research interface**, not a replacement for the
existing agent or a physiologically fitted thalamus. It establishes one
explicit numerical bridge from the existing encoded-sensory projection and
validity contract to the prepared AdEx circuit and back to a fused feature
vector. The default `ThalamusAttentionGate.forward`, agent `step`,
text/language path, daemon, CLI, optimizer, and model configuration remain
unchanged. Neither live sensor capture nor action execution is called by
the new interface.

The bridge does not claim human-like attention, learned gating,
generalization, biological relay firing, efficiency improvement, or a
validated empirical H01/HCP circuit. Only manufactured bounded CPU input
fixtures are appropriate at this stage.

## Explicit wiring

Two APIs are opt-in:

- `SensoryAgentCoordinator.project_signals_through_spiking_gate` takes
  already encoded signals and uses the coordinator's existing active encoder
  ID/version, vector, projection and validity checks. It refuses attached
  projection plasticity. It never calls capture, agent `step`, top-down
  publication, sleep or action interfaces.
- `ThalamusAttentionGate.forward_spiking` accepts model-width channel
  embeddings and an explicit validity mask, an evaluation-mode thalamus,
  an injected `FixedSpikingThalamicGate`, a caller-owned session identifier
  and optional caller-owned state. It returns a named
  `SpikingGateResult`, not the legacy three-tuple.

For each valid screen, camera or audio channel, use the existing projection
weights, concatenate masked projections and evaluate the existing ANN
attention logits. Convert the masked baseline probability to a constant
engineering current in pA:
`offset_pA + gain_pA * baseline_probability`. This conversion is a declared
model assumption, **not** a measured correspondence between latent
activations and neuronal currents. Each channel receives an independent
small fixed recurrent circuit snapshot through
`prepare_fixed_circuit(config, profile="reference")`. No native profile,
learning rule, fallback, optimizer, shared mutable neural state or parameter
promotion is selected. Each circuit receives the same declared window
length and neuron-wise current for that channel. Native spikes are binned
using the existing `spikes_to_rate` contract and averaged over the
channel's circuit neurons. Normalize the three rates over the valid
channels, then weight and sum the actual projected vectors. This
normalization is external engineering competition, not a neural mutual
inhibition model. The result contains the baseline probabilities for
matched comparison; they are **not** substituted for zero firing.

An absent channel is not projected, inspected or simulated, and it has no
positive output weight. The opt-in softmax masks absent logits with negative
infinity, including when an observed logit equals the finite minimum of its
dtype. This assures zero absent probability in the current encoder as well as
final fusion; the unchanged legacy forward retains its historical arithmetic.
Its last state/clock is paused until the next
valid observation. An internal zero placeholder only reserves its masked
projection slot; it is neither a sensor observation nor an AdEx drive.
Absent channels cannot influence another channel through the recurrent
graph because each has its own circuit. The first version processes one
session and one row per call. A lack of any observations returns
`NO_VALID_MODALITY` without simulation. All-zero observed firing returns
`NO_SPIKE_RATE`, with no fused feature or weights. Observed silent
circuits still advance their native clocks; absent circuits do not.
There is no silent fallback to attention from the old gate. A caller may
choose to inspect this abstention; this interface does not drive an action.

## State and compatibility contract

The caller explicitly supplies a small
`HeterogeneousCircuitConfiguration` with a synthetic source SHA-256
matching its provenance fingerprint. The digest binds the *declared*
fixture, not an independently verified dataset; this API must not be used to
mislabel an empirical source. The bridge validates and privately snapshots
the graph and binds three separate native provenance fingerprints derived
from the source and ordered channel names. Fixed CPU FP32/FP64, at most
16 neurons, 256 edges, 16 delay steps, 1–64 outer steps per observed window,
0.05–1.0 ms integration step, 1–8 substeps, a bounded 0–5,000 pA
current mapping, and at most 4,096 hidden features are engineering scope
limits, not biological criteria.

`SpikingGateState` holds one explicit session identifier, one binding
fingerprint and three ordered native circuit state slots. An empty slot
has clock zero. For each observed window the corresponding native clock
alone advances by the configured step count. Turn counts and physical
simulation time are distinct. A call with a wrong session, invalid input,
graph/clock mismatch, invalid output or failure in any channel raises
without advancing the caller's supplied state. Returned native states,
including paused channels, are independent copies.

The gate's `to_sections(state)` and
`from_sections(sections, session_id=...)` use a versioned nested
primitive/tensor envelope compatible with existing portable checkpoint
sections. The manifest binds the profile, ordered channel names, source
and graph fingerprints, neuron IDs, dtype, integration clock, window,
current mapping and absence policy. Each channel state is checked by
the native `HeterogeneousCircuitState` serializer, including configuration
and neuron fingerprints, voltage/adaptation, conductance and pending-event
queues. Missing or unexpected keys, reordered channels, inconsistent
time, swapped native channel states, nonfinite or shape/dtype/device-invalid
values, overlapping tensor storage (including distinct storage objects backed by
intersecting external byte intervals), and mismatched SHA-256 integrity digests
are rejected. Restore produces a staged, independently allocated state;
it does not mutate an active session. This checksum is integrity, not
authentication. The outer A model/encoder weights are not part of this
B-state capsule; callers must separately restore their matching A weights.
No daemon or lifecycle checkpoint default is changed.

## Validation and next milestones

The tiny independent test fixture constructs two invented AdEx neurons,
two signed conductance edges, a four-step window and deterministic
thalamic projection/attention weights. It compares native checkpoint
contents and rates against the unprepared heterogeneous reference,
checks that the circuit-derived fusion differs from the baseline when
only one valid circuit spikes, and exercises explicit absence/abstention,
interleaved session isolation, exact continuation after serialized restore,
checkpoint corruption, swapped channels, aliased storage, failure atomicity,
graph snapshot integrity, and the existing encoded-sensory coordinator.
The independent static review required two additional adversarial test groups:
finite-minimum valid logits with absent slots and partially overlapping
frombuffer tensor storage with distinct pointers, with adjacent-storage
acceptance control. It checks unchanged legacy outputs/model parameters with and without
the opt-in call. The test does not instantiate a full agent, train a
model, perform a benchmark, or read actual data.

At preparation time the existing Dot cloud interpreter had no Torch or
pytest installed. The revised sources and ten Torch fixture groups are compiled and reviewed for
the exact repository baseline; the Torch-dependent numerical fixtures
must run in the normal Torch-equipped CI. No numeric result is claimed
until that verification. Do not report successful neural training,
throughput or biological validation based on syntax checks.

Only after the direct numerical and compatibility gates pass should a
separate, explicitly registered offline agent step consume this fused
result downstream; keep the existing default unchanged. Before any
learned or live integration, compare selected-input accuracy, coverage,
latency and memory with the unchanged ANN gate and matched fixed controls
on held tasks; preserve negative and abstaining outcomes. The lifecycle
can then bind versioned gate sections to the same session under its
existing checkpoint boundary, with independently staged restores and
explicit turn-to-channel-clock handling.
