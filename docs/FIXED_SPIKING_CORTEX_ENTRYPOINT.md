# Explicit fixed-spiking sensory-to-cortex entrypoint

## Status and scope

Source-only v3 candidate against main 67451220b1df97785713b0de6c4ef4c2632c85a2.
The existing fixed bridge (#638) projects caller-supplied encoded signals into
three ANN channels, drives a small genuine fixed AdEx circuit per valid
channel, then uses measured firing rates to weight the projected vectors. Its
existing coordinator stops at this fusion. The disabled transfer evaluator
(#641) is not enabled, amended or executed here.

New explicit method on the real FullConnectomeAGIAgent:

    result = agent.step_encoded_spiking(
        coordinator, manufactured_encoded_signals,
        circuit_gate=reviewed_fixed_gate,
        session_id="independent-offline-session",
        continuation=previous_result.continuation,  # omit on first call
    )

This is an **offline research representation pass**, not the normal policy
step. The caller constructs the already existing coordinator, fixed gate and
small CPU FP32 model, all in evaluation mode. Require CPU default device, float32 default dtype,
CPU autocast disabled and no reduced FP32 precision selection. The bridge
checks these settings; it does not modify global precision flags. On the
new per-backend PyTorch API it rejects reduced global and available oneDNN
backend/matmul/convolution/RNN settings, including non-IEEE overrides; on
the legacy API it requires highest matmul precision. The checked precision
settings and oneDNN enabled flag are bound across calls. No claim is made
about every floating-point environment control, backend implementation,
threading configuration or cross-platform bitwise parity. No live capture; no encoder
invocation; no raw data. Use only a reviewed manufactured fixed circuit and
fabricated vector signals with registered descriptors. The existing gate
verifies circuit source/config/session and numeric native state. The new
entrypoint additionally bounds hidden width to 64, eight experts per
hemisphere, 500,000 selected module-state tensor entries, and at most
three signals with distinct channels, at most one input per supported
channel. Input vectors must already be finite detached CPU FP32.
There is no optimizer, projection plasticity, top-down learning runtime,
sensor capture, action, critic, world-model update or proposal path.
Calling normal step()/process_text_sequence(), daemon, lifecycle, config
and checkpoint schema is unchanged. Nothing selects the new method
automatically and it is not the default fusion behavior.

READY uses the native fixed gate's actual fused tensor directly as input to
the existing oscillator, one real cortical pass (modulator, two hemispheres,
session-local router/glial/fast hippocampal state) and volume field. The
sensory-surprise scalar compares successive raw fusion results, not a stale
post-cortical hidden vector or a hypothetical action forecast. This single
bounded representation pass deliberately omits the legacy policy's
idle/cerebellar routing, variable recurrence, value scoring, action proposals,
text injection and associative-memory integration. Do not describe it as
a drop-in equivalent to the complete normal step. Existing model parameters
and external learning runtimes are not changed. The ANN's caller-owned
fast-memory/router/glial state can update in the one cortical pass; this is
not SNN synaptic plasticity.

NO_VALID_MODALITY and NO_SPIKE_RATE return explicit absence of cortical/field
output, not an ANN baseline, zero fake input or no-op feedback. SNN native
state may advance for observed zero-rate windows; absent channels pause
according to #638. ANN state is copied without advancing on both abstentions.

## State, checkpoints and test boundary

The continuation is an in-memory, caller-owned object for the same session
and same agent/coordinator/gate objects and selected modules. It contains
native SNN state, previous raw fusion, oscillator state and explicit cortical
state. Shape/dtype/device/finiteness and all-or-none ANN state are validated
and cloned. Native gate validates its own state binding, clocks and storage.
Selected tensor-state and scalar-setting digest detects changed weights or
configuration across calls. The exact sensory registry and stream-runtime object identities and
registered encoder and projection identities for the four supported
modalities (including absent modalities) are also bound. Unrelated,
unsupported encoder registrations are outside this bridge binding. A supported encoder
must have an exact corresponding projection of matching vector width. The
registry's full declared EncoderDescriptor values are copied into immutable
primitive records, including modality, identity, version, dimension, vector
kind, normalization, temporal stride, coordinate frame and units. A version
or coordinate change, a replacement encoder even with the same descriptor,
or an unsupported registration/projection change cannot continue the stream;
this includes no-input calls. The caller must configure the projections for
the active encoders before starting the first call or explicit SNN-only reset.
The bridge never encodes; arbitrary private implementation state of an encoder
outside its declared descriptor is not hashed. Metadata strings are limited
to 512 characters each, coordinate frames to 16 axes and temporal stride to
a positive signed 63-bit range. Inputs are matched to active encoder identity
and version. The selected tensor/configuration digest and object identities
are compared again before returning a continuation.

This is not authentication, protection from malicious Python or a complete
runtime/configuration fingerprint. Use a serialized trusted caller, unchanged
module behavior/configuration and no concurrent capture, learning, global
precision change or model/encoder replacement. Persistent changes detected
at entry or exit are refused; a caller must not mutate then restore state
mid-call. Errors do not publish a continuation. The existing audited modules
should not mutate selected parameter/buffer state; the digest is a detector,
not a rollback mechanism if arbitrary external code changes model or registry
state or global execution settings.

Native SNN state can already be exported with gate.to_sections and restored
with gate.from_sections into a newly prepared exact gate/session. To explicitly
restore **only** the SNN component, supply initial_gate_state instead of
continuation; prior ANN state resets. This is intentionally NOT restoration of
the full hybrid state. In-memory continuation binds object identity and is
not a portable serialization format. Full hybrid checkpoint support requires
independently bound model/coordinator parameter/config/source pins, all
native gate sections, previous raw fusion, SSM and complete cortical state,
same session/role/clock, actual receipt sequence, and staged validation
before publication. Do not put SNN state silently into existing daemon
checkpoint or reuse a different gate/encoder/model state.

Thirteen prospective manufactured test methods instantiate real small cortical/fixed
gate modules on a shell of the exact agent class. They do not instantiate the
full data-loading constructor, call stream capture, use real sensory data or
train. They compare actual entrypoint against direct numerical fixed fusion
and actual cortical components, verify silence/absence, gate clocks, caller
state retention and explicit SNN-only restore, reject wrong binding/metadata,
and fail after ANN stage without publication. Additional tests exercise real
CPU autocast and reduced/default precision refusal before gate dispatch,
using a scoped default-device context and one bounded disposable child
interpreter for mutable backend precision flags (no parent-process change),
encoder replacement and descriptor mutation on an idle continuation,
registry/projection mismatches, and midpass changes refused before publication.
Only syntax plus six private standard-library contract checks (actual pinned
backend-neutral descriptors and mocked precision/linear APIs) have been
executed on the current Dot; Torch is not available. No numerical test pass,
3OS CI, actual full agent pipeline, biological integration, speed/energy or
generalization is claimed. Require independent review, actual 13 additional
passing normal CPU tests on Windows,
Linux and macOS with no extra skips, and complete exact source/import
closure review before merge. No manual benchmark dispatch. The selected
source pins are not the full import closure.

## Subsequent opt-in learning-specific research phase (not implemented)

Do not toggle plasticity in FixedSpikingThalamicGate: it deliberately
rejects configurations with plasticity (including excitatory budgets).
The existing execution layer already exposes
core.execution.learning_execution.prepare_learning_circuit, reference profile,
and PreparedLearningCircuit. It supports pair local STDP or delayed
three-factor STDP via the exact configuration; reward mode requires finite
[time,batch] modulator tensor matching native dtype/device. Start with a
**separate small opt-in learning adapter** using independently selected and
pinned synthetic source/configs, per-channel native state and explicit
delayed-three-factor parameters. Never reinterpret a fixed-gate checkpoint
as a learning checkpoint: all learned weights, arrival/post traces,
signed eligibility, delayed-spike history, conductance, voltage/adaptation
and pending rings must be independently validated, cloned and bound to its
learning config and channel/session provenance. Exact export/restore and
input immutability are required before promotion.

Preserve the actual reference update order, not an invented rule: integrate
due conductance slots and clear due ring; integrate heterogeneous AdEx
and emitted spikes; project emitted events with the current pre-update
weights into delayed-arrival rings; update local arrival/post/history
and eligibility, then weight change from the signed modulator if applicable;
finish and validate every intermediate state, publish only complete native
checkpoint. A weight change cannot retroactively alter already queued
events. The zero-reward path still evolves eligibility while leaving checked
weights unchanged; it is not identical to fixed inference state.

The current MotorActionExecutor only queues/inertly describes proposals,
and BrainDaemon writes previous prediction before executor result; idle
and no-go are not evidence of executed commands. No reward may be created
from a proposal, critic score, silence, missing sensor or nonnegative sensory
prediction error. Start with a separate explicit fabricated experience
actor that confirms applied action and aligned resulting observation, and a
task-defined signed outcome signal; bind session, source/encoder/sequence,
physical requested/applied action, observation, proposal identity, logical
clock, reward identity/role and grant. Absent/rejected/mismatched/held/
duplicate/stale receipts cannot yield nonzero learning. No external action
or user data. Initial windows evolve only zero-modulator eligibility. A
confirmed later receipt may be applied exactly once at a prospectively
specified offset of the next actual valid observed channel window, if its
clock and eligibility provenance match. No retrospective replay, fake input,
synthetic no-op or fabricated observation to force reward timing. If no
aligned eligible future window, report missing support/abstain; do not inject
a reward at an arbitrary clock. The precise window schedule, eligibility
decay and scaling, bounded signed reward range and update ledger require
separate prospective review and tests.

Prepare fixed, learning-zero-reward, learning-correct-reward and
shuffled/wrong-reward arms with same initial neuron/graph/current geometry,
identical presented accepted receipts, masks, timing, fixed seeds and
held tasks. Include separate pair-STDP only as diagnostic if configured;
its update semantics are different from delayed reinforcement. Compare
initial forward parity, exact fixed-vs-zero weights (actual eligibility has
different state), effect of signed reward and held prediction/task loss,
no accidental reward on absence, prior task retention after adaptation,
checkpoint restart/reset parity, no cross-session sharing, unsupported
controls/negative outcomes. Report each denied receipt and coverage.
Order: finish/review this fixed source interface and regressions first;
freeze tiny local-learning fixture contracts and matched controls;
independently test native exact update order/restore/zero/negative cases;
only then propose actual bounded prospective learning evaluation with
legitimate resource controls and separately admitted receipts. No current
full model training or SNN learning evaluation is authorized by this
candidate. Keep all prior disabled protocols and gates unchanged.
