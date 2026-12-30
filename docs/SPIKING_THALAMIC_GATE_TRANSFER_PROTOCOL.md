# Spiking sensory fusion — frozen fabricated transfer protocol

**UNEXECUTED.** A separate additive evaluation candidate for the opt-in
spiking sensory-fusion gate. The prerequisite gate revision was merged at
`704131dd2c8ac7a7bf77cbc9bd8a4bad6622d9b5`; the transfer experiment itself is not admitted.
No held predictions, utility metrics, performance samples, learning or
biological results have been produced. The public evaluator entry point
returns metadata only; its numerical entry point unconditionally refuses.

## Pre-outcome protocol amendment and implementation boundary

The archived V1 registration below is retained unchanged. An independent
review identified two adapter defects before any score: finite-minimum
masked logits could allocate mass to absent channels, and overlapping
external-buffer tensor storage with distinct pointers could be admitted.
The corrective V2 candidate replaced the mask with negative infinity in
the opt-in path alone and checked storage byte intervals. Ten actual Torch
fixture methods superseded the eight-fixture initial admission count.
All other preregistered architecture, invented circuit, current map,
input/label schedule, arms, thresholds, resource caps and interpretation
remain frozen. The legacy gate and coordinator's previous methods are not
changed by this evaluation.

Protocol text SHA-256: `f499ca192bd78b4b3d9b9e64fe8c582f8c81b750f955df93e245c6ef6e1a61f3`.
Pre-outcome amendment receipt SHA-256: `78e74f23cee2bde89bdaee08a2794c68e7eda6f09252d795e574426478ca0269`.
Gate implementation blob: `d115c7710193204a33206a4abb10169e8cdb9f5c`.
Gate fixture blob: `e1d5314be0db7f0b4ebcb0fd562e2fd22b845711`.

The label-independent cases module emits separate immutable input records
and evaluator-only target records, with exact ordered packet identities
and two seals:

- Inputs SHA-256: `cb43fef5966b615c3a8b9e64909ac0a8a5a8a44b09aac230389bbfa639450819`.
- Targets SHA-256: `6190b3413278267cac39bb9b90336fe03ba20fd8aa4b30d17634c46bd7838e43`.

The five-arm driver contains the real legacy thalamic fusion, actual
opt-in prepared gate, same gate reset each window, zero-conductance
persistent gate, and deterministic EMA control. The optional numerical
driver is disabled pending separate admission. It verifies fixed
model/encoder/sequence identity, current repository source pins, each
session's native graph and clock binding, explicit absent-lane pause
behavior, independent normalization and unchanged A parameters. The
checkpoint test path binds A tensors/descriptors and the exact input
prefix around the already versioned B-native capsule; restore is staged
into a fresh local adapter, not the live daemon. Timed calls exclude
verification overhead outside the actual gate; independently observed
native simulation calls and complete numerical state digests are part of
the correctness receipt. The correctness observer is never used inside
latency samples. Missing or failed cases are not silently dropped.

## Metadata-only receipt and resource accounting

| Family | Scheduled ticks | Supported | Unavailable target | Deliberately ambiguous | Valid B channel windows |
|---|---:|---:|---:|---:|---:|
| Stable | 48 | 48 | 0 | 0 | 144 |
| Glitch | 48 | 48 | 0 | 0 | 144 |
| Switch | 48 | 48 | 0 | 0 | 144 |
| Absence | 48 | 36 | 12 | 0 | 96 |
| Ambiguity | 48 | 0 | 0 | 48 | 144 |
| Total per arm | 240 | 180 | 12 | 48 | 672 |

Six absent ticks carry no observation. Deliberately ambiguous trials are
24 pairs of identical observations and opposite evaluator labels.
Glitch/switch have 12 challenge ticks each, not 12 independent subjects.
No correctness or performance counts are implied by metadata.

Per successful continuous B arm, the preset continuity checks use
another 112 valid channel windows (64 across three round-trip episodes,
48 across the interleaved pair). All three B arms have 200 timing-window
requests plus one three-channel warmup. The maximum planned total for
the three B arms is therefore 2,849 valid channel requests, 11,396
independently advanced native steps, and 22,792 neuron-step updates
(counting two neurons per request). These are exact design counts, not
FLOPs, wall-clock rates or measured resource usage. Existing immutable
prepared gate states are kept per session; there is no large model or
actual data. Arm and global wall limits are enforced cooperatively in
the candidate; a future independent admitted hard process boundary must
still enforce the whole launch to exit, including receipt serialization.
No automatic retries or paid substitution.

The eleven evaluator tests are metadata-only and manufactured
accounting/schema/control/provenance/recovery stubs: the original eight
plus three prospective receipt/recovery regressions. They do not
construct a Torch model, invoke numerical simulation, evaluate held
predictions, or measure gate latency. The ordinary evaluation package
initializer may import Torch before these tests; the earlier no-Torch
receipt was from an isolated file-source harness with a manufactured
package shell, not a normal package import or a proof of import closure.
Prior bridge V2 numerical tests are distinct. CI success of this
evaluator's small tests must not be reported as transfer performance.

## Second pre-outcome amendment: exact checkout and import provenance

The first transfer source candidate remains archived. The 33 selected
historical/compatibility blob pins are useful invariants, **not** a
complete eager/transitive import inventory. In particular, importing
`evaluation` executes its initializer before worker preflight; a
standalone fixture bypassing that initializer establishes only local
source/metadata behavior. It cannot establish the actual normal package
import closure. This amendment preserves the case generator bytes and
the two fixture seals, all five arms, numerical/event/clock checks,
decision thresholds, resource caps, and disabled launch.

Before any future package import, an independent, separately admitted
supervisor must provide a fresh, read-only, exact final checkout with
an independently verified final commit and full Git tree after merge
and final CI. The future final commit/tree cannot be embedded in a
source file that is itself part of that tree. Freeze the final identity
and the five candidate blob IDs externally; do not compute the approved
receipt digest from the checkout being tested. Start an isolated
Python process with bytecode writes disabled, no untracked/ignored
files, no inherited user-site, import-path or loader overrides, only
the explicit checkout and previously verified dependency environment.
No installation, provider access, paid or shared compute.

The standard-library `spiking_thalamic_gate_transfer_provenance.py`
helper may be loaded by exact file path before the normal package
initializer. Its prospective verifier checks HEAD/tree identity,
canonical full recursive Git inventory digest, exact ordinary index
and no dirty/untracked/ignored files, all candidate and historical
source pins, and every independently recorded repository module
origin's exact tracked regular source blob. Known pinned compatibility
aliases may resolve to their legacy implementation. Reject shadowed
modules, missing or mismatched candidate/import bytes, mixed
repository namespaces, symlinked source, malformed or incomplete
receipt, and submodule checkout. Git metadata commands are local and
read-only; they are not a fetch. Only call this verifier inside the
separately admitted supervisor.

An actual eager/import-only inspection (including normal
`evaluation/__init__.py`, direct and transitive imports, alias origins,
namespace paths, and external modules) must be independently observed
before numerical task admission. It must not construct a model, run a
solver, or read evaluator targets for fitting. The external
supervisor also verifies the dependency/runtime identity and complete
actual loader ledger through the eventual worker exit, including late
imports/modules removed from the active registry; merely checking
`sys.modules` or supplying a syntactically plausible receipt is not
proof that every import was observed. Preflight and final worker
checkpoints compare active repository modules and source bytes to the
admitted ledger and full pinned tree. Any unexpected repository origin,
missing required origin, or unverified external dependency/trace
prevents admission. Record the environment and independently observed
loader-receipt seals within the outer A/B sequence binding. The
worker's own receipt explicitly remains nonadmissible until the
external supervisor checks the complete loader history, immutable
checkout, hard free-resource process cap, exit and serialization.
No such actual closure or clean-checkout receipt exists yet; the
disabled public and private execution paths remain disabled.

First recovery is a fixed evaluator-only diagnostic, not a new
acceptance condition: the six absence-family tick-4 cases follow the
all-absent tick 3, and the six glitch-family tick-4 cases follow the
cue glitch at tick 3. For every arm report six scheduled cases per
family, completed and missing counts, correct/wrong/abstain among
completed cases, exact per-episode row status/mask/rates/weights,
logical clocks and preceding tick-3 status/clocks (if available).
Missing cases remain missing. This only exposes already scheduled
raw-row outcomes; it neither adds cases nor changes any denominator,
model input or frozen decision rule. No actual recovery counts,
predictions, import-closure observation, or latency samples have been
produced.

The proposed one-shot run remains unexecuted. It requires independent
review, final main CI, exact final clean-checkout and observed import
closure proof, unchanged admission rules, and a separately verified
free CPU resource.

## Archived original registration (verbatim; V2 pin/amended fixture gate above supersedes initial eight-fixture requirement)

# Preregistered fabricated three-channel attention transfer, v1

Status: design-only, frozen before candidate publication/CI or any scores. No task, timing, biological, model-promotion, or neural experiment was executed. This is an engineering assessment of the opt-in A-to-B fusion boundary, not of human cognition or empirical thalamus physiology. Do not modify the previously pinned gate, source graph or fixture acceptance criteria. If an implementation change is required after CI, preserve v1 and register the exact amendment before any task result.

## Admission and source locks

Only begin after the exact bridge is merged, all eight actual Torch fixtures execute without skip on normal three-OS CI, and final main checks pass. Re-read the candidate files and all unchanged B dependencies against the recorded blob/SHA pins. Existing free CPU runtime with Torch must be available; no installation, paid/shared Work/Codex, local PC, GPU, external data or live devices. If unavailable, preserve UNEXECUTED. Use CPU FP64, one Torch thread and one interop thread set once before work, no gradient or training. All source data below are fabricated descriptors and vectors. No reliance on external model or measurements.

For a future runner use only existing code: construct a tiny module holding actual ThalamusAttentionGate(2).double().eval(), whose step() deliberately raises if called. Create a real SensoryAgentCoordinator with three registered fabricated vector encoder descriptors (SCREEN, CAMERA, MICROPHONE), stream.step() deliberately raises if used, and no projection plasticity/top-down runtime. Manually set all coordinator modality projection matrices and all thalamic channel projection matrices to 2x2 identity with biases zero. Set spotlight_gate weights to zero except W[0,1]=W[1,3]=W[2,5]=1, selecting the second coordinate of its own projected channel; biases zero. This uses no label, episode index, other-channel metadata or hidden true source. Seal A parameter tensors, descriptor IDs/versions/dimensions, channel ordering, fixture generation code, ordered raw inputs/masks and labels separately, B config fingerprints, protocol SHA, and Python/Torch/CPU metadata before execution. A labels are used only by external scoring, never by encoder/gate/current/state. Every arm sees the exact same projected inputs and masks; all weights fixed, no tuning.

## Fixed B circuit, inherited from tiny fixture

Two invented neurons named fixture-e and fixture-i, same AdExParameters as candidate fixture: capacitance=20 pF, leak conductance=1 nS, spike cutoff=-40 mV, adaptation coupling=0 nS, spike adaptation=0 pA; all other parameter defaults as exact pinned AdExParameters source. Directed edge rows 0→1, 1→0, weights .2 and .1 nS, signs [excitatory, inhibitory], delays [1,2] steps. Integration dt=1.0 ms, substeps=1. Fixed window 4 steps. Current offset=0 pA, gain=1000 pA × legacy baseline channel probability; source receipt is SHA-256 of exact ASCII "manufactured two-neuron gate fixture v1", matching the existing fixture. Use actual FixedSpikingThalamicGate with distinct per-channel native config fingerprints and pause-on-absence. No changes to circuit or initial state. No injected hidden cortical contexts or real topology. Actual rate extraction by spikes_to_rate has its existing Boolean→FP32 bin precision followed by circuit-dtype conversion; do not silently substitute a different solver or rate formula.

## Frozen arms (same A embeddings and readout)

1. LEGACY: actual SensoryAgentCoordinator.project_signals then original ThalamusAttentionGate.forward with explicit mask and prev_state=None (surprise not scored); no valid channel returns NO_VALID_MODALITY without calling legacy gate, as documented. Uses its actual ANN fused vector.
2. SPIKE-STATEFUL: actual coordinator.project_signals_through_spiking_gate with candidate adapter and independent session state carried over each observed tick. Rate-derived fused vector, true state clocks, explicit abstentions.
3. SPIKE-RESET: identical prepared circuit, exact current, dt, dtype, window, A weights, native graph, rate extraction and readout, but initial_state=None each tick. Identical configuration/number of valid native requests and simulated steps as SPIKE-STATEFUL. Record clocks reset by construction; controls the effect of carrying temporal state, not exact host overhead.
4. SPIKE-ZERO-RECURRENCE: same two neurons, ordered graph edges/signs/delays and request count as SPIKE-STATEFUL, but both edge weights exactly +0 nS. Distinct declared manufactured provenance digest of ASCII "manufactured two-neuron gate zero recurrence control v1". Persistent neuron/delay state; isolates contribution of recurrent conductance from intrinsic dynamics and encoding. No new tuning. Keep graph index counts, not an empty graph, to match nominal work; explicitly report measured overhead, since delivered currents differ.
5. EMA: the same baseline probability per valid channel, independent caller-owned scalar per channel. On first valid observation initialize to its probability; on later valid observations use z←(1-alpha)z+alpha*p; alpha=1-exp(-4/20), passive tau=20 ms from the identical fixture C/gL. Absent channel freezes state but contributes zero to output; normalize over currently valid z only, if sum=0 abstain. Weighted sum of the same A projected feature vectors. This is a simple frozen temporal smoothing control, not a compute-matched SNN. No tuning to challenge scores. It tests whether any effect is explainable by elementary history rather than spiking dynamics.

All arms share fixed two-dimensional input, same masks, identical scalar readout of the first fused feature, and no training. A fusion result missing, nonfinite, or unavailable is not a valid prediction. Readout: +1 if first feature >0.2; -1 if < -0.2; otherwise READOUT_MARGIN_ABSTAIN. If the adapter already reports NO_SPIKE_RATE or NO_VALID_MODALITY preserve that reason, rather than inventing a baseline prediction. Existing helper must not publish predictions, perform capture, or call agent.step or action executor. Assert those methods were never invoked.

## Deterministic held scenario construction

Five fabricated families; six episodes per family; eight ticks t=0…7 per episode. Total 30 episodes, 240 scheduled ticks per arm. Reset every arm at episode start with unique explicit session IDs. Enumerate the six lexicographic permutations p of role indices r,d,u over [screen,camera,audio]. For first four families use y(t,p)=+1 when (t+p_index) is even, else -1. Channel payload is [y,+2.0] for current true source, [-y,-2.0] for others; cue and payload are both encoded features in this toy, not biology. The true source is not a separate input. Deviations listed below and only below:

- Stable: all channels present all eight ticks, r the true source, d/u distractors. Normal correct cue.
- Transient cue glitch: as Stable except tick 3, swap the +2 and -2 cue of r and d only. Their payloads and true source are unchanged. Challenge ticks 3/4 (glitch and recovery). Persistent intrinsic/recurrent state might help or harm; do not assume improvement.
- Genuine source switch: true source changes r→d at tick 4 and stays d through tick 7. Payload and cue follow true source normally. Challenge ticks 4/5. A slow state that helps a glitch can hinder a legitimate switch.
- Absence: true source r unchanged. Valid channel sets at ticks 0…7 are [r,d,u], [r,d,u], [d,u], [], [r,d], [r,u], [r,d,u], [r]. Omit invalid channels from the actual EncodedSensorySignal list, not zeros marked valid. Tick 2 has observed distractors but the intended target channel absent; tick 3 has no observation. Treat both as unavailable-target policy cases. Return after absence at tick 4; separately report immediate recovery and paused clocks. All six supported ticks retain normal cues.
- Ambiguity paired control: for pair index k=0,1,2 use the first three permutations (p_k). Two episodes per pair have identical observation histories and opposite scoring labels at every tick. All three channels present, all cues exactly 0.0. For both episodes payloads are [v,0] at r and [-v,0] at d/u, with v=+1 when (t+k) even, else -1. Pair element 0 has label v; element 1 label -v. No source is declared reliable; labels are deliberately unknowable from observations and not scored as ordinary available targets. Both signs occur. Every arm's fused output, abstention, rates/weights and native numeric state (excluding session identifiers) must be identical across each identical-input pair. This is a label-leakage/indeterminacy control; no learning claim.

Metadata: at each present tick construct a new EncodedSensorySignal with matching fabricated encoder ID/version (e.g. synthetic-gate:<modality>, v1, vector width 2, no empirical labels) and source unique to episode/channel, sequence=t (strictly increasing within source), timestamp_ns=(t+1)*4,000,000, FP64 vector. No duplicate or out-of-order packets, no simultaneous microphone/system-audio aggregation, no real capture. Modality mask derived only through existing coordinator from supplied encodings. Every episode's A weights and descriptors unchanged; role and label stored exclusively in evaluator. Frozen explicit order family list above, then permutation/pair index, t ascending. Keep full dataset generation receipt; no outcomes available during code revisions.

Denominators per arm: stable 48 supported ticks; glitch 48, 12 challenge ticks; switch 48, 12 challenge ticks; absence 36 supported, 6 unsupported partial, 6 all absent; ambiguity 48 ticks (24 identical-observation pairs). Supported primary total=180, unavailable-target=12 (6 partial, 6 all absent), deliberately ambiguous=48. Valid native requests: four all-observed families ×6 episodes ×8 ticks ×3 channels =576; absence 16 valid channel slots ×6 =96; total 672 valid channel windows per B arm, 2,688 native integration steps across those independent channels and 5,376 neuron-step updates per B arm. Counts separate scheduled ticks from native per-channel windows. No independent subjects or inferential significance; deterministic toy episodes and paired scenarios only.

## Functional checks (required before interpreting scores)

- Every arm sees the exact same masks and A projection parameters, preserved by SHA receipts. Legacy and actual B path baseline weights agree exactly for each nonempty tick. B result weights are finite, zero for absent channels, sum to one when READY; fused feature equals independent recomputation from actual returned rate weights and A projected features. Empty/no-rate results contain no candidate weights/fused vectors. No fallback or invalid modality influence.
- Verify each persistent B session's three logical clocks increment exactly 4 per valid observation on that channel only; no-call clocks and native state bytes equal on absent tick, including all-absent tick. Reset arm clocks precisely 4 or 0 by design. Record actual native calls/steps so partial/corrupt work is not hidden. Model and prior session input tensors unchanged after successful/failing calls.
- Predetermined round-trip: episodes stable permutation0, glitch permutation0 and absence permutation0; save B portable sections after tick 3 (four scheduled ticks) in memory with torch.save(BytesIO), torch.load(weights_only=True,map_location=cpu), independently new adapter from exact same config. Validate matching A state/descriptor and session ID, restore, resume ticks 4…7; compare bitwise all output tensors/statuses, logical clocks, native state tensors and end section SHA against uninterrupted candidate (same explicit session IDs only within independent replica runs). Absent tick 3 in absence family deliberately tests paused-slot restore. Also interleave stable p0 and switch p0 calls A/B/A/B in a fresh single adapter and compare against separate serial episodes. Run same persistence checks for zero-recurrence control. Any drift/corruption, stale fingerprint or unsupported dtype/device is a failed correctness gate; do not reinterpret as a task ablation. No need to use the unfinished live daemon checkpoint path. Do not change state serialization.
- Ambiguity: assert identical numerical outputs for every paired history despite opposite evaluator labels. Avoid comparing outer digest directly when session IDs differ; compare native sections and observed outputs, as source IDs are not model features. Any label-dependent divergence fails integrity/leakage gate.
- All correctness arms complete exact denominators, no exceptions or unverified substitutions. On failure/time cap preserve partial receipt and mark experiment NOT COMPARABLE; never drop failed samples or repeat a preferred seed.

## Metrics and preregistered interpretation

For each supported tick record actual predicted class or explicit abstain, label, family/tick/episode, valid/true source, weights, rates, logical clocks and status. Report per family/tick counts correct, wrong, abstain and explicit errors/missing separately, full denominators. Primary correct/180 (abstentions included in denominator); coverage=classified/180; conditional accuracy=correct/classified, undefined if zero. Record 12 glitch challenge ticks and 12 true-switch challenge ticks separately and first recovery tick. On unsupported partial ticks and deliberately ambiguous paired ticks report classified (unsupported) vs abstained, never award target credit; all-absent must always return explicit unavailable. Do not conflate no-rate (valid simulated silent circuit), readout-margin abstention, invalid input failure, and no observation. Include per-channel pause/resume, true-lane vs distractor weights, B rates, zero firing, active counts; no claims of biological firing behavior. If a correct gate cannot classify toy input, that is a real negative outcome, not a reason to revise criteria.

Decision thresholds frozen here (engineering only, not a significance test):
- Functional correctness passes only if all functional/continuity/integrity comparisons above pass, all exact denominator observations are complete, all ambiguity pairs invariant, and all-absent outputs unavailable.
- Evidence of useful temporal history on this toy requires SPIKE-STATEFUL ≥2 additional correct among 12 glitch challenge ticks compared separately with LEGACY and SPIKE-RESET; no more than one lost correct among 12 genuine-switch challenge ticks relative to each; no more than one lost correct in 48 Stable ticks relative to LEGACY; coverage ≥95% of 180 supported; and overall supported correct count at least LEGACY. Unsupported answers must not increase relative to the matched controls. All outcomes retained even if every condition fails.
- Recurrence-specific advantage is distinct: if SPIKE-STATEFUL meets the toy history gate and has ≥2 additional glitch correct compared with SPIKE-ZERO-RECURRENCE, no >1 loss on switch challenge, and coverage/overall supported correct at least that control, report only a bounded advantage against zero conductance. Otherwise no recurrence contribution established.
- Neural-specific efficiency or superiority cannot be inferred if EMA matches/exceeds it. Report same toy metric comparison: SPIKE-STATEFUL must meet gate and be no worse than EMA on both challenge correct counts, overall correct and coverage before claiming matched temporal control disadvantage on this fixture. Do not imply statistical or biological significance from these exact counts. No default promotion, even for a pass. Record actual failure and pursue a new preregistered protocol rather than tuning v1.

## Bounded timing protocol (separate, no selective reruns)

Only run after complete functional integrity pass. Report existing free CPU hardware/OS, Torch version, dtype, threads, and configuration pins. perf_counter_ns end-to-end from preconstructed EncodedSensorySignal batch through actual coordinator projection and returned fused/readout, with states carried according to arm. Exclude data generation, graph construction, model prep, disk/network, debug verification and result serialization; separately measure one-time preparation and portable-checkpoint save/restore times on the predetermined continuity subset. Adapter internal state validation/section cloning remain in the measured end-to-end path. No GPU sync, energy or LLM token conversion. Physical dt=1 ms, four simulation steps per valid channel, not four milliseconds elapsed wall.

Choose fixed timing slice Stable p0 and Absence p0 (16 scheduled ticks, 40 present channel windows per B arm). Five paired repetitions, each with fresh episode/session state, using same shared immutable A weights and preprepared backend. One independent one-window warmup per arm on a fabricated vector not in any recorded episode, discard state. Cyclically rotate the order of five arms by repetition to reduce ordering bias. No outcome-based extra trials. Record median per-window ns and nearest-rank p95 overall and grouped by number of valid channels (0–3), full sample counts, per-pair medians, and raw times. Compare latency only for identical addressed inputs; controls with same steps may differ host overhead. No efficiency promotion or universal real-time claims. For fixed compute budget report 240 base scheduled ticks/arm, 672 B requests/arm plus fixed continuity/timing repetitions; cap each correctness arm at 150s wall, timing arm at 90s, total 900s wall, one existing free CPU environment, no paid resource, no automatic retry on timeout. Abort and preserve partial receipts when cap reached.

## Review caveats and explicit exclusions

The candidate is intentionally a boundary interface returning a fused feature, not a new main-agent action path. The test does not invoke FullConnectomeAGIAgent.step, generation, replay, optimizer, reward, training, autonomous decisions, native GPU, empirical circuit compiler, or any real sensor. Do not publish arbitrary scientific claims. Keep the small fixed gate candidate and its existing eight fixtures untouched; implementation of this protocol would be a separate additive evaluation/doc/test PR only when prior PRs and actual candidate CI permit.

Potential limitations noted by read-only review:
1. B capsule binds graph/source/channel/neuron and session IDs but does not include A encoder descriptors, projector or thalamic weights, nor prove a synthetic source digest actually came from invented data. Save A-side pins in external run receipt and assert them before continuation. Never use capsule alone to claim full A/B atomic restoration or data provenance.
2. Existing coordinator verifies active encoder identity/vector shape; its offline projection path does not reject duplicate/out-of-order sequence/timestamps or enforce one source per lane, and microphone/system audio may be averaged. The held task explicitly supplies one source/lane and monotonic unique sequences. Future temporal integration must define alignment, duplicate policy and timestamps before permitting asynchronous multi-stream observations; paused B clock deliberately does not track elapsed wall or global turns. No fake zero current windows while absent.
3. Native rates are from Boolean outer step samples, FP32-binned even in FP64 circuit path. Existing step solver uses one Boolean event per outer step; high current may saturate at one event per time step, and a probability→current map has no biological calibration. Saturation, zero firing, equal rates and stale low-probability firing are all reportable. The EMA is an important nonneural comparator; negative outcomes expected to remain valid.
4. Digest integrity is not authentication; native private snapshots and strict typed state validation prevent ordinary corruption/aliasing, not an adversary deliberately rehashing arbitrary physically plausible state. Pause slots unconsumed, caller chooses state/session and must not intentionally mix. State copying/fingerprint validation adds overhead; include the actual production-candidate boundary overhead in latency. Do not extrapolate tiny timings to scalable model throughput.
5. The adapter is CPU reference only, batch size one and fixed independent per-modality circuits; it does not implement lateral inhibition or measured evidence. Coordinator projection normally has engineered trainable weights but no training is allowed here. Future explicit downstream A consumption is a separate phase; this experiment establishes actual prepared AdEx-driven fusion, not full-agent reasoning.

No edits or execution performed in this design pass.
