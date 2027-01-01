# Tiny opt-in sealed supplied-noise OU accelerator component (source-only V1)

## Scope and exact dependency boundary

This is a prospective additive component, not an executed qualification.
The only proposed device arithmetic is a tiny supplied-innovation OU latent
state and optional left-held drive composition. It does not step any AdEx
neuron, change a neuron model, use a physiological parameter, call a word
provider, generate normals on a device, use RNG, change an existing runtime
or checkpoint, add a native kernel, or establish a hardware performance or
biological claim. No data, fit, held response or source acquisition.

Exact reviewed repository main 03df60ddec01fe9551b92faa5ac66c41831e7390
(the sealed-normal transform was merged through PR #672). All three new
target paths were absent at that commit. Unmodified source dependencies:

- core/dynamics/stochastic_normal_innovations.py: 11643 bytes, SHA256
  1920b40438fb7fc8c8196271ac238e19301567c97fa357801b1ed40fd165c08e,
  Git blob 524249e6a67befea70324ea1ffd1d64456d1811d. The device component
  imports only its exact tile/identity types, transform identifier and
  verifier. It does not invoke transform_word_tile or its libm operations.
- core/dynamics/stochastic_innovation_words.py: 7018 bytes, SHA256
  16529b0229dc672502a9f08a0645607a11781bbe20e3bf58cae2c4cb12b85fb0,
  Git blob 1fe44338d47b53b4afc53cae548ebc7d06af3b67. Its existing provider
  contract is transitive in the sealed normal bytes. No provider import,
  invocation, new draw address assignment or source regeneration here.
- core/dynamics/stochastic_ou_adex.py: Git blob
  5acc4dffb8b73638d69fa3afdc89cb245fae7af2. Its independent CPU AdEx/OU
  reference and CPU generator checkpoint remain unchanged. The sampled OU
  coefficient formula, left-held convention and zero-lane drive-bit rule
  motivate this component; there is no import or reuse of that CPU runtime.

Repository root: https://github.com/Adeliae135/connectome-brain-agent
Exact base:
https://github.com/Adeliae135/connectome-brain-agent/tree/03df60ddec01fe9551b92faa5ac66c41831e7390

No repository files are edited in this prospect. A later authorized branch/PR must
independently verify the exact existing/new blobs, collect the ordinary CPU
tests and preserve every existing acceptance gate. This is a distinct small
component, not replay of the earlier M1-class MPS tests, missing
signed-eligibility candidate, #526/#566 protected-scale scope, or physical
M1 Pro/Max/M4/CUDA hardware qualification. No larger or paid runner.

## Host admission and exact transfer

Only an enabled SealedNormalTile with its independently expected
WordTileIdentity, input word seal and output normal seal is accepted.
The existing verifier authenticates the supplied bytes against those
external expected pins; it does not prove independent scientific authority.
The tiny contract strengthens the upstream 65,536-block bound to
1 <= ticks <= 16, 1 <= ordered logical ordinals <= 8, batch exactly one,
shape [ticks, 1, ordinal count]. A maximum enabled tile is 128 FP32
values (512 bytes). The host must be little-endian for exact native decode.
No implicit reshape from another layout, byte swapping, normal
regeneration, hidden device selection or CPU backend. The disabled
runtime should never invoke this opt-in component; it rejects disabled
or absent tiles instead of creating zeros or selecting the default path.

The CPU admission function checks the sealed payload through the existing
exact verifier, finite FP32 encoding, coefficient pin, and optional tiny
current payload with independently expected SHA256. No accelerator
resolution or allocation occurs on rejected seals/shape/identity/coefficient/
drive or continuation metadata. CPU staging decodes with a mutable temporary
bytearray and PyTorch frombuffer, then clones into owned contiguous
float32 storage. The CPU values are packed independently back to LE FP32
and must equal the supplied bytes exactly, including signed zero.

Transfer is explicit to either MPS or an indexed CUDA device, synchronous
copy of that exact FP32 buffer, exact device/shape/type/contiguous checks,
device synchronization, and independent D2H packing of the result to its
identical bytes. The same boundary applies to optional drive and host
coefficients. No dtype conversion or libm on the device. D2H operations
are explicitly small integrity readbacks, not a CPU recurrence, device
replacement, or per-tick CPU stepping.

The normal tile's external stream metadata binds the provider/transform
source and algorithm, key, trial, draw domain, frozen roster SHA and exact
ordered logical ordinals, plus generating host context and implementation/
libm-review receipt. The component stream digest excludes partition
start/stop so matching consecutive presealed tiles can continue a single
in-memory pilot. It does not imply independent draws, random-number model
qualification, cross-host libm parity or a global authority registry.
No alternate host math or device normal sampling is permitted.

## Explicit engineering OU arithmetic

Positive dt_ms, tau_ms and stationary_std_pA must all be supplied. The
host derives and rounds the two coefficients once:

    a = FP32(exp(-dt_ms / tau_ms))
    b = FP32(stationary_std_pA * sqrt(-expm1(-2*dt_ms / tau_ms)))

The returned coefficient bytes are little-endian packed a then b and
an exact domain-separated seal binds canonical binary64 parameter hex
and exact bits. Reject nonfinite/nonpositive parameters, invalid time
ratio and nonrepresentable positive-noise coefficients (0 <= a < 1,
b > 0). There is no default noise magnitude or timescale. The consumer
checks the externally expected coefficient seal and finite support;
it does not recompute a reviewed host coefficient derivation or treat
a self-supplied expected pin as authority. For ordinary manufactured
tests only, the coefficients may be self-pinned. No biological fitting.

At genesis (absolute start tick 0), create fresh exact +0 FP32 latent
eta_0 at the explicitly requested device, verify its bits, and require
no prior state or expected state digest. At later tile boundaries the
caller must supply an exact DeviceOUState of the same device name,
stream/ordered roster, coefficient seal, next_tick = tile start, and
independent expected state SHA. The component checks the device tensor
shape [1, ordinal count], float32 contiguous layout, raw finite latent
bits and state signature, clones it before advancing, checks it is
unchanged after the run and returns a fresh state. No implicit host
state substitution, continuation at the wrong tick or unbound state.
The caller owns any persistent custody and keeps the tensor exclusive
and unmodified during the synchronous call. This is only an in-memory
boundary; no disk serialization, replay authority or checkpoint schema.

Each tick records eta_t before advancing. Optional drive composition
uses the original device drive at genuine genesis, otherwise where
eta_t == 0 preserves the original supplied drive bits for zero lanes
(including signed zero) and the other lanes receive drive + eta_t.
The component itself does not run the resulting current through a
neuron. After that left sample, the already-sealed draw z_t is used:

    p = mul(a, eta_t)
    q = mul(b, z_t)
    eta_(t+1) = add(p, q)

These are separate eager floating-point operations with device-owned
FP32 tensors: no fused addcmul, compiler graph or device transcendental
expression, no resampling, cached spare normal, hidden substep rule,
RNG or in-place caller update. Output shape/device and complete trace
finite bits are checked using bounded end-of-tile integrity readback.
The input draws, coefficients, optional drive and prior state are
rechecked unchanged; a new owned final eta and exact boundary state
digest are returned along with trace and input seal/digests. No raw
file input or output. No successful result on exception. Caller must
externally bind the exact stage/scope; tensor fingerprints are not
run authority.

## Device rules and prospective checks

The only accepted device names are explicit mps (single MPS device) or
cuda:<canonical index>. MPS must be actual Darwin ARM64 with built and
available MPS support. Dedicated launcher sets PYTORCH_ENABLE_MPS_FALLBACK=0
and PYTORCH_MPS_FAST_MATH=0 BEFORE importing torch and keeps them unchanged;
the component verifies those environment strings and availability.
An environment string at run time alone is not proof of pre-import
runtime behavior, so require independent ordinary job receipt. CUDA
requires explicit available index and actual CUDA tensors. No try/except
routing to CPU. No global torch device, RNG or numerical setting changes.
Require actual requested backend and device tensor operations and synchronize
the exact backend. If a device or exact operation is unavailable, unsafe,
skipped under explicit request, or discrepant, HOLD. No runner substitution.

All shapes are tiny bounded CPU/device payloads, not an allocator/RSS,
time or throughput claim. Named payload at most 512 bytes each for draw,
drive, left trace and applied trace, eight bytes for coefficients,
32 bytes for one latent state, plus small temporaries. Torch/device
library initialization, transfers, allocator and metadata have their own
overhead; ordinary qualification must observe bounded resources.

The tests use fixed invented u32 lane pairs (not provider dispatch) to
construct normal tiles with the existing host transform before any device
test, and self-pin only those fabricated inputs. Scalar oracle is independent
Python struct FP32 rounding for each multiply and add; no production torch
recurrence used as an oracle. Ordinary CPU tests check known dyadic
results, coefficient representation, exact sealed byte admission,
owned LE decode including signed-zero bits, independent full/split oracle,
wrong seals/shape/identity/disabled/drive/metadata, and explicit unavailable/
nonaccelerator refusal. There is no CPU stepping path in the device
component.

The single hardware test is skipped only in ordinary non-opt-in CPU
collection. Explicit environment CONNECTOME_SEALED_OU_DEVICE=mps or
cuda:0 requests exactly one real backend; any invalid opt-in, unavailable
device, CPU substitution or failure is a red/held result. Ordinary CPU
regression is expected to collect 23 tests (22 CPU tests and one deliberate
hardware-only skip); exact counts must be checked on actual CI.

The hardware fixture uses six ticks and three distinct fabricated ordered
ordinals; engineered dyadic a=0.5, b=0.25 plus explicit second normal-range
nondyadic coefficients. Verify device transfer bits, independent scalar
FP32 left/current/final state bits, exact full vs two consecutive tile
splits and final boundary, unchanged caller state, genesis and explicit
later zero-lane signed drive bits, and altered continuation refusal. Host
transform and all relevant torch RNG entry points are trapped after host
fabrication. No normal regeneration during accelerator stepping. The
small fixture expects exact bit parity for its fixed normal-range supplied
arithmetic and separate eager operations; a discrepancy is HOLD, not
permission to relax tolerance or hide fusion/flush-to-zero. This does
not promise general cross-device numerical bit identity, general OU
distribution quality, RNG independence, rare-tail behavior, native
learning, AdEx runtime, hardware scaling or resource acceptance.

A later *separately approved* hardware test must use a genuinely
available authorized ordinary device, fixed exact source/commit and
dependency receipts, strict pre-import environment, one small test
invocation, actual device/step and synchronized result proof, exact
exit/reap/log/resource record, no skips when requested, no private
empirical input or large artifacts. A standard public macos-15 runner
may be free on this public repository, but it is a virtual M1-class
environment, not protected physical hardware. CUDA hardware is not
assumed available. Never create a paid runner or dispatch as part of
this source-only proposal.

No executions, hardware claims or repo writes occurred during drafting.
Independent source review, ordinary CPU CI and separately authorized
hardware qualification remain pending.
