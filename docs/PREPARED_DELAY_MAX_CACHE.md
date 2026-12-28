# Immutable configuration delay maximum cache (isolated CPU experiment)

**Status:** prospective, opt-in evaluation only. Local preparation runs
five small stdlib-only fabricated contract tests; ten mandatory actual CPU
Torch test methods are provided for independent review and later ordinary
small CI. Actual CPU engine tests have **not** run locally. No benchmark,
GPU, compiler, remote write, original source/default change, biological
qualification, throughput claim, or new resource-cap permission.

## Source and mechanism

Reviewed #596 main `e22a9d06b9d80010049047f67fd1d785618d4570`, tree
`75a6b790a1e27dbc1dbe4f89c698fedb200207c3`.
`core/dynamics/heterogeneous_adex_circuit.py` (Git blob
`fb3f43d84ffed2abf0539391c293c72ab313eea0`) normalizes delays through
`tuple`, validates exact positive integers for each edge, and assigns
the tuple in the frozen configuration constructor. Its `max_delay`
property, lines 75–77, returns `max(self.delay_steps, default=1)`.
Its `pending_shape`, lines 112–116, calls the property twice on success:
once for the existing `MAX_PENDING_ELEMENTS=10_000_000` cap and once
for the result. Neither arithmetic, cap nor return is changed.

The original `core/execution/prepared_heterogeneous_circuit.py`
(Git `8445756e0846bda7d20be29759bc52af1ca4f2ed`) owns a detached
canonical graph and independent guard, deep copies static records,
then uses ordinary `dataclasses.replace` to bind configuration and full
fingerprint. Its public continued simulation evaluates pending shape
once in the outer body (420) and in each of the initial/final
checkpoint validations (429/463). Original checkpoint validation calls
the same `pending_shape` in `_validate_circuit_bound` (dynamic source
136–148). A fresh successful chunk has the dispatch and final validation
shape calls, not initial restore. On this valid eager learned path, the
source therefore requests six configuration-tuple maximum scans for a
continued chunk, four for a fresh one, irrespective of steps within
the chunk.

The prior #325 fingerprint binding already avoids repeated rehashes;
#314 cached delay/polarity projection partitions and decays. This
experiment does neither again. It is separate from #587 compact group
storage, #588 compact endpoint guard, #593 reused scratch and the
#596 measured negative/neutral scratch screen. No combined candidates,
no comparison against another experimental subclass. The delayed pair
and three-factor learners have independently prepared delay bounds
and retain their own exact code/state. The proposed reduction counts
ONLY the original configuration getter, never calls in those learners,
checkpoint encoding, failed chunks, preparation, or physical
reads/traffic.

For example, two successful continued chunks would request 12 original
configuration scans at either E=2,048 or E=16,384, corresponding to
24,576 or 196,608 logical tuple entries respectively. The proposed
cache can remove those repeated scans after preparation, not those
entries from graph memory. This is source-level work accounting, not
profile evidence, time, RAM/RSS/peak, throughput, or proof of a dominant
bottleneck.

## Strict scope and ownership

`evaluation/prepared_delay_max_cache.py` defines the explicitly
selected `DelayMaxCacheLearningCPU` only. It pins 29 known existing
core source file bytes using exact Git blob identities (list in
`evaluation/prepared_delay_max_cache_plan.py`), including canonical and
matching legacy paths. All pins were reverified against the exact
reviewed commit. This checks known source bytes, not complete transitive
import identity or installed environment authenticity. Existing
path-specific raw attributes for these files already exist. No original
file, runner, CI or attribute is modified.

Supported inputs are small **valid** original configuration objects,
exact pair or three-factor (with/without existing competition) learning,
CPU float32, original `fused_active_csr_i32`, eager dynamics/learning,
reference validation, normal zero-reward skipping, `flat_history=False`,
`recheck_configuration=False`. The independent original baseline uses
exactly the same flags and original guard. Unsupported combinations
refuse; no silent fallback to another mode. The test-only fixture
preparation bounds N≤4,096 and E≤65,536 are stricter than the original
engine's domains and do not replace its limits. This opt-in constructor
does not promise the original error precedence on arbitrary invalid
constructors.

After the inherited learning constructor's ordinary flag/plasticity
checks, the isolated _prepare builds a private subclass through the
original dataclass constructor with the exact shallow field values.
It captures the original **exact immutable tuple** and its one-time
maximum in a per-preparation closure, plus the original property
descriptor. The inherited constructor still validates every edge and
learner. No extra delay tuple copy is intended; no per-edge cache, shape
cache, graph modification, mutable instance cache slot, hash or version
shortcut. The normal original _prepare still owns its detached graph,
records, fingerprints and every guard through the unmodified
`replace` path. The candidate requires that the owned config is the same
type as its private wrapper, same object as the bound config, and still
shares the exact delay tuple from the original public configuration.
No mutation of the base class or config class/identity after binding.
A separate dynamic private class and extra constructor validation/learner
initialization are real potential preparation overhead; no claimed prep
speed or memory reduction.

The sole property change returns the cached integer only for the exact
private class, original tuple by identity, and unchanged original base
property descriptor. A distinct tuple even with equal values, another
type/different tuple, invalid private replacement, descendant type or
changed base property delegates to the live inherited getter. This is
a strict value-equivalence claim for the validated ordinary source and
private state contract, not defense against arbitrary monkeypatches of
module globals or intentional corruption of private internals. Direct
fallback tests do not authorize simulating a private modified schedule.
The original mode/fingerprint and graph mutation guards retain their
ordinary scope, all before/after order and state failure behavior.
No new public config API, serialization of the private dynamic subtype,
pickle contract or default promotion. The public checkpoint **sections**
and existing disk format use original fingerprints/schema, never the
private subtype.

## Required checks and bounded actual CI

Five stdlib fabricated methods cover count arithmetic, exact tuple identity
through shallow original constructor and ordinary replace, descriptor/
identity fallback including malformed values, strict factory domain and
source blob validation. They do not exercise Torch, real physics/learning
or measure latency.

The mandatory actual ordinary-discoverable CPU test module exercises:

* Exact original/private configuration ownership, exact preserved fields,
  tuple identity through actual owned replace, source provenance/fingerprint,
  canonical/guard ownership and caller graph isolation.
* Direct original getter/shape parity for equal but distinct tuple, changed
  maximum, malformed/list/empty values and changed descriptor; actual original
  10,000,000-element cap equality/one-over on a two-neuron empty graph,
  direct shapes only (no large allocation); empty graph execution parity.
* Untimed narrow original module max spy on the **same tuple object** and
  a candidate getter probe calling the real candidate descriptor. For
  successful actual fresh/continued public calls, require exactly 4/6
  original config tuple scans, zero candidate scans and exactly 4/6
  candidate hits while descriptor and tuple match. Exclude preparation,
  encoding and reference/learner scans. Direct distinct tuple forces a
  real live inherited scan; instrumentation is never in timed work.
* Pair, reward and competitive three-factor, two batches, three neurons,
  five edges with duplicate delayed excitatory pairs, inhibitory edge and
  signed-zero weight. Full 12-step trajectories and five split points,
  independent original scalar reference tolerance (rtol1e-4/atol2e-3),
  exact spike/analog/full native checkpoint bytes against identical original
  prepared mode, exact cross-restoration and ordinary disk snapshot.
  Require actual spikes, learned weights, arrival/post/history, eligibility
  for reward modes, pending E/I and exercised competition cap.
* Unmodified original pre/post graph guard and bound-config identity order:
  canonical int64 +/−2^32, valid changed endpoints, dtype/shape/meta device
  mismatch without GPU, finite weight/polarity/signed-zero change and
  malformed later fields; injected valid numerical body's post-check
  mutation refused before publication, checkpoint remains byte-exact.
* Invalid fingerprint, queue shape/dtype, negative and nonfinite conductance,
  missing plasticity and injected intermediate invalid numerical state all
  refused; supplied state unchanged. Explicit unsupported dtype/device,
  exact class and mode admission checks.

Do not infer throughput from tests; no timing in this stage. A future
independent, separately reviewed small CPU screen could compare only this
candidate against the same original eager mode, with fixed tiny/predeclared
work, complete checkpoint parity, nonvacuity, bounded preparations/chunks,
separate preparation costs and repeated balanced timing, and none of the
untimed instrumentation. Stop if tuple/type binding, exact output bytes,
reference, guard/validation order, cap, nonvacuity or scan assertions fail.
If overhead dominates or performance is unclear, do not promote. No
large GitHub workload or resource request, old screen rerun, CUDA/MPS,
quantization, approximate event/learning dynamics, or default adoption.
