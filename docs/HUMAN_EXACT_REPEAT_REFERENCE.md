# Prospective exact-repeat reference report

Status: proposed evaluation-only addition; no biological result, fit, raw-data
access or source acquisition. Reference baseline: `2d82c5bba98a82b50c265b07fe8b031235ec4ed9`.

This is the descriptive heldout biological reference in section A of
[HUMAN_REPEATABILITY_VALIDATION_PROTOCOL.md](HUMAN_REPEATABILITY_VALIDATION_PROTOCOL.md)
(#601). It is not the probabilistic forecast calibration in #603. The prior
#348 report used nominal grouped current and reduced scalar input equality,
then pooled overlapping pairs. Its only exact reduced-input pair was silent;
nominal groups of four do not establish exact physical command and observable
state/history equivalence. None of these historical controls is newly
qualified here. The #574 and #585 anonymous TRAIN reports are not heldout
event-time evidence. The five failed 2 s stimulus-QC originals remain failed
and excluded under #601. No historical criterion or result changes.

## Upstream reviewed inventory (private)

Only a separately reviewed, prospective, exact source manifest and complete
heldout inventory can be used. Before scoring, authorized upstream reviewers
must establish source/license/byte integrity, prior-source exclusion, recording
QC/native units and horizon, exact command identity including timing/current,
holding and observed initial-state/history covariates, and locked heldout
membership. Complete repeat groups must not cross into training. A new
reviewed inventory must enumerate every planned cell/group/repeat, including
exclusions and zero-group cells, and preserve the reasons. It contains no
waveforms or post-onset event times. Each eligible-recording group includes
the separate evidence artifact SHA-256 pins for recording QC, exact physical
command, observable context review and heldout membership.

The module accepts this private structured inventory and separate trusted
expected SHA-256 pins of the canonical review inventory, source inventory and
heldout lock, obtained from upstream review records. Canonical JSON uses
sorted keys, compact separators, ASCII escaping and prohibits NaN. A scoring
caller must not self-pin a new inventory or infer eligibility from nominal
current, file identity, reduced inputs, a supplied boolean, or arbitrary
digest strings. The function only binds a reviewed inventory to external
expected digests and validates membership/schema/denominator consistency.
It cannot verify the original evidence, prove authorization/biological
admissibility or establish donor independence. Human review or a separately
verified provenance mechanism must establish those facts before scoring.

Inputs are in memory. One predeclared stratum and common scoring horizon are
allowed per report: identical fluctuating, near-threshold 1 s, suprathreshold
1 s or separate suprathreshold 2 s. The fixed-duration strata require the
corresponding 1000 or 2000 ms horizon. An excluded group or rejected repeat
must retain its registered reason; excluded and insufficient groups do not
receive event records. Among upstream-reviewed eligible-recording groups,
at least four accepted repeats are required for a reference group. This
minimum is an exploratory reporting requirement in #601, not a biological
pass criterion. All accepted repeats in admitted groups must be matched
exactly once; absence, duplicate records, incorrect membership, partial
horizon, nonfinite and unordered/duplicate/out-of-window events fail closed.
The report does not infer silence from a partial recording.

## Descriptive report

For each admitted group, compare all unordered pairs using the unchanged
chronological one-to-one event matcher with inclusive ±5 ms window in
`additional_active.event_f1`. Neither a model nor a fitting function is
called. All-pairs F1 includes silent/silent = 1, but active F1 includes only
pairs where at least one response fired. Both-firing first events are used
for absolute first-event timing differences; neither absent nor silent
trials are imputed. Report both-silent, both-fired and mixed pair counts,
presence agreement, absolute count difference and both F1 scopes. For each
mean, first average within group, then eligible groups per contributing cell
and cells equally; retain the conditional pair/group/cell denominators.
For timing, first take each supported group's median absolute first-event
difference and report q25/q50/q75 of those group medians using equal
conditional group mass within contributing cells and equal cell mass. The
weighted quantile is the lower inverse cumulative distribution, explicitly
preserving exact mass at boundaries. It is not a pooled-pair median.
Missing support yields null means or quantiles. All-silent reference F1 does
not establish repeatable firing; the active/timing summaries have zero
support or null values when applicable.

Each metric reports its contributing-cell count condition (below the
three-cell minimum, or count condition met only). Neither this count nor
any metric is a gate. The aggregate preserves all planned, excluded,
insufficient and scored denominator counts and exclusion reasons, but
contains no cell/group/repeat IDs, private source hashes or event times.
Strata and different horizons are not pooled. Overlapping pairs are not
independent, a reference score or time difference is not an intrinsic noise
floor, and donor independence is not established. Existing model/solver,
count, latency, voltage, event, resource and acquisition criteria remain
unchanged. No fit, parameter change, biological pass or model promotion
follows from this report.

## Synthetic-only checks

The fabricated unequal-repeat fixture uses two cells, three cohorts of four,
four and six repeats respectively (27 pairs; 6 silent/silent, 21 firing/firing).
The mean all-pair F1 is 0.875 with equal group/cell weighting, not 24/27
pooled. Active F1 is 0.75. Conditional group timing medians are 7.5 and 0 ms;
the lower inverse-CDF quantiles are 0, 0 and 7.5 ms. A mixed quartet has one
both-silent, one both-firing and four mixed pairs; agreement and all-pair F1
are 2/6, active F1 1/5 and mean absolute count difference 4/6.
Additional tests cover immutable input, exact matcher reuse, boundary events,
empty scopes, exclusions, minimum support, trusted digest mismatch,
malformed/missing/duplicate membership, incomplete observations, separate
horizons/strata, bounded arithmetic work and sanitized aggregate output.
The resource limits refuse oversize workloads rather than dropping records;
they are computational safeguards, not changes to scientific eligibility.
These checks demonstrate arithmetic/report semantics only, not neuronal
simulation or biological fidelity.
