# Next actual-connectome circuit validation: MICrONS feed-forward motif observability

**Status: blocked by the evidence, not by simulator performance.** No new
provider query, raw data, identifiers, or actual graph were accessed.
This note identifies one bounded new structural test and the precise
missing evidence required to execute it.

## Why this cohort, and why not claim a circuit yet?

- [H01 historical recurrent topology](H01_RECURRENT_TOPOLOGY.md) already
  tested the 13 cross-index positive directions among 15 segments and the
  nested stricter arm of nine directions. The
  [fresh raw-derived layer attachment](H01_FRESH_RAW_SOURCE_LAYER_ATTACHMENT.md)
  establishes 12 L2 and three L3 source labels, with 14 raw directions and
  all 14 endpoint labels known. It exports neither the per-slot mapping
  nor the endpoint adjacency; historical component identity is not verified.
  Do not combine those totals with old H01 edges or the A/B fold matrices.
- [FlyWire scale](FLYWIRE_SCALE.md) uses real source-derived nested
  subgraphs of 33/129/257 nodes, but the released summary does not publish
  their directed edges. The previous [matched topology control](FLYWIRE_TOPOLOGY_CONTROL_RESULTS.md)
  did not establish observed-topology superiority; repeating its test is
  not a new observed circuit validation. FlyWire source-assigned signs
  and model trajectories are not human physiological measurements.
- The [MICrONS six-ROI audit](MICRONS_SIX_ROI_ADMISSIBILITY.md) is a separate
  mouse imaging/EM correspondence source. It documents six candidates
  and 240,000 fluorescence sample positions, but no independently
  confirmed biological identity, no qualified same-materialization
  directed observation among the 30 ordered nonself directions and no
  common timestamp-alignment witness among the 15 unordered ROI pairs.
  It is particularly relevant to structure-to-activity research.

## The new diagnostic

Test for **non-induced observed feed-forward motifs**, three distinct
roles x, y and z with directed observations x→y, y→z and x→z. Extra
directions are allowed; no physiological timing or fixed feed-forward
behavior is assumed. This asks whether the source provides both a
directed route and a two-edge alternate route from one vertex to
another, a useful prerequisite to compare structural routes in a
future bounded circuit model. It does not assert that either route
transmits a signal, that the model can predict activity, or that
absence of a source annotation proves absence of a synapse.

For every ordered nonself pair use one of three states:

- Positive: exact qualified observation with at least one source edge.
- No positive: a qualified, complete directional observation in the
  explicitly bounded source scope yielded no positive record. Not
  anatomical absence across tissue/time.
- Unknown: no qualified observation receipt, including incomplete
  queries and unobserved directions.

A motif is confirmed by the available observations only if all three
required directions are positive. A motif is ruled out **in the
specified source scope** if at least one required direction has a
qualified no-positive result. All remaining templates are unresolved.
The monotone count over anonymous six-slot completions is minimized
when every unknown direction is absent and maximized when every
unknown direction is present. This is a logical constraint diagnostic
on a binary completion, not a tissue-wide bound, inferred graph,
probability estimate or new observed motif count. The number counts
ordered role assignments: a completely connected directed three-node
graph has six assignments, not just one unordered triad.

The existing exact [public receipt](../data/empirical/microns/six_roi_admissibility_receipt.json)
has SHA-256 `c1ac13f063c0623b515431b91b6b9e991c9b5788e0a8e8b36d40307d2d39834c`.
Its 0/30 qualified directions permit only an all-unknown matrix.

| Public receipt-derived diagnostic | Count |
| --- | ---: |
| Declared candidate slots (not independently verified individual cells) | 6 |
| Required directed observation receipts | 30 |
| Qualified / unqualified directed receipts | 0 / 30 |
| Positive or absent edge counts in public receipt | Both null |
| Ordered motif templates (6×5×4) | 120 |
| Confirmed / ruled out by available qualified receipts | 0 / 0 |
| Unresolved templates | 120 |
| Completion interval (anonymous combinatorial possibilities) | 0–120 |
| Actual biological motif count | Not established |

## Exact next validation, once evidence is separately authorized

1. Before observing new edges, freeze the same six candidate roots in
   their documented session/scan/unit/field and their same materialization
   (historically v1926), including independently checked unique endpoint
   identity, release provenance, and authorized scope. Do not substitute
   a different cohort or infer mapping from adjacent numeric IDs.
2. Record the 30 ordered nonself queries for this exact cohort and
   version. Preserve endpoint identity checks, source receipt hashes,
   query completeness/pagination, duplicate distinct source edge
   accounting, direction and all missing/pending/unqualified outcomes.
   Keep underlying identifiers and per-edge private evidence in
   authorized storage. No incomplete query may be marked no-positive.
3. Freeze the complete observation-state matrix on anonymous slots; use
   the count helper and an independent sum of |out(x) ∩ in(z)| over each observed-positive
   x→z, using only observed-positive nonself directions, to cross-check
   the confirmed non-induced motif count (require exact agreement).
   A single all-positive triple constitutes a positive observation-scope
   diagnostic only; absence of any confirmed triple is inconclusive
   while unresolved templates remain. Report all 120 templates, not only
   successes, and preserve every negative or unqualified result. Do not
   lower existing source-circuit gates.
4. **Not part of this diagnostic:** any activity comparison still requires
   independently qualified common NWB asset, trace/ROI mapping, exact
   timestamp evidence and signal QC plus an explicit excitation/sign,
   conductance and delay model and held-out physiological evaluation.
   Anatomical observation alone cannot establish causal neural dynamics.

This protocol is a prospective data requirement, not authorization to
reopen original sources or query any restricted service. It neither
resolves nor alters the original MICrONS/H01/FlyWire qualification gates.

## Offline verification

```sh
python -m data.empirical.microns.feedforward_observability
python -m unittest discover -s tests -p test_microns_feedforward_observability.py
```

The standard-library tests exhaustively compare all 729 three-vertex
tri-state matrices against the extrema of their binary completions,
verify explicit-direction coverage and source-pin refusal, and freeze
the actual public documentary gap. No graph extraction, simulation,
raw source access, prior benchmark rerun or model promotion occurs.
