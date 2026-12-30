# Observed-motif boundary provenance and an opt-in fabricated circuit

## Structural basis and research boundary

Phase 2 of the [roadmap](AGI_ROADMAP.md) calls for source-traceable
actual topology and explicit unknown physiology, not anatomy-derived
weights. A separately completed Hemibrain v1.2 convergence diagnostic
found 1,282 observed targets common to the literal PAM and PPL1
source-label groups after excluding every KC and MBON prefix vertex.
704 targets had at least two distinct positive input sources from each
group. A common target therefore witnesses a convergent two-input
directed motif with three distinct source identities (the audited
source has no self-directions and the two source groups are disjoint).
These are observations within an adult Drosophila traced-adjacency
export, not measured synaptic function. No exact target, source IDs,
edges, or raw data are selected, recovered, or inferred here.
See [Hemibrain source scope](HEMIBRAIN_V12_STRUCTURAL.md).

The earlier KC/MBON study (#615) checked binary transport. The
[MICrONS tri-state diagnostic](MICRONS_FEEDFORWARD_OBSERVABILITY.md) (#632)
has no qualified individual directions. The Fish1
[reference bridge](FISH1_TEN_RECURRENT_REFERENCE.md) used separately
declared sign scenarios. The population-level compiler independently
samples pairs; it does not preserve an arbitrary observed individual
edge list. Its species vocabulary also does not include Drosophila.
Do not mislabel insect source evidence as human, unknown organism or a
mouse cortical layer. The new anatomy-only manifest preserves a literal
species label, exact observation scope and source digest, selection
receipt digest, individual direction provenance and boundary counts.

## Explicit observation contract

For every ordered nonself pair among three to eight anonymous slots
provide exactly one of:

- `POSITIVE`: a qualified source observation and positive literal contact
  multiplicity, not a weight.
- `NO_POSITIVE`: qualified complete query in the explicitly declared
  source scope; count zero **in that scope**, not a biological absence.
- `UNKNOWN`: unqualified/incomplete direction; count remains null.
  A missing row may not silently become either other state.

Every pair retains an opaque receipt reference. Both directions of
each slot's boundary (incoming and outgoing) must be explicit.
Known boundary observations conserve admitted positive pairs and
literal source contacts: internal qualified-positive count + observed
outside count = total admitted count. These totals refer only to
the pinned admitted source evidence; they do not bound biological
partners. Unknown boundary fields must all remain null. A known,
zero observed-boundary count and an unqualified boundary are distinct.
The manifest validates the contract, not the accuracy or permission
of a supplied external source receipt; admission remains a separate
source-specific verification.

Anatomical sign, conductance weight and delay remain null on all pairs.
The fixture does not equate contact multiplicity with conductance.
Receipt changes (including an otherwise identical graph with altered
boundary provenance or unknown-direction status) change the manifest
fingerprint. Fingerprinting preserves identity, not truth, and does not
authorize raw data publication.

## Frozen fabricated fixture

The test code fixes the entire artificial 3-slot observation before
evaluating it: positive 0→2 (2 contacts) and 1→2 (3 contacts);
qualified no-positive 0→1 and 2→1; unknown 1→0 and 2→0. Boundary
observations deliberately mix nonzero outside counts, a scoped zero
and unresolved counts. This fixture is invented for engineering
verification, not a recovered Hemibrain graph.

A separate `FabricatedScenario` explicitly binds the exact manifest
fingerprint and acknowledges `closed_observed_positive_projection`.
It supplies **every and only** observed-positive pair's engineering
sign, weight, and positive integer integration-step delay:

| Fabricated route | Engineering sign | Weight (nS) | Delay (steps) |
| --- | ---: | ---: | ---: |
| 0→2 | +1 | 0.25 | 1 |
| 1→2 | −1 | 0.125 | 3 |

The runtime view omits unqualified and scoped-negative pairs and all
external boundary partners by conscious modeling choice. This does not
convert absent/unqualified evidence to an anatomical zero. The exact
manifest remains unchanged. No assumptions for non-positive pairs,
missing positive assumptions, implicit boundary omission, invalid or
nonfinite parameter values, or mismatched receipts are accepted.
No population sampling or graph completion occurs. The fixture directly
constructs the existing heterogeneous AdEx configuration on CPU, with
caller-specified neuron parameters, conductance parameters, time step,
integration substeps and dtype. Its checkpoint provenance includes
the manifest and the fabricated scenario. **Real observed-source
manifests cannot build runtime configurations through this fixture**,
even when given a complete set of numerical assumptions.

## Next actual motif protocol (not executed)

After a separate authorization and exact original-source integrity
review, freeze a deterministic hash-ranked selection of one
common-target vertex and one inbound source from each of the two
source-label groups. Exclude all KC/MBON slots; retain the fixed
selection and any failure, never substitute a favorable example.
Preserve complete directed observations for all six possible ordered
pairs in the three-slot subset, including **any** other observed
positive internal edges. Verify same-release endpoint identity and
unique direction multiplicity against the exact source export. A
qualified no-positive state requires evidence of complete coverage of
its bounded query; otherwise it remains unknown. Account for all
admitted observed in/out directions and contacts crossing between the
selected slots and the rest of the verified source inventory, including
excluded-label partners outside the motif, with separate provenance
and explicit unknowns where incomplete. Compare independently computed
boundary totals and induced edge identities before admitting a manifest.
Keep raw graph, endpoint identities and identity-revealing commitments
private. No new source access is authorized by this protocol.

This would qualify a **structural** manifest only. It would not qualify
biological sign, weight, delay, reproducible firing, or a runnable model.
Any numerical dynamics study requires separate independently justified
parameters or explicitly authorized and separately identified engineering
scenarios; these are not introduced for actual observed sources here.
Keep all existing validation, runtime and promotion gates unchanged.

## Verification

```sh
python -m unittest discover -s tests -p test_observed_motif_fixture.py -v
```

The pure tests check exact direction inventory, null evidence, scoped
zero vs unqualified boundary, conservation/refusal, receipt binding,
edge-parameter completeness and observed-source rejection. The
additional Torch-dependent fixture instantiates the real reference
configuration and checks edge and checkpoint-provenance parity on the
fabricated three-slot graph only. It must be exercised in the ordinary
Torch-enabled CI. No original data or prior experiment is used.
