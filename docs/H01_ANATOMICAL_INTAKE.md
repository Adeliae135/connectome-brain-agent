# H01 evidence-bound anatomical intake

This is a bounded Phase 3 integration checkpoint, linking the [H01 observed structural pulse proof](H01_RECURRENT_TOPOLOGY.md) to the repository's existing [anatomical circuit schema](BIOLOGICAL_CORTICAL_MICROCIRCUIT.md). It does not establish a functioning human region-specific circuit or change the default brain runtime.

## Evidence and region boundary

Reconstruct the anonymous component from the locally verified artifacts used by #525 and #528. Verify the pinned anatomy schema, compiler and topology/reconciliation source blobs, the exact #525 aggregate digest, and the #528 aggregate SHA-256 `0002f36ebb62f844efc661f4407ce548d385f8d2c668fa0af754224e51c29407`. The unchanged #528 replay revalidates both source shards, selected component, relationship/geometry evidence, and original independent by-ID receipts; this intake additionally compares its coverage and both Boolean propagation arms to #528. No replacement sources or network requests.

The only anatomical region admitted is an explicitly **partial human cortical sample**, with area, atlas correspondence, cortical layer, and complete-cell identity unassigned. Each internal typed population record denotes exactly one selected segmentation vertex, not a validated individual cell or a proposed neuron count. A private graph spec carries species, source release, evidence class and derived transformation for every represented vertex and pair. Do not identify excitatory/inhibitory physiology from morphology or source/display annotation codes.

Two internal specs are constructed separately, never merged:

- **Cross-index structure:** 15 segmentation records and 13 verified positive directed pairs from the exact matching relationship indexes.
- **Strict raw-centroid structure:** all 15 segmentation records, but only the 9 directed pairs additionally corroborated by a unique raw centroid in both expected indexes.

Every strict pair retains both evidence descriptions. The 15 unavailable and 3 discrepant pairs remain outside both graphs; the 4 broader-only pairs are withheld from the strict arm, not declared absent. The matched annotation counts (35 and 9) are audit counts, **not assigned synapse counts or weights**. Unknowns include connection probability, weight, delay, receptor and synapse class, presynaptic polarity, cortical area, cell class beyond segmentation-vertex status, layer, projection class, and complete-cell identity. No new edge or cycle is supplied.

The specs remain local memory objects. The public report contains only counts, evidence totals, coverage and qualification status. No record ID, slot list, geometry, source identifier, endpoint map or private fingerprint value is exported. Canonical fingerprint order invariance is tested without exposing the fingerprint.

## Fail-closed runtime boundary

The existing `BiologicalCircuitSpec` can represent incomplete structural evidence; its ordinary compiler requires connection probability, weight, delay and known presynaptic polarity. This experiment calculates those missing-attribute counts without invoking a simulator. It must block compilation, not quietly substitute a nominal conductance or generic neuron. An optional CPU refusal check calls the original compiler, with one abstract slot per represented segment solely to reach its required-field validation, and must fail on missing probability before any topology sampling. No parameter is injected and no runtime is constructed. If Torch is unavailable, the report records `not_run_torch_unavailable`; source/schema checks still run.

The tests include an entirely synthetic positive compiler control (`MODEL_ASSUMPTION`) with explicit, artificial parameters, and an unknown-sign synthetic rejection control. They are not experimental H01 or mouse anatomy. The existing architecture workflow installs Torch and runs the real compiler test; the reused H01 small-CPU workflow runs the structural and pinned-fixture tests without adding a PyTorch installation. No GPU, default activation or model promotion is involved.

## Actual offline result

The two verified structural specs contain 15 segmentation vertices each. The first includes 13 derived relationships; the strict subset includes 9, each with two evidence records. Both retain all 15 vertices with unknown cortical area/layer and polarity, and their canonical-order fingerprint invariance passed. The source and both propagation-arm aggregates exactly reproduce #525/#528.

| Qualification field | Cross-index arm | Strict arm |
| --- | ---: | ---: |
| Derived relationship evidence records | 13 | 18 |
| Unknown connection probability | 13 | 9 |
| Unknown conductance weights | 13 | 9 |
| Unknown transmission delays | 13 | 9 |
| Unknown presynaptic polarity per edge | 13 | 9 |
| Unknown polarity, area, and layer per vertex | 15 | 15 |
| Runtime readiness | Blocked | Blocked |

Local Torch was unavailable; the actual compiler check was **not run** for either arm. The non-executing existing-requirements gate blocked both. This is an anatomical schema/provenance integration measurement, not a firing, runtime, recurrence or learning evaluation. Aggregate SHA-256: `5bd04238556917e75854fff8260d0054f976bc0d6e21b6cee9efb58e699459b0`.

## Reproduction

Run only with the same verified local source files and caches as #528. The public report fixture can be tested without these raw sources; no raw source is committed. The optional compiler check requires the repository's ordinary installed Torch CPU environment; absence is reported honestly.

```sh
python -m pytest -q -rs tests/test_h01_anatomical_intake.py tests/test_h01_recurrent_topology.py tests/test_h01_network_reconciliation.py
python -m data.microconnectome.h01_anatomical_intake \
  --first /local/H01/export000000000000 \
  --second /local/H01/export000000000001 \
  --somas /local/H01/somas.csv --info /local/H01/synapses-info.json \
  --local /local/H01/component-cache --previous /local/H01/pair-cache \
  --output /tmp/h01-anatomical-intake.json --check-compiler
```

Until independent physiological sign, connection strength/delay, source identity, and region placement are established, no H01 topology from this partial component qualifies for functional recurrent or cross-region circuit activation.
