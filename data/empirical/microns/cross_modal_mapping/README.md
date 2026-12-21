# MICrONS cross-modal cell mapping

This module validates explicitly documented correspondences between functional
recordings (for example, a DANDI/MICrONS functional cell identifier) and
structural MICrONS CAVE `pt_root_id` values.

It does **not** discover or infer correspondences. Numeric ID similarity,
shared species, anatomical region, or nearby coordinates are not sufficient
evidence of cell identity.

## Input format

Provide a JSON document with a `mappings` array. Each record must include:

- mapping_id
- source_dataset and source_release
- source_cell_id
- target_datastack and target_materialization_version
- target_root_id
- evidence_type and evidence_reference
- review_status: `verified`, `candidate`, or `rejected`

For `other_documented_evidence`, include `evidence_description`.

Only `verified` mappings are emitted in `verified_mappings`. Candidate
mappings are reported separately and must not be used as ground truth for
training or evaluation. Rejected/invalid records are preserved with reasons.

## Run

```bash
python -m data.empirical.microns.cross_modal_mapping \
  --input mappings.json \
  --output mapping-report.json
```

A valid schema record is still a provenance-checked assertion, not independent
proof. Review the cited publication/table, specimen identity, coordinate
registration, release and materialization versions before marking a mapping
verified. One-to-many correspondences need explicit biological justification.
