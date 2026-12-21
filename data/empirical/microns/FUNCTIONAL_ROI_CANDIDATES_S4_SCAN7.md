# MICrONS session 4 / scan 7: additional functional ROI candidates

## Purpose

Select additional, structurally mapped fluorescence ROIs from the already acquired session 4 / scan 7 mapping so that the single-ROI pilot can be expanded into a small multi-ROI descriptive dataset.

This is an acquisition shortlist, not a claim that the listed cells are a representative sample or that the mapping score measures biological identity.

## Provenance and join

- Dataset: MICrONS / DANDI:000402, subject `sub-17797`
- ScanUnit acquisition: session 4, scan 7; 8,395 rows.
- Manual functional-structural coregistration: materialization v1926; 19,175 source rows, with invalid/zero-root sentinels excluded.
- Join keys: `session, scan_idx, unit_id, field`.
- Join cardinality: one-to-one; 1,322 matched rows and 1,322 unique root IDs.
- Field 4 contains 566 matched ROI rows.
- Existing acquired pilot: field 4, mask 485, root ID `864691135842963683`.

All root IDs below are copied as exact integer identifiers from the joined CSV; do not round them through floating-point values.

## Candidate selection

Candidates were ranked by the recorded coregistration `score`, while requiring at least 150 µm Euclidean separation in ScanUnit coordinates from the existing mask 485 and from each previously selected candidate. This is a practical diversity heuristic only; it does not validate cell identity or functional independence.

| Priority | Field | mask_id | unit_id | pt_root_id | score | residual | volume | ScanUnit position (µm) | Distance from mask 485 (µm) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 766 | 3316 | 864691136100839029 | 14.21008 | 1.48422 | 268.84424 | (31, 300, 220) | 329.3 |
| 2 | 4 | 1136 | 3686 | 864691135741176683 | 13.28090 | 1.58050 | 372.63965 | (252, -660, 220) | 713.8 |
| 3 | 4 | 1126 | 3676 | 864691135272206865 | 13.13119 | 2.45651 | 305.20935 | (239, -350, 220) | 446.2 |
| 4 | 4 | 874 | 3424 | 864691135841697251 | 12.75490 | 3.30060 | 283.99550 | (-98, -332, 220) | 317.5 |
| 5 | 4 | 150 | 2700 | 864691135952516387 | 12.54440 | 3.70280 | 344.80865 | (88, -476, 220) | 481.7 |

The existing mask 485 has score 2.55280 and residual 12.42170 in this table. Its lower score is one reason to prioritize additional candidates, but it does not by itself establish that the pilot ROI is invalid.

## Acquisition workflow inputs

Workflow: `.github/workflows/microns-functional-trace-acquisition.yml`

For each candidate, dispatch with:

- `session=4`
- `scan=7`
- `field=4`
- `mask_id=<candidate mask_id>`
- `subject=sub-17797`
- `start_sample=0`
- `stop_sample=40000`

The 40,000-sample stop value was validated for the existing mask 485 trace. The selected ROI workflow independently checks each candidate's PlaneSegmentation row, DynamicTableRegion column mapping, and requested sample range; treat a failed validation as a stop condition rather than substituting another row or column.

The acquisition is bounded to one ROI and one time window via HTTP range reads. It must not download the full NWB asset. Keep each artifact's manifest and SHA-256 with the trace.

## Interpretation limits

- These are structurally mapped candidate ROIs, not confirmed transcriptomic or physiological cell types.
- A coregistration score/residual is not a probability of correct cell identity.
- Spatial separation does not imply independent activity.
- Calcium fluorescence traces are not direct spike trains.
- Do not infer causal connectivity from temporal correlation or co-fluctuation.
- Do not use these candidates for neuronal-dynamics calibration until multiple traces pass QC and the signal preprocessing/baseline semantics are understood.
