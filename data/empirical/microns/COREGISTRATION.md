# MICrONS functional-to-structural coregistration

The official MICrONS annotation documentation identifies two cross-modal
functional registration tables:

- `coregistration_manual_v4`: manually verified matching; lower coverage.
- `coregistration_auto_phase3_fwd_apl_vess_combined_v2`: automated matching;
  larger coverage but not manually verified.

This acquisition workflow queries the manual table by default. The automated
table is opt-in and is written to a separate CSV. It never silently merges the
two evidence classes.

Official sources:
- https://tutorial.microns-explorer.org/annotation-tables.html
- https://docs.dandiarchive.org/example-notebooks/000402/MICrONS/coregistration/microns_nwb_coreg_notebook/

## What the join means

The CAVE table provides:
- structural cell identity: `pt_root_id` (and nucleus annotation `id`)
- functional unit identity: `session`, `scan_idx`, `unit_id`
- registration quality metadata: `residual`, `score`, and `field`

The official DANDI notebook explains that NWB PlaneSegmentation uses field-
specific `mask_id` values, while the CAVE table uses `unit_id`. A separate
`ScanUnit.pkl` table maps these using `session`, `scan_idx`, `field`, and
`unit_id`. Therefore this workflow establishes a validated unit-to-EM
cross-reference, but does **not** claim that unit IDs are NWB ROI mask IDs.

## Run in GitHub Actions

Add the repository secret `CAVE_TOKEN`, then run the manual workflow
`MICrONS Functional-Structural Coregistration`.

The default run acquires only the manually verified table. To also acquire
automated matches, explicitly enable `include_automated`. Both outputs retain
their distinct evidence labels.

Artifacts contain derived CSVs and a manifest with materialization version,
timestamp, row counts, duplicate statistics, file sizes, and SHA-256 hashes.
No NWB files, EM imagery, segmentation volumes, or global synapse table are
downloaded.

## Scientific constraints

- Do not treat automated matches as manually verified ground truth.
- Repeated root/unit pairs may occur across imaging fields and are preserved.
- Keep the materialization version with every downstream root ID.
- The cross-registration table does not contain functional traces; those must
  be streamed separately from DANDI:000402 once a recording is selected.
