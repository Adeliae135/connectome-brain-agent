# MICrONS selected-cell connectivity pilot

This is a deliberately bounded acquisition path for the MICrONS public CAVE
datastack. It queries synapses only for explicitly supplied `pt_root_id`
values. It does not bulk-download the global synapse table, EM imagery,
segmentation volumes, meshes, or skeletons.

## Functional ROI mapping and streaming

The CAVE coregistration table identifies functional units by
`session, scan_idx, unit_id, field`; it does **not** directly identify NWB
ROI mask IDs. The official MICrONS DataJoint `ScanUnit` relation supplies
the explicit field-specific `mask_id` mapping. Export those rows to CSV,
join with `roi_mapping.py`, then stream one ROI:

```bash
python -m data.empirical.microns.roi_mapping \
  --coregistration-csv microns-coregistration-manual-v1926.csv \
  --scanunit-csv scanunit-export.csv --evidence manual

python -m data.empirical.microns.functional_trace_acquisition \
  --session 9 --scan 4 --field 2 --mask-id 1 \
  --dandiset-version 0.230307.2132 \
  --start-sample 0 --stop-sample 50000 \
  --output microns-functional-roi.npz
```

The trace reader uses the published DANDI NWB path convention for subject
`sub-17797`, HTTP range-backed HDF5 access, and reads only the selected ROI
column and sample window. It does not download the entire NWB asset. The
default DANDI version is pinned; do not silently mix versions.

Required ScanUnit columns: `session, scan_idx, unit_id, field, mask_id`.
The join uses all four keys and never guesses a match from anatomy or numeric
ID similarity. Ambiguous ScanUnit keys mapping to different masks fail closed;
identical duplicate rows collapse; unmatched coregistration rows remain in the
output with `mapping_status=no_scanunit_match`. Process manual and automated
coregistration exports separately.

## Bounded ScanUnit acquisition

A scan-specific exporter is available:

```bash
python -m data.empirical.microns.scanunit_acquisition \
  --session 7 --scan-idx 4 --max-rows 50000 \
  --output-dir microns-scanunit
```

It applies the `session` and `scan_idx` restriction in DataJoint before
fetching, requests at most `max_rows + 1` rows to detect truncation, and
aborts without writing a partial CSV if the cap is exceeded. The hard ceiling
is 100,000 rows. It validates both functional-unit and ROI-mask key uniqueness
and writes a SHA-256 manifest.

The manual GitHub Actions workflow
`MICrONS ScanUnit Mapping Acquisition` uses the free read-only release
database instance announced by a DataJoint maintainer:
https://github.com/AllenNeuralDynamics/openscope-community-predictive-processing/discussions/113
No user-specific credential setup is required. Optional repository Actions
secrets `MICRONS_DJ_HOST`, `MICRONS_DJ_USER`, `MICRONS_DJ_PASS`, and
`MICRONS_DJ_PORT` override the public defaults when an authorized alternative
endpoint is available. See `SCANUNIT.md` for details and caveats.

Official / primary references:
- MICrONS DataJoint schema: https://github.com/cajal/microns_phase3_nda
- MICrONS local database access instructions:
  https://github.com/cajal/microns-nda-access
- MICrONS CAVE and DANDI access overview:
  https://tutorial.microns-explorer.org/python-tools.html
- Published co-registration notebook (documents the ScanUnit mapping):
  https://docs.dandiarchive.org/example-notebooks/000402/MICrONS/coregistration/microns_nwb_coreg_notebook/

## Scientific constraints

- `pt_root_id` values are version-specific and can change with proofreading.
- A selected-cell query is not a representative sample of the full connectome.
- Calcium fluorescence is not a direct spike train; deconvolution/inference
  must be treated as a separate derived signal with its own assumptions.
- A structural-functional match is not evidence of causal influence.
- Review release terms and data-use requirements before redistribution or
  model training.


## Functional ROI image metadata inspection

After acquiring the selected fluorescence traces, inspect the exact NWB ROI
annotations and the imaging timebase without downloading image pixels:

```bash
python -m data.empirical.microns.functional_roi_metadata \
  --session 4 --scan 7 --field 4 \
  --mask-ids 485,766,1136,1126,874,150 \
  --output microns-roi-metadata.json
```

The metadata-only reader reports the selected rows' `mask_type`, image-mask
shape and nonzero-pixel count, and available CAVE/supervoxel/root/position
annotations. It also inspects the matching `TwoPhotonSeries{field}` shape and
compares ROI-response and imaging timestamps by nearest time. It does not read
TwoPhotonSeries pixel data or infer frame-index equivalence from array order.
Available `SegmentationImages{field}` average/correlation image shapes are
reported when present. Neuropil-named ROI response series are listed only if
they actually exist in the file; absence is not evidence of absence of
neuropil contamination.

A manual GitHub Actions workflow,
`.github/workflows/microns-functional-roi-metadata.yml`, runs this bounded
inspection and stores the JSON report as an artifact. Raw NWB data and image
pixels remain outside Git history.
