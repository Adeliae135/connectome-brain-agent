# MICrONS selected-cell connectivity pilot

This is a deliberately bounded acquisition path for the MICrONS public CAVE
datastack. It queries synapses only for explicitly supplied `pt_root_id`
values. It does not bulk-download the global synapse table, EM imagery,
segmentation volumes, meshes, or skeletons.

## Access

1. Create/accept the MICrONS CAVE user token under the official tutorial.
2. Store it as the GitHub Actions repository secret `CAVE_TOKEN`.
3. Obtain candidate root IDs from the official MICrONS cell/connectivity
   browser or a separately reviewed functional-to-structural cross-reference.
4. Run the manual workflow with no more than five IDs initially.

Official access and versioning guidance:
- https://tutorial.microns-explorer.org/python-tools.html
- https://tutorial.microns-explorer.org/quickstart_notebooks/04-cave-query-synapses.html
- https://tutorial.microns-explorer.org/materialization-version.html

## Local execution

```bash
python -m pip install "caveclient>=7,<9" pandas
export CAVE_TOKEN="..."
python -m data.empirical.microns.selected_cell_pilot \
  --root-ids 864691136968109774 \
  --version 1926 \
  --max-rows-per-direction 20000 \
  --output-dir ./microns-pilot
```

## Functional ROI mapping

The CAVE coregistration table identifies functional units by
`session, scan_idx, unit_id, field`; it does **not** directly identify NWB
ROI mask IDs. The official MICrONS DataJoint `ScanUnit` relation supplies
the explicit field-specific `mask_id` mapping. Export those rows to CSV
without changing identifiers, then run:

```bash
python -m data.empirical.microns.roi_mapping \
  --coregistration-csv microns-coregistration-manual-v1926.csv \
  --scanunit-csv scanunit-export.csv \
  --evidence manual \
  --output-dir microns-roi-join
```

Required ScanUnit columns: `session, scan_idx, unit_id, field, mask_id`.
The join uses all four keys and never guesses a match from anatomy or numeric
ID similarity. Ambiguous ScanUnit keys mapping to different masks fail closed;
identical duplicate rows collapse; unmatched coregistration rows remain in the
output with `mapping_status=no_scanunit_match`. Process manual and automated
coregistration exports separately. Verify release/version compatibility
before joining. A successful ROI mapping does not by itself mean the NWB
fluorescence trace has been acquired.

## Scientific constraints

- `pt_root_id` values are version-specific and can change with proofreading.
- A selected-cell query is not a representative sample of the full connectome.
- Functional correspondence must be established through a validated
  cross-reference; anatomical IDs alone do not prove correspondence.
- Review release terms and data-use requirements before redistribution or
  model training.
