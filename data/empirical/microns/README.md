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

The script refuses missing credentials, invalid IDs, unavailable materialization
versions, and queries exceeding the configured row cap. It writes a CSV and a
manifest containing the materialization timestamp, query scope, per-cell row
counts, byte size, and SHA-256 digest. The token is never written to artifacts.

## Scientific constraints

- `pt_root_id` values are version-specific and can change with proofreading.
- The default materialization version is pinned to 1926; do not silently compare
  outputs from different versions.
- A selected-cell query is not a representative sample of the full connectome.
- Functional correspondence must be established through a validated
  cross-reference; anatomical IDs alone do not prove correspondence to DANDI
  functional recordings.
- Review release terms and data-use requirements before downstream redistribution
  or model training.
