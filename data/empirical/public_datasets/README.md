# Public neuroscience dataset discovery

This package performs **metadata-only** discovery against public neuroscience
catalogs. The first provider is the DANDI Archive read API.

## DANDI discovery

Run a bounded catalog search and resolve the known candidate Dandisets:

```bash
python -m data.empirical.public_datasets.discover \
  --max-pages 2 \
  --page-size 100 \
  --output ./public-dataset-discovery/dandi-report.json
```

Search selected topics only:

```bash
python -m data.empirical.public_datasets.discover \
  --query "connectome" \
  --query "Neuropixels" \
  --dandiset-id 000409 \
  --dandiset-id 000402 \
  --max-pages 1 \
  --output ./dandi-targeted-report.json
```

The tool queries the public DANDI API, resolves Dandiset and version metadata,
and writes a JSON report. It does not list every asset, download NWB/Zarr
payloads, or modify `data/brain_data_registry.json`.

The query and page limits are deliberate: broad searches can return many
records and metadata-only discovery should remain cheap and reproducible.
The default candidate-resolution cap is 200 Dandisets per run. Raise it only after reviewing the initial report and available API capacity.

## Important interpretation rules

- A catalog result is a discovery lead, not proof that every file is public.
- The selected version, asset count, size, species and license may be missing
  or release-specific; the report preserves missing values rather than guessing.
- Verify the exact version's license, consent, restrictions, attribution and
  model-training rights before acquiring or using data.
- Different species, brain regions, modalities and measurement scales must
  remain separate.
- Neural activity, calcium fluorescence, transcriptomics, MRI connectivity and
  static EM connectomes are not interchangeable measurements.

## Manual GitHub Actions run

The `Public Neuroscience Dataset Metadata Discovery` workflow is manual-only.
Open Actions, select that workflow, and run it with a bounded page count. The
workflow uploads the JSON report as a 30-day artifact. It does not download
scientific data files or write into the repository.

## Allen Brain Cell Atlas manifest inventory

Install the optional provider package:

```bash
python -m pip install git+https://github.com/alleninstitute/abc_atlas_access.git
```

Then inspect available release manifests, directories, file names and
provider-reported directory sizes:

```bash
python -m data.empirical.public_datasets.discover_abc_atlas \
  --cache-dir ./.cache/abc_atlas_metadata \
  --output ./public-dataset-discovery/abc-atlas-report.json
```

This initializes the documented `AbcProjectCache` and reads its manifests and
inventory methods only. It does not call file download methods or retrieve
expression matrices, image volumes, or other scientific payloads. The cache
directory may contain small manifest/cache metadata needed by the official
library; do not commit it.

## File-level inventory and byte-budget planning

Inspect a specific Dandiset version without downloading any scientific assets:

```bash
python -m data.empirical.public_datasets.asset_plan \
  --dandiset-id 000409 \
  --version 0.240827.1809 \
  --max-pages 10 \
  --max-total-gb 5 \
  --max-asset-gb 2 \
  --extension .nwb \
  --output ./public-dataset-discovery/ibl-asset-plan.json
```

The planner reads paginated asset metadata (paths, identifiers and sizes), then
creates a deterministic selection manifest constrained by both a total byte
budget and a per-asset byte budget. Unknown-size assets are never selected.
Zarr assets are excluded unless `--include-zarr` is explicitly supplied; when
enabled, Zarr metadata is queried separately and `.zarr` assets are included
in the candidate set. The planner never downloads payloads.

A manual-only GitHub Actions workflow, **DANDI Asset Inventory and Byte-Budget
Plan**, accepts a Dandiset ID, version, and size limits and uploads the report.
The default example budget is 5 decimal GB total and 2 decimal GB per asset.
These are planning limits, not an automatic download authorization.

Before any later download step, review the selected manifest, exact release
license/consent terms, storage availability and the scientific value of each
file. Use the official DANDI CLI for downloads of approved individual assets;
do not download an entire Dandiset by default. The DANDI documentation
describes single-file and subject-filtered downloads:
https://docs.dandiarchive.org/user-guide-using/accessing-data/downloading/

## Research-value ranking and storage efficiency

Rank registry records against a specific modeling objective using only explicit
registry metadata. This is a transparent heuristic for triage, not a scientific
quality score:

```bash
python -m data.empirical.public_datasets.value_rank \
  --target neuron_dynamics \
  --species mouse \
  --spatial-scale micro \
  --rank-by score \
  --output ./public-dataset-discovery/neuron-dynamics-ranking.json
```

Supported targets are `neuron_dynamics`, `connectivity`, `cell_identity`,
`population_behavior`, and `multiscale_integration`. The score reports
matched modality, data-type and simulator-role evidence, temporal metadata,
registry-priority adjustment, and license-review readiness. Use
`--rank-by value_per_gb` only when a record contains a known byte size;
records without size remain explicitly marked unknown and are not assigned a
fabricated efficiency value.

The scoring profile and weights are versioned in `value_rank.py`. Species and
spatial scale filters are applied before ranking; records are never merged
across species or scales. The score does not establish representativeness,
data quality, causal validity, or whether the data can legally be used for
training. Verify release-specific license, consent and access conditions
before acquisition.

A manual-only GitHub Actions workflow, **Neuroscience Dataset Research-Value
Ranking**, runs the same report generator and stores the JSON result as a
30-day artifact. It does not download data or modify the registry.

## Complementary dataset portfolio selection

Select a small set of records that adds complementary evidence for one
research objective, without pooling species:

```bash
python -m data.empirical.public_datasets.portfolio \
  --target neuron_dynamics \
  --species mouse \
  --max-datasets 5 \
  --output ./dataset-portfolio/mouse-dynamics.json
```

The selector uses greedy marginal evidence coverage across modalities,
data types, simulator roles and time-resolved availability. It prefers new
evidence over repeated metadata signals; ties prefer smaller known records
and then stable dataset IDs. A hard byte budget excludes records with unknown
sizes and records that would exceed the remaining budget. Without a hard byte
budget, unknown-size records may be ranked but the portfolio's total size is
reported as unknown.

**Species is mandatory.** A registry record whose species field lists multiple
species is excluded unless a specimen-level species-partitioned record is
provided. Spatial scale can be constrained independently. This is a
metadata-level selection heuristic, not proof that measurements are
biologically compatible or directly joinable. Each selected dataset still
requires specimen/subject-level compatibility checks, release-specific license
and consent review, and scientific validation before model integration.

A manual-only GitHub Actions workflow, **Neuroscience Dataset Complementary
Portfolio**, produces the same JSON report as a short-lived artifact. It does
not download scientific data or modify model parameters.

The registry currently does not contain verified byte sizes for most dataset
records. Therefore, a hard `--max-total-gb` budget will conservatively exclude
records whose sizes are unknown. To use a hard budget, provide an audited JSON
map of registry dataset IDs to verified byte counts:

```json
{
  "registry-dataset-id-from-data-brain-data-registry.json": 1234567890
}
```

Pass it with `--size-overrides ./verified-dataset-sizes.json`. The key must be an exact `dataset_id` from the registry; the numeric value
above is illustrative only, not a measured dataset size. Real values must
represent the actual intended acquisition scope (not a portal's entire
archive size or an incomplete asset-plan selection). The tool validates IDs
and non-negative integer byte counts; it does not infer sizes from archive
totals. Without verified sizes, run the selector without a hard byte budget
and treat storage as unresolved rather than pretending it is bounded.
