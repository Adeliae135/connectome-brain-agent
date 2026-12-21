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
