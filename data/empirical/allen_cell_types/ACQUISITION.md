# Allen Cell Types pilot acquisition

This adapter downloads a deliberately bounded set of **mouse-only** Allen Cell
Types electrophysiology sweeps and writes reproducible derived artifacts. It is
an optional research-data tool; AllenSDK is not imported by the model runtime.

## Licensing gate

Review the [Allen Institute Terms of Use](https://alleninstitute.org/legal/terms-of-use)
and [citation policy](https://alleninstitute.org/legal/citation-policy) before
retrieval. The current terms restrict use to research or other noncommercial
purposes unless written permission is obtained. Commercial use or redistribution
is not authorized by this project. The CLI therefore requires an explicit
`--acknowledge-noncommercial-terms` flag. This is an acknowledgement gate, not
legal advice or a substitute for checking current terms.

## Install

Use an isolated environment and install the optional dependency:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-allen.txt
```

## Select specimens explicitly

First inspect the Allen Cell Types portal and select a small pilot set. The
adapter independently queries AllenSDK with
`CellTypesCache.get_cells(species=[CellTypesApi.MOUSE])` and rejects any
specimen ID that is not present in that mouse-only result.

```bash
python -m data.empirical.allen_cell_types.acquire \
  --specimen-id 123456789 \
  --output-dir ./allen-derived-pilot \
  --cache-manifest ./allen-cache/manifest.json \
  --acknowledge-noncommercial-terms
```

Replace the example ID with a real specimen ID selected from the mouse-only
query. Do not treat the example as a verified specimen. Run with one or a few
specimen IDs first; the command does not automatically download every specimen.

## Output and provenance

For each specimen the adapter writes:

- `specimen_<id>_derived_sweeps.npz`: valid sweep sample ranges converted from
  source current A to pA and voltage V to mV.
- `specimen_<id>_manifest.json`: specimen/sweep metadata, sampling rate,
  units and conversion factors, deterministic whole-sweep split assignment,
  runtime/SDK versions, source/derived checksums, and license notes.
- AllenSDK's own NWB cache remains outside Git. If the adapter can resolve the
  cached NWB path, it records its SHA-256. If it cannot, the manifest explicitly
  records `cache_path_not_resolved`; it never invents a checksum.

The deterministic split is assigned by complete sweep, not random time samples.
It currently uses a stable 70/15/15 hash partition. This is a reproducibility
baseline, not a stratified split: before fitting, inspect protocol classes and
ensure the held-out sweeps are suitable for the scientific question.

## Scientific boundaries

- This pilot calibrates mouse neuron dynamics. It is not human physiology and
  must remain separate from the H01 human connectome.
- The source NWB arrays are not modified. NPZ arrays are derived artifacts.
- Do not combine cells across species or infer E/I identity from unsupported
  metadata.
- LIF parameter fitting and held-out model evaluation are a later stage; data
  acquisition alone is not evidence that the current LIF model is biologically
  accurate.
- Cite the specific Allen specimen dataset and relevant primary publication
  according to the Allen Institute citation policy.
