# Allen Cell Types electrophysiology acquisition plan

## Intended use

Use a small, species-filtered subset of Allen Cell Types intracellular current-clamp
recordings to calibrate and evaluate the first LIF neuron baseline. The first
pilot should use **mouse specimens only**. Keep these recordings separate from
the human H01 connectome; do not merge mouse cell parameters into human neurons
without a separately justified cross-species model.

The database includes electrophysiology and morphology for single-cell
characterization. Electrophysiology recordings are distributed as NWB files;
each sweep exposes injected current, recorded voltage, sampling rate, and valid
index range through AllenSDK.

## Reproducible selection and download

1. Install AllenSDK in an isolated research environment (it is not a core runtime
   dependency).
2. Query the Cell Types Database for mouse cells only using
   `CellTypesCache.get_cells(species=[CellTypesApi.MOUSE])`.
3. Select a bounded pilot subset and record each exact specimen ID and returned
   metadata. Do not infer cell identity or region from a filename.
4. Retrieve sweep metadata with `get_ephys_sweeps(specimen_id)`; retain the
   original sweep number, stimulus name/description, stimulus amplitude, and
   quality-related metadata.
5. Retrieve the NWB recording with `get_ephys_data(specimen_id)`. Use
   `get_sweep(sweep_number)` to obtain stimulus, response, sampling rate, and
   `index_range`. Use only the valid sample range, preserving the original
   arrays and metadata.
6. Preserve raw source units (A and V) in the source archive. Convert only in a
   derived analysis artifact: current A → pA (×10^12), voltage V → mV (×10^3),
   and sampling rate Hz → time step ms (1000 / Hz).
7. Save a manifest containing source URL, retrieval timestamp, specimen metadata,
   sweep metadata, SHA-256 of each downloaded NWB file, SDK version, unit
   conversions, selected sample range, and train/validation/test assignment.
8. Keep raw NWB files out of Git history. Store only manifests, acquisition
   scripts, small derived summaries, and checksums in the repository.

## Calibration protocol

- Fit passive membrane time constant and input resistance on subthreshold
  current-injection sweeps first.
- Fit threshold, reset, and refractory behavior on separate suprathreshold
  sweeps.
- Hold out complete sweeps (not random time samples) for validation.
- Compare voltage traces, spike count, first-spike latency, inter-spike
  intervals, and rheobase-related behavior.
- Report parameter uncertainty and per-sweep error; do not tune and evaluate
  on the same sweep.
- Compare against a simple baseline and, where useful, the Allen-provided GLIF
  model as a reference. Do not copy its performance claims to our model.

## Licensing and attribution gate

The current Allen Institute Terms of Use restrict use of its Content to research
or other noncommercial purposes unless otherwise agreed in writing. Commercial
use or commercial redistribution requires written permission from the Allen
Institute. Therefore this source may be used in this research prototype only
under those terms; do not incorporate it into a commercial model, product, or
service without obtaining the necessary written permission and reviewing any
dataset-specific terms.

Required public attribution must follow the Allen Institute citation policy.
For scientific publications, cite the relevant primary publication and the
specific dataset. Store the exact specimen URL and source citation in every
derived artifact manifest.

## Official references

- Allen Cell Types Database API:
  https://brain-map.org/support/documentation/cell-types-database-api
- AllenSDK Cell Types and NWB access:
  https://alleninstitute.github.io/AllenSDK/cell_types.html
- AllenSDK CellTypesCache methods:
  https://alleninstitute.github.io/AllenSDK/allensdk.core.cell_types_cache.html
- Allen Institute Terms of Use:
  https://alleninstitute.org/legal/terms-of-use
- Allen Institute citation policy:
  https://alleninstitute.org/legal/citation-policy
- Gouwens et al. (2019), *Classification of electrophysiological and morphological neuron types in the mouse visual cortex*:
  https://doi.org/10.1038/s41593-019-0417-0
