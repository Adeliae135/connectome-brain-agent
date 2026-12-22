# Allen Cell Types pilot discovery workflow

The manual GitHub Actions workflow
`.github/workflows/allen-cell-types-pilot-discovery.yml` queries the Allen
Cell Types Database through the optional AllenSDK and creates a bounded,
reproducible list of **mouse-only** electrophysiology candidates.

## Run

1. Open **Actions → Allen Cell Types Pilot Discovery → Run workflow**.
2. Start with the defaults: 25 specimens, at least 5 sweeps, seed
   `20261221`.
3. Download the `allen-cell-types-mouse-pilot-candidates` artifact.
4. Review specimen IDs, anatomical metadata, sweep counts, and stimulus
   protocol coverage before selecting any recording for acquisition.

When the workflow is triggered by a push to main, it now performs an expanded
metadata scan with a limit of 100 specimens, a minimum of 15 sweeps, and seed
`20261222`. Manual runs retain the smaller defaults of 25 specimens, at least
5 sweeps, and seed `20261221`.

The workflow retrieves specimen and sweep metadata only. It does not download
NWB recordings, voltage/current traces, morphology files, or any bulk dataset.
The report is a hash-ranked convenience sample, not a probability sample and
not a biologically representative cohort.

## Next step: explicit acquisition

After reviewing the exact specimen metadata and the current Allen Institute
Terms of Use, acquire only explicitly selected specimen IDs with
`data.empirical.allen_cell_types.acquire`. That command requires
`--acknowledge-noncommercial-terms`, verifies each ID against the mouse-only
AllenSDK query, and writes per-specimen provenance manifests and checksums.

Do not put raw NWB files or derived recording arrays in Git history. Keep
mouse physiology separate from the human H01 connectome. The discovery report
does not constitute license approval, model calibration, or evidence of
biological fidelity.

See also:

- `data/empirical/allen_cell_types/README.md`
- `data/empirical/allen_cell_types/DISCOVERY.md`
- `data/empirical/allen_cell_types/ACQUISITION.md`
- `docs/BRAIN_DATA_REGISTRY.md`


The expanded discovery is intended to identify additional cells with enough
Long Square current-clamp coverage for passive and spiking calibration. It is
still a deterministic metadata sample, not a probability sample. Inspect
protocol counts and current-step coverage before acquisition; a minimum total
sweep count alone does not guarantee sufficient hyperpolarizing and
depolarizing levels.
