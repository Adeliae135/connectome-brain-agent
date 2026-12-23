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

## Interrupted scans

The discovery step has a 25-minute ceiling inside the 30-minute job, leaving
headroom for the existing artifact upload. A complete scan writes
`allen_mouse_pilot_candidates.json` as before; check its `failed_specimens`
even when the scan finishes. If interrupted, the artifact may instead contain
`allen_mouse_pilot_candidates.partial.jsonl`. This is a **partial journal**,
not a completed cohort or a resume file. The first record describes the run,
the selection record (when present) lists the deterministic sample, and each
subsequent complete line describes one candidate, below-threshold specimen,
or failed query. Missing specimen records mean **unprocessed or interrupted**,
not zero sweeps. Ignore an unterminated last line after interruption. A job
canceled before upload can still lose its artifact. The query limit, seed,
retry policy, and data downloaded per specimen are unchanged.

The workflow uses a fresh output directory. If you reuse paths at the CLI,
`--output` is replaced only after a complete run, so an interrupted run can
leave the **previous run's final JSON** beside the new partial journal. Do
not count that JSON as a result of the interrupted run. Give each run fresh
paths to keep its evidence separate: `--progress-jsonl` starts a new journal
and does not resume or append to an earlier run.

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

## Independent VISp replication cohort (2026-12-23)

The [expanded discovery, attempt 3](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51169849693) completed 100 of 100 selected mouse candidates, with zero failed specimens. Artifact ID `17622337857`, ZIP SHA-256 `ed8284981a141cd665b9b3f0ac76a5382bf6742ba9457ed246ef949966ce222d`. These are metadata, not traces.

Select one additional specimen per original pilot line, matching VISp layer and excluding the original donors. Candidate line, region, layer and donor IDs were cross-checked against the Allen RMA ApiCellTypesSpecimenDetail endpoint; EphysSweep metadata confirms negative and positive Long Square amplitudes. The following four are deliberately bounded and not selected by the fitted model's performance:

| Allen specimen | Line label | Area/layer | Donor ID | Long Square metadata rows |
|---|---|---|---:|---:|
| [570946690](https://celltypes.brain-map.org/experiment/electrophysiology/570946690) | Pvalb-IRES-Cre | VISp 6a | 569964901 | 36 |
| [514907630](https://celltypes.brain-map.org/experiment/electrophysiology/514907630) | Vip-IRES-Cre | VISp 4 | 514081103 | 22 |
| [534141324](https://celltypes.brain-map.org/experiment/electrophysiology/534141324) | Sst-IRES-Cre | VISp 6a | 531017852 | 29 |
| [485835016](https://celltypes.brain-map.org/experiment/electrophysiology/485835016) | Rbp4-Cre_KL100 | VISp 5 | 485673559 | 29 |

Source: Allen Institute for Brain Science, [Allen Cell Types Database](https://celltypes.brain-map.org/), [Terms of Use](https://alleninstitute.org/legal/terms-of-use), and [Citation Policy](https://alleninstitute.org/legal/citation-policy), reviewed 2026-12-23; noncommercial research only. The raw NWB recordings remain outside Git. The acquisition workflow accepts the explicit `original-20261221` cohort for reproducing the original four or `replication-20261223` for the second four; push-triggered runs originally selected only the replication cohort; the later Sst transfer cohort supersedes this default. Run IDs distinguish artifacts. Do not pool the two cohorts as a single training set before testing independent-cell transfer; check actual sweep quality, hashes, and protocol coverage after download. Matching layer and line does not establish identical cell type or population representativeness.

The `sst-transfer-20261223` acquisition cohort is now the push and manual default. The original and replication cohorts remain manual options. See [the locked transfer protocol](ALLEN_INDEPENDENT_VISp_REPLICATION_RESULTS.md) for selection provenance and evaluation before target traces were acquired.
