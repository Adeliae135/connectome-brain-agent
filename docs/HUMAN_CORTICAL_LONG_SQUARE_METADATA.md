# Independent human cortical long-square metadata (not L1)

The [Howard et al. 2022 data paper](https://doi.org/10.1093/gigascience/giac108)
links the immutable [DANDI 000293 release](https://doi.org/10.48324/dandi.000293/0.220708.1652).
It describes human cortical layers 2/3, 3c and 5, 600–1000 ms
hyperpolarizing/depolarizing current steps, rheobase and manual/automated
QC. The study retained some spontaneous firing and saturation; do not
assume all recordings qualify for our pipeline. This is a different
protocol and cohort, not L1 validation or a substitute for the earlier
one-second square-step gate. The source paper establishes scientific
scope, not asset-level eligibility or actual data acquisition.

DANDI 000636's exact author-to-session join was already exhausted
without a match in #342; frozen-noise metadata in #402 lacked QC.
This new step screens only official archive metadata. Require the
pinned version/DOI, publication, exclusively human species, public
open access, and a verified CC0-1.0 or CC-BY-4.0 license. Inventory
complete, maximum 300 rows, unique assets and paths. Select a fixed
seed, at most six distinct source path groups, 30 MB each and 60 MB
total; choose smaller files within each group to reduce transfer.
Exclude known identities and SHA-256 digests of all 50 previous
human clamp files. Public grouping tokens are internal selection
keys only; they are never emitted and do not establish independent
donors. No demographic or clinical table, raw file, model training,
or promotion. Any metadata mismatch means no partial candidate
promotion. Freeze exact asset IDs, bytes and SHA-256 before a separate
bounded raw QC experiment. The latter will verify actual units,
sampling, step duration, waveform shape and near-rheobase coverage
under a separately predeclared protocol; retain missing or failed
conditions without changes to the L1 criteria.

Initial [metadata run 51623961003](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51623961003), job 159566466130, artifact 17782659270, passed 42 tests but returned a release inventory/species mismatch and no pins. This was not a biological failure; no raw data was accessed. A bounded repeat records only counts of missing/matching taxonomy and release inventory fields, without changing the acceptance rule.

The [bounded diagnostic repeat 51624347324](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51624347324) (job 159567770198, artifact 17784485347) passed 43 tests. The provider reported 121 files and 201 subject groups, one species exactly human. The subject-group count exceeded the file inventory under our single-cell selection contract; no assets or raw bytes were acquired. Preserve [the exact report](../data/empirical/human_patchseq/cortical_long_square_final_metadata_qc.json). The source remains unverified for our selection, not a model failure; do not infer a donor-group count or repeat without new corroborating source evidence.
