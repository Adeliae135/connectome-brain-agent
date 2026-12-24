# Allen Institute synaptic physiology source selection

Phase 2–3 needs measured synaptic strength, kinetics and short-term
plasticity, not inference from structural graphs or single-cell waveforms.
The [official Allen Synaptic Physiology resource](https://brain-map.org/our-research/connectivity/synaptic-physiology)
summarizes simultaneous patch-clamp recordings in human and mouse cortex.
The source reports hundreds of human chemical connections and many more
mouse connections. These are source descriptions, not project acquisition
or measurements yet. Species and preparations must remain separate.

The [AWS Open Data Registry](https://registry.opendata.aws/allen-synphys/)
identifies public unsigned S3 bucket allen-synphys, us-west-2.
[Official database documentation](https://aisynphys.readthedocs.io/en/current-release/database_access.html)
describes derived SQLite release versions. The initial unsigned bucket list returned HTTP 403 despite archive
documentation; do not retry it or seek credentials. The provider's
[aisynphys release manifest](https://github.com/AllenInstitute/aisynphys/blob/download_urls/download_urls.json)
explicitly publishes small database filenames and its canonical object
host. Audit that public manifest and HEAD only the latest stable small
object (max 240 MB); if object metadata itself is forbidden or over
budget, stop and retain that outcome. No full/medium or alternate-host
fallback.
Provider ETag and size are immutable selection pins, not a verified
cryptographic digest. No database bytes or human record content in this step.

[Allen Terms of Use](https://alleninstitute.org/legal/terms-of-use)
limit use to research/noncommercial purposes unless further permission
is granted and require appropriate attribution and their freedom-to-innovate
conditions. Keep this dataset and derived aggregate evidence research-only;
do not redistribute raw records, use commercial training, incorporate
data into deployed weights, or assume a more permissive license.
A later acquisition step must separately validate exact object metadata,
compute a byte checksum, safely open SQLite read-only without extensions,
and use only allowlisted aggregate neural/species fields without subject,
demographic, clinical or identifying information. No model promotion.


## Actual metadata verification (PR #395)

[Workflow 51598043434](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51598043434)
passed 35 tests. The official provider manifest and public HEAD verified
`synphys_r2.1_small.sqlite`, schema version 22, 176,771,072 bytes and
provider multipart ETag. No database byte read at this stage.
Frozen metadata: `data/empirical/allen_synphys/database_manifest.json`.

## Predeclared research-only acquisition and aggregate QC

Reverify exact prior manifest/HEAD; require matching HTTP status,
length, ETag and modification time with If-Match and no host fallback.
Compute SHA-256 and verify disk round-trip; provider ETag is not a SHA.
Temporary storage only, no database artifact upload. SQLite immutable
read-only, trusted schema off, query-only, no extensions; structural
quick check and schema verification.

Use only source-defined columns in [official schema](https://github.com/AllenInstitute/aisynphys/tree/current-release/aisynphys/database/schema):
slice species and internal join keys, manually classified ordered pair
connection status, synapse type/latency/resting PSP/PSC amplitudes and
kinetics, QC-passed scalar 50 Hz short-term dynamics. Aggregate human
and mouse separately, excitatory and inhibitory separately; retain
missing/invalid counts, median/IQR for at least five valid records.
No raw waveform, BLOB, pickle, demographics, clinical, subject IDs,
coordinates or patient-level output. No new connection probabilities
inferred from unknown/unprobed pairs, no model promotion.
