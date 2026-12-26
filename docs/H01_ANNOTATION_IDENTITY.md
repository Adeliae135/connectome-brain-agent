# H01 C3 exact annotation identity confirms the raw-code discrepancy

Follow-up to [the coordinate-matched type audit](H01_ANNOTATION_TYPE_CROSSCHECK.md).
Use the official release-specific Neuroglancer sharded by-ID index,
with [documented sharding](https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/sharded.md)
and [annotation encoding](https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/annotations.md).
From the 53 unique directed geometry matches with complete endpoints,
predeclare all five discordant matches and the first three concordant
matches by annotation ID. Retrieve their exact annotation records via
bounded HTTP byte range requests only (206 response, exact Content-Range,
stable GCS generation, compressed/decompressed extent limits).
Verify line geometry, display code, pre-synaptic segment ID, and
post-synaptic segment ID independently for every selected record.

All 8/8 meet all four checks, including all five raw-code 1/display-code 2
disagreements. Three concordant controls also match (one 1→1, two 2→2).
Just 10,862 bytes read from the sharded index and annotation records.
The prior official display mapping (1 blue/inhibitory, 2 yellow/excitatory)
is supported by this same annotation release. Raw-code disagreements are
not explained by matching the wrong endpoint IDs or wrong geometry, for
these eight records. An underlying model annotation is not a physiological
measurement. The sample is deliberately selected, so do not estimate an
overall error rate or substitute either unvalidated raw-code mapping or
blanket sign flips. Keep raw annotation and source-specific display
label distinct; no automatic polarity promotion.

Local cached bytes and hash evidence are retained and offline replay is
supported; never publish raw annotation IDs, geometry, relationship list,
or cache paths. Public report includes aggregate counts and hashes only.
To reproduce using the already pinned files, local cache directory and
explicit bounded network access:
`python -m data.microconnectome.h01_annotation_identity --source-dir <pinned-inputs> --cache <empty-cache-dir> --output <new-report.json>`.
Use `--offline` with the same locally retained cache for repeat validation
without network traffic. The CI runs small binary parsing fixtures and
pinned aggregate assertions only, not acquisition.
