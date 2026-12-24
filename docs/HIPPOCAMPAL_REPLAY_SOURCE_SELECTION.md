# Rat hippocampal replay source selection

Phase 3 needs empirical support for memory replay and consolidation,
separate from within-session human local count prediction and synthetic
STDP/retention experiments. Rat dorsal CA1 data are complementary, not
human connectivity or a mechanism established by recording alone.

Two fixed public source releases, based on the official archive
descriptions:

- [DANDI 000115](https://dandiarchive.org/dandiset/000115),
  0.210914.1732, DOI 10.48324/dandi.000115/0.210914.1732,
  57 files, four rats, archival control-cohort recordings reported by
  the later study. CC-BY-4.0 listed; exact access fields must verify.
- [DANDI 000629](https://dandiarchive.org/dandiset/000629),
  0.240627.0646, DOI 10.48324/dandi.000629/0.240627.0646,
  114 files, four rats, neurofeedback cohort. Archive lists CC-BY-4.0
  and OpenAccess. Not a randomized comparison inferred from metadata.

Metadata-only: verify exact published IDs, DOI, license, OpenAccess,
rat species and complete inventory. Exclude 56 prior known ID/digest
pins (50 human clamp, four full functional, two partial ECoG).
Rank distinct source path groups by fixed SHA-256 seed
`20261224-rat-ca1-replay-metadata`, smallest NWB per group,
up to two per source. Whole-file candidate cap 120 MB/240 MB per
source; larger pins range-only. Unknown source eligibility is explicitly
recorded; no credential workaround or raw signal access. No subjects'
path labels are reported. Actual published hashes must be checked
before bytes are decoded. No assertion that a smallest file contains
valid replay events: neural/time fields need separate source-specific
verification, and replay analysis requires a predeclared event rule
and controls beyond these metadata. No model promotion.
