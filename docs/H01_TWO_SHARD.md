# H01 C3 structural union across two pinned source shards

The second source object was acquired from the official [H01 release](https://h01-release.storage.googleapis.com/data.html)
at immutable GCS generation 1691593311327289, 197,434,059 bytes.
HTTP generation and length, provider MD5 and disk SHA-256 were verified.
It is a separate original from the previously pinned first shard. Raw files,
site identifiers and source rows remain local; only aggregate evidence is
published.

| Structural measure | First shard | Second shard | Exact union |
|---|---:|---:|---:|
| Source annotation records | 998,235 | 998,694 | 1,996,929 |
| Valid endpoint records | 962,656 | 962,960 | 1,925,616 |
| Unique segmentation vertices | 1,638,507 | 1,638,887 | 3,133,443 |
| Distinct directed segment pairs | 962,391 | 962,703 | 1,924,608 |
| Named pyramidal/interneuron participating segments | 1,005 | 954 | 1,786 |
| Named directed pairs | 549 | 525 | 1,067 |
| Named annotation multiplicity | 557 | 528 | 1,085 |
| Largest named weak component | 6 | 7 | 15 |
| Largest named strong component | 2 | 1 | 2 |

All original pre/post synaptic site-ID pairs are valid and unique within
each shard; the cross-shard intersection is zero. 486 directed segment
pairs occur in both shards (seven in the named subset), so preserve their
distinct annotations and sum multiplicities rather than discarding them.
Missing segmentation endpoints are not imputed. The exact soma identity
intersection uses the same strict/manual agreement rules as the prior
[soma proof](H01_SOMA_LINK_PROOF.md).

The larger graph is still highly fragmented at the named-cell subset:
720 weak components, 1,785 strongly connected components, only one
reciprocal pair (two directed edges). This is not evidence that cortex is
fragmented; arbitrary source sharding and conservative identity matching
omit most biological edges. A targeted relationship-index acquisition
around selected soma-linked identities is a better next circuit-data
strategy than interpreting these sparse fragments as a whole-cell network.
Source classes are not physiologically validated E/I signs, and no sign
mapping or dynamical model is promoted.

Reproduce locally with the two pinned Avro files and pinned soma CSV:
`python -m data.microconnectome.h01_two_shard --first <shard0> --second <shard1> --somas <csv> --output <new-summary.json>`.
Actual full-source processing was performed on free Dot-owned cloud CPU.
GitHub CI validates only small synthetic examples and the pinned aggregate,
not the large original sources.
