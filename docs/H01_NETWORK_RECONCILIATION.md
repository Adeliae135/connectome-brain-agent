# Bounded H01 relationship and raw-geometry reconciliation

The [two-shard structural union](H01_TWO_SHARD.md) and [targeted pair identity proof](H01_RELATIONSHIP_PROBE.md) establish two distinct types of evidence: raw exported site pairs and the separately published relationship/by-ID annotation indexes. They do not establish an exact annotation crosswalk for the whole shard. This experiment selects the largest named weak component using the two pinned export shards and exact soma-segment linkage before reading relationship results. Only a bounded component is examined; there is no new network access in this replay.

The cached relationship evidence is interpreted in three states: present, a validated absent index entry, or unavailable. The latter cannot be interpreted as an empty list. A validated absent *index entry* is not evidence of biological absence. Explicit gzip/minishard extent and key checks, cross-index annotation ID/geometry/code equality, duplicate identity rejection, and the exact source pins are maintained. No raw identifiers, geometry, or cached bytes are published. Receipt digests are aggregate audit evidence; each local cache must retain its original generation and source identity information.

For every ordered pair with both relationship lists available, intersect annotation identifiers and verify exact matching geometry and display codes. Compare raw exported centroid geometry converted to the documented float32 representation against the same lists without fitting or approximate matching. A pair-level intersection is not necessarily an annotation-level match. Keep source disagreements and unavailable pairs separately. Independently replay the two by-ID annotations previously verified for the selected pair; do not generalize those checks to all other pairs.

## Reproduction

Use the original pinned Avro files, soma table and synapse metadata, and the already acquired local caches. The adapter never makes network requests or populates missing caches. Missing caches are reported, not silently replaced. No raw file is copied into the repository. Public CI uses only bounded fixtures and the pinned aggregate report.

```sh
python -m data.microconnectome.h01_network_reconciliation \
  --first /local/H01/export000000000000 \
  --second /local/H01/export000000000001 \
  --somas /local/H01/somas.csv --info /local/H01/synapses-info.json \
  --local /local/H01/component-cache --previous /local/H01/pair-cache \
  --output artifacts/h01-network-reconciliation.json
```

This is partial human cortical segmentation topology, not complete cells, a whole brain, synaptic conductance, physiological sign, or validated cognition. Do not promote it to the production circuit without explicit missingness and provenance. The source disagreement remains unresolved pending independently permitted corroboration.

## Actual offline replay

The exact report SHA-256 is `c2949aa31de8f135d28248189c1d1c5665925912d41aee7c9f9d437f8c273555`.

- Selected 15 segmentation vertices, with 27 present relationship lists, 2 verified absent index entries, and 1 unavailable list. The last list was blocked during the earlier acquisition; no retry or alternative route was attempted. 210 of 225 ordered pairs were observable; 15 remain unavailable.
- Index intersections give 13 positive directed pairs and 35 distinct matched annotation IDs, no self-pairs. Of 14 prior raw-export directed pairs, 10 were recovered, 1 unavailable, and 3 not recovered despite available lists.
- Exact raw centroid reconciliation: 9 of 14 raw rows have a unique common annotation ID in both expected lists; 1 is unavailable; 4 geometries are not found among available selected lists. This includes the 3 unrecovered observable pairs. Accordingly, one of the recovered pairs does not establish exact raw-annotation identity.
- Nine unique geometry comparisons give raw/display code pairs 2→2 (7), 1→1 (1), and 1→2 (1). The earlier two independent by-ID records were reverified. Neither code is treated as physiological sign.

No additional network or raw acquisition was performed by this replay. The source pin checks and original cached relationship proof were reproduced using the free Dot cloud CPU.
