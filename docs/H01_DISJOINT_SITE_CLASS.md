# H01 disjoint source soma-class and synaptic-site label audit

This is an actual human **structural annotation consistency** study, not a physiological or compartment-ground-truth validation. It uses the same two generation-pinned H01 C3 raw export shards and June 2021 C3 soma table as earlier work, but the preselected exact soma representatives come from three source label classes not used in the #532 PYRAMIDAL/INTERNEURON layer study or its spatial diagnostic. The [locked protocol](H01_DISJOINT_SITE_CLASS_PROTOCOL.md) was recorded before querying the new cohort's site labels. H01 source attribution: Google Research and Lichtman Laboratory, Harvard University ([public release](https://h01-release.storage.googleapis.com/data.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). No new acquisition or external calls. No raw IDs/rows/geometry are published.

A selected representative is linked to a unique soma row only if both C3 strict and manual representatives agree. It remains a segmentation representation, not a proven complete neuron. The source soma labels `SPINY_ATYPICAL`, `SPINY_STELLATE` and `UNCLASSIFIED_NEURON` are not independent ground-truth biological cell identities. Across all records, each eligible synaptic-site key is conditional on its **role** and exact site ID. The two role namespaces are not combined. If any occurrence identifies a selected representative, we inspect every occurrence, including those with a missing endpoint or a conflicting representative, even outside the new selected set. This avoids silently discarding contradictory evidence. The other endpoint of a raw row may belong to a previously studied class, but its annotation cannot qualify as part of this disjoint soma cohort. The fully selected-endpoint directed-pair summary is separate.

The Avro schema defines the `class_label` fields as nullable strings, not an enum with verified anatomical definitions. The recognized literal tokens already occur in the earlier raw global frequency report: `AXON`, `AIS`, `DENDRITE`, `SOMA`, `CILIA`. These are source strings, not verified biological compartment assignments, signs, conductances, or causal roles. `UNKNOWN`, missing, empty and unsupported labels are retained. No unpublished source token strings appear in the result. A label conflict between different recognized tokens remains a conflict, even when a majority agrees; unknown mixed with one recognized token remains incomplete. A distinct site can be attached to a source soma class only if **all** its endpoint identities agree with that exact representative. Distinct site-pair records are not collapsed into independent neurons, and repeated site-key identity is not independent annotation corroboration.

## Actual results

We rechecked 1,996,929 original site-pair records, the source record/endpoints totals, and zero duplicate ordered site-ID pairs within/across shards. Exact unique soma representation selection yielded the following disjoint cohort; "participating" means at least one role has a raw annotation referring to that selected segment, not a complete reconstructed neuron.

| Exact source soma morphologies | Selected segments | Participating in either role |
| --- | ---: | ---: |
| SPINY_ATYPICAL | 1,470 | 1,438 |
| SPINY_STELLATE | 189 | 189 |
| UNCLASSIFIED_NEURON | 653 | 402 |
| **Total** | **2,312** | **2,029** |

None of these selected segments is part of the earlier named soma class set. The **31,333** eligible role-specific distinct site keys have **31,337** total source row-role occurrences. All their observed endpoint identities agree. There are 30,663 keys with a recognized token consistent across all available sightings (including singletons); 670 keys retain `UNKNOWN`. No known-token conflict, inconsistent endpoint, null, empty, or unsupported token was found within this selected key set. This does not generalize to other segments or missing records.

| Role-specific evidence | Pre | Post |
| --- | ---: | ---: |
| Distinct role-site keys / occurrences | 987 / 988 | 30,346 / 30,349 |
| Exact endpoint-consistent recognized-token keys | 886 | 29,777 |
| Source UNKNOWN keys | 101 | 569 |
| Contradictory nonmissing endpoint / known-token conflicts | 0 / 0 | 0 / 0 |
| Keys repeated anywhere | 1 | 3 |
| Keys repeated across both shards | **0** | **2** |
| Those cross-shard repeated keys stable | 0/0 (unassessable) | 2/2 |
| Prespecified minimum 20 cross-shard keys | **Failed** | **Failed** |

**Repeated-site qualification is insufficient in both roles.** High coverage of recognized source tokens is a descriptive feature of raw records, overwhelmingly singleton sightings, not evidence that a second annotation agrees. The two observed cross-shard post-site repeats agree completely, but are too few; pre-site cross-shard agreement has no observations at all. Internal record consistency does not establish biological validity even for repeated keys.

Both-selected-endpoint raw data yielded 27 distinct directed segment pairs, 28 original site-pair records and no self-pairs. Of these, 23 records (23 distinct directions) are supported by two consistent recognized site tokens, and five records have one recognized endpoint site; none have both unrecognized. The aggregate reports a 5×5 *literal* source-token count matrix. For example, the DENDRITE→DENDRITE source-token entry contains 17 site-pair records. We do not reinterpret these strings as verified dendrodendritic connections, and the absence of another token pair is not a biological zero. The source classification dictionary and independent compartment truth remain unverified. No default biological circuit was altered.

Aggregate SHA-256: `437f7b27d18861e5bc5cd60842f6ffb140f4fce08bbfc51eea6a9028d183411d`.

The preregistered qualification criterion (at least 20 cross-shard repeated keys, at least 90% stable recognized/endpoint-consistent keys, and zero contradictory nonmissing endpoint identities or two-recognized-token conflicts) addresses internal same-key consistency only. Even if it passes, two shards of one export do not verify a biological compartment. Disagreement, absence and coverage must not be turned into model assumptions. True anatomical qualification needs an independently release-matched compartment taxonomy plus actual corroborating annotations, geometry/trace linkage within one certified coordinate frame, and physiological measurements for any dynamic inference. Region-level and functional integration remain unqualified.

## Offline CPU reproduction

```sh
python -m data.microconnectome.h01_disjoint_site_class \
  --first /local/H01/export000000000000 --second /local/H01/export000000000001 \
  --somas /local/H01/somas.csv --output /tmp/h01_disjoint_site_class_summary.json
python -m pytest -q tests/test_h01_disjoint_site_class.py
```

Both Avros, the soma CSV and the previous exact #532 aggregate must be available from the authorized local cache; hashes, source extents, site-pair uniqueness and exact merged reader/source blobs are mandatory. Do not reacquire or infer missing inputs. Small CPU tests use invented fixtures; the exact published aggregate is an offline regression anchor, not a substitute for original raw replay.
