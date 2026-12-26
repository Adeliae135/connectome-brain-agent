# C3 20210729 synapse type crosscheck: do not assign blanket raw polarity

Official [H01 gallery](https://h01-release.storage.googleapis.com/gallery.html)
describes point excitatory synapses as yellow and inhibitory as blue.
The exact release's [C3 viewer state](https://storage.googleapis.com/h01-release/assets/neuroglancer_states/20210729/c3_library.json)
uses blue for annotation property type 1 and yellow otherwise.
[Annotation metadata](https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/precomputed/info)
is a line annotation with one uint32 property, type. This evidence
establishes the **visualization** interpretation but not the Avro mapping.
The pinned spatial0 sample
[0_0_0](https://storage.googleapis.com/h01-release/data/20210729/c3/synapses/precomputed/spatial0/0_0_0)
contains 9,997 annotations (2,674 type 1; 7,323 type 2).
Decode using [Neuroglancer's annotation binary format](https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/annotations.md);
validate exact extent, unique annotation IDs and allowed types.

For each of the raw 998,235 records in the earlier verified 20210729
Avro shard, match exact ordered pre-centroid and post-centroid
coordinates cast to float32 to the ordered line endpoints in the
spatial0 sample. Reject geometry with multiple matches on either side.
Do not infer identity from a nearest neighbor, reverse orientation,
or rounded physical coordinates. There are 53 unique exact matches,
none reversed or ambiguous: 14 raw 1/display 1; 34 raw 2/display 2;
five raw 1/display 2. The raw numeric codes agree 48/53 times.
These are geometry matches, not independently shared synapse IDs;
disagreements may reflect label revisions or another source-pipeline
difference. This bounded sample is not a population error-rate estimate.

Because the exact-release public data representations differ, a blanket
mapping of source raw type to synaptic excitation/inhibition does not
qualify. Keep raw values and explicit uncertainty, no automatic sign flip,
no deployment or physiological claim. The separate soma-link proof also
does not establish polarity. The aggregate includes hashes and official
source URLs, and raw data/coordinates/IDs remain local. Reproduce:
`python -m data.microconnectome.h01_annotation_type_crosscheck --source-dir <pinned-inputs> --output <new-summary.json>`.
