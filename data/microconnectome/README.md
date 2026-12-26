# Microconnectome pipeline

This package converts bounded public connectomics exports into provenance-aware directed graphs. The CLI uses a streaming SQLite aggregation backend so Avro/CSV exports are not loaded into a single Python list. It does not download petabyte-scale EM imagery or claim to reconstruct a complete human brain.

## Install

```bash
pip install numpy scipy
pip install fastavro  # only for Avro input
```

## H01 C3 example

Acquire the bounded C3 connection export as described in DATA_SOURCES.md. First inspect every shard's writer schema and a small number of records:

```bash
python -m data.microconnectome.inspect_avro datasets/raw/h01_c3_synapses --samples 2
```

The inspector reports each shard's writer schema and sample records without reading the full dataset. Review the output to identify the exact presynaptic and postsynaptic neuron-ID paths and any verified polarity annotation. The importer accepts nested dot-separated paths (for example, `parent.child_id`). Do not assume MICrONS/CAVE field names are also H01 Avro field names.

Run the importer only after identifying the source fields. Pre/post field names are required rather than guessed:

```bash
python -m data.microconnectome.cli \
  --input datasets/raw/h01_c3_synapses --format avro \
  --output datasets/processed/h01_c3 \
  --dataset-id h01-c3-human-cortex --species human --modality ssEM --scale micro \
  --source-url https://h01-release.storage.googleapis.com/data.html \
  --license CC-BY-4.0 --pre-field SOURCE_PRE_FIELD --post-field SOURCE_POST_FIELD
# Add --export-sparse only when you have enough RAM for sparse matrix conversion
```

Add polarity-field only when a verified E/I annotation exists. If labels differ, pass a JSON polarity map.

## Native H01 C3 ingestion

The inspected public H01 C3 Avro writer schema has the nested neuron identifiers
`pre_synaptic_site.neuron_id` and `post_synaptic_partner.neuron_id`. The
`data.microconnectome.h01` adapter uses these observed paths directly:

```bash
python -m data.microconnectome.h01_cli \
  --input datasets/raw/h01_c3_synapses \
  --output datasets/processed/h01_c3
```

It streams every detected Avro shard, creates a SQLite directed graph, and
writes `synapse_annotations.csv` with the source integer `type`, confidence,
location coordinates, object IDs, class labels, and base neuron IDs. The
observed schema does not expose a top-level source synapse ID, so the adapter
creates a deterministic shard-relative record key for internal provenance;
it is not represented as an original H01 identifier. Source `type` is retained
without interpreting it as excitatory/inhibitory polarity. E/I therefore stays
unknown unless a separately verified annotation mapping is supplied.

The source coordinate is preserved as-is. No voxel-to-physical-unit conversion
or atlas registration is assumed by this adapter. Check the release metadata
before redistribution; the manifest intentionally leaves the license as
`verify-source-license`.

## Output

- nodes.csv: source neuron IDs and optional atlas annotations.
- edges.csv: directed pre→post pairs with separate excitatory, inhibitory and unknown weights.
- excitatory.npz, inhibitory.npz, unknown_polarity.npz: SciPy CSR matrices.
- node_index.json: stable node ID to matrix index mapping.
- manifest.json: source metadata, input SHA-256, counts and limitations.
- connectome.sqlite: disk-backed aggregate graph; this is the canonical scalable representation.

Atlas mapping CSV columns: node_id, atlas_id, region_id, region_name, hemisphere, layer, mapping_method, confidence. Pass with --atlas-map. Do not automatically assign H01 cells to HCP-MMP parcels.

The default CLI writes SQLite and CSV outputs. Sparse NPZ matrices are optional because converting a very large graph can consume substantial RAM. The first release establishes a canonical data contract and reproducible ingestion. It does not yet query CAVE tables directly; the next adapter must be pinned to an exact source table/version and schema. The model integration should consume sparse matrices through a separate adapter and must not treat a 1 mm³ sample as a whole-brain wiring diagram.

## Automated H01 Avro schema discovery

The repository includes a manually triggered GitHub Actions workflow at
`.github/workflows/h01-schema-discovery.yml`. It accesses the public H01 GCS
export without credentials, selects the smallest listed shard under the
configured size limit (or downloads an explicitly named object), checks the
Avro object-container magic bytes, runs the repository's schema inspector,
and uploads the report plus the sample shard as a short-lived Actions artifact.

Run it from **Actions → H01 Public Avro Schema Discovery → Run workflow**.
The default maximum auto-selected shard size is 1024 MiB. If the bucket listing
does not expose a suitable shard on its first page, provide an exact
`object_name` from the official H01 listing or raise the limit.

This workflow inspects one shard only. Before a production import, compare
writer schemas across all shards and verify the semantic meaning of every
annotation field. In particular, do not interpret an integer synapse type as
excitatory/inhibitory polarity without authoritative documentation.


## H01 GCS shard downloader

Install the optional Avro reader before ingestion:

```bash
pip install fastavro
```

List and estimate the first shard without downloading it:

```bash
python -m data.microconnectome.h01_download --output datasets/raw/h01_c3_synapses --dry-run
```

Download a bounded sample (default: at most one shard and 512 MiB):

```bash
python -m data.microconnectome.h01_download --output datasets/raw/h01_c3_synapses
```

To explicitly download every object under the H01 C3 synapse export prefix:

```bash
python -m data.microconnectome.h01_download --output datasets/raw/h01_c3_synapses --all
```

The downloader follows GCS pagination, pins object generations when available,
checks expected byte size and GCS MD5, records local SHA-256, and writes
`download_manifest.json`. Interrupted transfers retain a `.part` file and
resume with HTTP Range where supported. If the server ignores Range, the
partial file is discarded and the transfer restarts safely. The downloader
does not attempt to interpret GCS CRC32C locally; it records the published
checksum for later tooling. Keep the raw downloads immutable and use the
manifest to track the exact source object generation.

The `--all` option removes both default safeguards and can consume substantial
network bandwidth and disk space. Review the dry-run result and available
storage before using it. H01 remains a small human tissue sample, not a
whole-brain connectome.


## H01 graph quality audit

After importing the downloaded shards, run:

```bash
python -m data.microconnectome.h01_quality --input datasets/processed/h01_c3
```

This read-only, bounded-memory audit reads `connectome.sqlite` and
`synapse_annotations.csv`, then writes `quality_report.json`. It reports
annotation/graph counts, unique directed neuron pairs, in/out degree ranges,
self-loops, confidence distribution, source synapse-type counts, coordinate
coverage and source-coordinate bounds. It compares annotation record count
with aggregated graph synapse count. It never deletes records, infers E/I
polarity, removes self-loops, calibrates confidence, converts coordinate
units, or assigns atlas regions.


## H01 neuron spatial network analysis

After importing H01 C3, derive per-neuron synapse-location centroid proxies and
directed neuron-pair geometry:

```bash
python -m data.microconnectome.h01_spatial \
  --input datasets/processed/h01_c3 \
  --output datasets/processed/h01_c3/spatial_network
```

The command streams `synapse_annotations.csv` into a temporary SQLite
aggregation database and writes:

- `neuron_spatial_centroids.csv`: mean observed synapse location for each
  neuron ID, plus the number of endpoint-location observations.
- `neuron_spatial_connections.csv`: directed pre-to-post neuron pairs,
  synapse counts, endpoint centroid proxies, and Euclidean distance in source
  coordinate units.
- `spatial_network_report.json`: counts, distance summary, output metadata,
  and scientific limitations.
- `h01_neuron_spatial_network_3d.html`: interactive Plotly visualization
  when Plotly is installed. Plot limits default to 20,000 connection segments
  and 50,000 centroid markers; use `--max-plot-edges` and
  `--max-plot-nodes` to adjust them.

Install Plotly to enable the HTML visualization:

```bash
pip install plotly
```

**Interpretation warning:** the H01 adapter currently exposes one location
per synapse. That same observed location is used as an endpoint observation
for each neuron with a known ID. The resulting mean is a synapse-location
centroid proxy, not a soma position, morphology centroid, or reconstructed
neurite path. The CSV retains directed edges; the 3D line segments merely join
the two endpoint proxies. Distances remain in source units and are not atlas
registered. Spatial proximity does not establish functional connectivity,
causality, or E/I polarity. H01 C3 remains an approximately 1 mm³ tissue
sample, not a whole-brain connectome.


## H01 3D spatial synapse-density analysis

Run a reproducible 3D grid-density analysis after importing H01 C3:

```bash
python -m data.microconnectome.h01_spatial_density \
  --input datasets/processed/h01_c3 \
  --output datasets/processed/h01_c3/spatial_density \
  --bins 24 24 12 --sample-size 30000 --seed 135
```

The bounded-memory two-pass analysis writes:

- `spatial_density_bins.csv`: occupied grid cells and their synapse counts.
- `spatial_point_sample.csv`: deterministic reservoir sample of valid graph synapse coordinates.
- `spatial_density_report.json`: annotation/graph counts, coordinate bounds,
  occupied-cell density statistics, pairwise coordinate correlations,
  sampling metadata, and interpretation limits.

Only rows with both neuron IDs and finite XYZ coordinates contribute. The
default grid is 24×24×12 over the observed coordinate bounding box. Empty
cells are omitted from the CSV; the report records total and occupied cells.
Use `--bins X Y Z` to change resolution and `--sample-size` / `--seed`
to control the point sample.

**Interpretation warning:** grid cells are geometric bins, not anatomical
regions or atlas parcels. Coordinates remain in source units. Density and
coordinate correlations are descriptive spatial statistics; they do not
establish functional activity, causality, E/I polarity, or cell identity.
H01 C3 is an approximately 1 mm³ tissue sample, not a whole-brain connectome.



## H01 3D spatial-density visualization

After running `h01_spatial_density`, create a self-contained interactive Plotly
HTML dashboard:

```bash
pip install plotly
python -m data.microconnectome.h01_spatial_density_visualization \
  --input datasets/processed/h01_c3/spatial_density \
  --output datasets/processed/h01_c3/spatial_density/h01_spatial_density_3d.html \
  --max-sample-points 10000
```

The dashboard contains a 3D view of occupied grid-cell centers, with marker
size/color encoding cell counts, plus XY, XZ, and YZ heatmap projections.
When the reservoir sample CSV is present, a bounded sample of synapse
coordinates is overlaid in the 3D view. The HTML embeds Plotly.js and can be
opened locally without a running Python server.

The 3D markers represent geometric grid-cell centers, not individual neurons
or anatomical structures. Projection heatmaps sum counts along the omitted
axis. Sampled points are not the full point cloud. Coordinates remain in H01
source units; no voxel-to-micron conversion or atlas registration is applied.
H01 C3 is an approximately 1 mm³ tissue sample, not a whole-brain connectome.

## H01 integrated 3D spatial explorer

Combine the density grid, per-neuron synapse-location centroid proxies, and
directed pre→post centroid segments in one interactive Plotly scene. Each layer
can be toggled independently from the legend.

Install Plotly and run:

    python -m data.microconnectome.h01_integrated_visualization --density-input datasets/processed/h01_c3/spatial_density --network-input datasets/processed/h01_c3/spatial_network --output datasets/processed/h01_c3/h01_integrated_3d.html --max-density-cells 10000 --max-neurons 25000 --max-edges 7000

The command writes the HTML dashboard and integrated_report.json beside it.
Rendering limits bound displayed rows; they do not change source analysis
outputs. Density cells are geometric bins. Neuron coordinates are means of
observed synapse locations, not soma positions or morphology centroids.
Directed lines connect endpoint proxies and are not reconstructed neurites or
functional activity. Coordinates remain in source units; no atlas registration
or E/I inference is performed. H01 C3 is an approximately 1 mm³ sample, not a
whole-brain connectome.


## H01 graph topology analysis

Analyze structural graph topology directly from the canonical SQLite graph without loading the full graph into RAM:

```bash
python -m data.microconnectome.h01_topology \
  --input datasets/processed/h01_c3 \
  --output datasets/processed/h01_c3/topology \
  --pagerank-iterations 30 --community-iterations 10 --top-k 100
```

The analysis writes:

- `neuron_topology_metrics.csv`: per-neuron in/out degree, both by distinct directed neuron pairs and by synapse multiplicity, weighted PageRank, and weak-community label.
- `community_summary.csv`: neuron counts per label-propagation group.
- `topology_report.json`: graph counts, degree ranges, reciprocal-pair statistics, hub rankings, PageRank parameters, community metadata, and limitations.

PageRank uses synapse multiplicity as transition weight and redistributes dangling-node rank uniformly. Community detection uses deterministic synchronous label propagation on the undirected projection of the directed graph. Neither metric represents functional activity, causal influence, anatomical regions, or E/I polarity. Exact all-source betweenness centrality is intentionally not computed at this graph scale. H01 C3 remains an approximately 1 mm³ tissue sample, not a whole-brain connectome.


## Pinned actual H01 C3 shard proofs (2026-12-26)

The [unsigned structural audit](../../docs/H01_UNSIGNED_PROOF.md), [soma identity linkage](../../docs/H01_SOMA_LINK_PROOF.md), [annotation identity crosscheck](../../docs/H01_ANNOTATION_IDENTITY.md) and [sparse transport benchmark](../../docs/H01_SPARSE_TRANSPORT.md) use a pinned single shard. The 1,638,507 distinct segmentation IDs are not complete neurons. Do not map raw codes to E/I or infer missing biological links; the selected annotation representations disagree on five selected identity-verified annotation records. Exact boolean graph projection is not neuronal firing or full simulation. Large actual benchmarks run outside CI; the small regression fixtures and aggregate checks are separate. See [current evidence](../../docs/CURRENT_EVIDENCE_AND_INTEGRATION.md) for integration constraints.
