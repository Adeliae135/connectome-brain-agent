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

## Output

- nodes.csv: source neuron IDs and optional atlas annotations.
- edges.csv: directed pre→post pairs with separate excitatory, inhibitory and unknown weights.
- excitatory.npz, inhibitory.npz, unknown_polarity.npz: SciPy CSR matrices.
- node_index.json: stable node ID to matrix index mapping.
- manifest.json: source metadata, input SHA-256, counts and limitations.
- connectome.sqlite: disk-backed aggregate graph; this is the canonical scalable representation.

Atlas mapping CSV columns: node_id, atlas_id, region_id, region_name, hemisphere, layer, mapping_method, confidence. Pass with --atlas-map. Do not automatically assign H01 cells to HCP-MMP parcels.

The default CLI writes SQLite and CSV outputs. Sparse NPZ matrices are optional because converting a very large graph can consume substantial RAM. The first release establishes a canonical data contract and reproducible ingestion. It does not yet query CAVE tables directly; the next adapter must be pinned to an exact source table/version and schema. The model integration should consume sparse matrices through a separate adapter and must not treat a 1 mm³ sample as a whole-brain wiring diagram.
