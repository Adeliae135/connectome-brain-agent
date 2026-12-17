# Microconnectome pipeline

This package converts bounded public connectomics exports into provenance-aware directed graphs. It does not download petabyte-scale EM imagery or claim to reconstruct a complete human brain.

## Install

```bash
pip install numpy scipy
pip install fastavro  # only for Avro input
```

## H01 C3 example

Acquire a bounded export as described in DATA_SOURCES.md. Inspect its Avro keys:

```python
from data.microconnectome.pipeline import load_records
rows = load_records("datasets/raw/h01_c3_synapses/export.avro")
print(rows[0].keys())
print(rows[0])
```

Run the importer after identifying the documented source fields:

```bash
python -m data.microconnectome.cli \
  --input datasets/raw/h01_c3_synapses/export.avro --format avro \
  --output datasets/processed/h01_c3 \
  --dataset-id h01-c3-human-cortex --species human --modality ssEM --scale micro \
  --source-url https://h01-release.storage.googleapis.com/data.html \
  --license CC-BY-4.0 --pre-field pre_pt_root_id --post-field post_pt_root_id
```

Add polarity-field only when a verified E/I annotation exists. If labels differ, pass a JSON polarity map.

## Output

- nodes.csv: source neuron IDs and optional atlas annotations.
- edges.csv: directed pre→post pairs with separate excitatory, inhibitory and unknown weights.
- excitatory.npz, inhibitory.npz, unknown_polarity.npz: SciPy CSR matrices.
- node_index.json: stable node ID to matrix index mapping.
- manifest.json: source metadata, input SHA-256, counts and limitations.

Atlas mapping CSV columns: node_id, atlas_id, region_id, region_name, hemisphere, layer, mapping_method, confidence. Pass with --atlas-map. Do not automatically assign H01 cells to HCP-MMP parcels.

The first release establishes a canonical data contract and reproducible ingestion. It does not yet query CAVE tables directly; the next adapter must be pinned to an exact source table/version and schema. The model integration should consume sparse matrices through a separate adapter and must not treat a 1 mm³ sample as a whole-brain wiring diagram.
