# Public connectomics data sources

The pipeline preserves separate datasets. It does not fabricate a single complete human brain graph.

| Dataset | Species | Resolution | Intended use | Official access |
|---|---|---|---|---|
| H01 | Human | Serial-section EM and synaptic annotations | Human cortical microcircuit sample | https://h01-release.storage.googleapis.com/data.html |
| HCP Young Adult | Human | dMRI, fMRI, MEG and cortical parcellations | Macro-scale structural/functional context | https://www.humanconnectome.org/ |
| MICrONS | Mouse | EM connectome plus calcium imaging | Comparative microcircuit research only | https://www.microns-explorer.org/cortical-mm3 |
| BigBrain | Human | 20 μm histological 3D model | Cytoarchitectural reference, not synapse graph | https://bigbrainproject.org/ |

## H01: first micro-scale source

H01 is a roughly 1 mm³ sample of human cortex. The official release page documents a C3 synaptic-connection export in Apache Avro format, C3 synapse point annotations, and 104 manually proofread cells. The full raw EM volume is approximately 1.4 PB; do not download the entire volume for this project.

Official release locations:
- C3 synapse points: gs://h01-release/data/20210729/c3/synapses/precomputed
- C3 synaptic connection Avro export: gs://h01-release/data/20210729/c3/synapses/exported/
- Proofread skeletons: gs://h01-release/data/20210601/proofread_104/skeletons/104_proofread_neurons_swc.zip
- Release page: https://h01-release.storage.googleapis.com/data.html
- License stated by the release: CC BY 4.0; preserve attribution.

Example bounded acquisition using Google Cloud SDK:
```bash
gsutil ls gs://h01-release/data/20210729/c3/synapses/exported/
gsutil -m cp -r gs://h01-release/data/20210729/c3/synapses/exported/ ./datasets/raw/h01_c3_synapses/
```

Inspect the Avro writer schema and a few records from every shard before import using `python -m data.microconnectome.inspect_avro PATH --samples 2`. The directory reader discovers Avro object-container files by their `Obj\\x01` magic bytes, including extensionless shard names. Supply exact pre/post and optional polarity field paths; nested fields use dot notation. The export shards are arbitrary, approximately size-balanced partitions, not neuron- or cortical-layer partitions. Read all shards to build an export-level graph. Do not assume MICrONS/CAVE field names are valid for H01. If no verified E/I field exists, omit polarity-field: it will remain unknown. Never treat a generic field called type as E/I without checking its documented meaning.

## MICrONS

MICrONS is mouse visual cortex, not human tissue. It combines EM connectivity and functional calcium imaging. Keep it in a separate species=mouse graph. Its CAVEclient tutorial is at https://tutorial.microns-explorer.org/.

## HCP and atlas mapping

HCP provides human dMRI/fMRI and cortical parcellation data. It is macro-scale and must not be mixed with H01 synapse-level edges. HCP-MMP 1.0 defines 180 cortical parcels per hemisphere (360 total), but it does not provide a universal cell-to-parcel mapping for the H01 tissue. Supply only independently verified node-to-atlas mappings.

HCP: https://www.humanconnectome.org/
ConnectomeDB: https://db.humanconnectome.org/
Connectome Workbench: https://www.humanconnectome.org/software/connectome-workbench

## Data quality rules

- Keep species, sample, release, modality, scale, license, citation, and input SHA-256.
- Automated segmentation may contain merge/split and synapse-detection errors.
- Unknown polarity stays unknown; do not infer it from morphology or cortical layer.
- H01 is a tissue sample from one individual, not a whole-brain atlas.
- dMRI tractography, fMRI correlation, and EM synapses are different measurements.
