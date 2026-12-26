# Brain Data Registry

The registry tracks neuroscience data sources that may support the project's
long-term goal: biologically grounded neural simulation as a foundation for a
brain-inspired language model.

It is a **source inventory and planning tool**, not a claim that every listed
dataset has been downloaded, licensed for reuse, or integrated into the model.

## Files

- `data/brain_data_registry.json`: versioned source metadata and scientific caveats.
- `data/brain_data_registry.py`: standard-library loader, validator, filters, summary, and CLI.
- `tests/test_brain_data_registry.py`: schema, filtering, species separation, and summary tests.

## Usage

Validate the bundled registry:

```bash
python -m data.brain_data_registry --validate-only
```

Show the current acquisition/integration summary:

```bash
python -m data.brain_data_registry --summary
```

Find high-priority human sources:

```bash
python -m data.brain_data_registry --species human --priority high
```

Find electrophysiology sources:

```bash
python -m data.brain_data_registry --modality electrophysiology
```

Filter by an exact integration state:

```bash
python -m data.brain_data_registry --integration-status metadata_registered
```

Use a different registry file with `--registry path/to/registry.json`.

## Historical initial source inventory (not current status)

| Source | Species | Scale | Main use | Initial status |
|---|---|---|---|---|
| H01 C3 | Human | Micro | Empirical synapse topology | Ingested in connectome pipeline |
| Allen Cell Types | Human, mouse | Micro | Morphology and electrophysiology | Metadata registered |
| Allen Human Brain Atlas | Human | Meso | Molecular and regional context | Metadata registered |
| MICrONS | Mouse | Micro | Structure-function comparison | Metadata registered |
| HCP Young Adult | Human | Macro | Whole-brain network context | Metadata registered |
| DANDI Archive | Multiple | Mixed | Time-resolved physiology discovery | Catalog registered; exact Dandiset not selected |
| NeuroMorpho.Org | Multiple | Micro | Neuronal morphology | Metadata registered |

## Interpretation and governance rules

1. **Species are not interchangeable.** Mouse data can inform comparative models,
   but must not be relabeled as human or silently merged with H01.
2. **Scales are not interchangeable.** MRI/tractography edges are macro-scale
   estimates, not individual synapses. A validated mapping is required before
   linking macro and micro records.
3. **Structure is not activity.** EM connectivity does not provide membrane
   voltage, spikes, neurotransmitter dynamics, or causal functional connectivity.
4. **A catalog is not a dataset.** DANDI and NeuroMorpho are heterogeneous
   archives. Select and register exact versioned records before ingestion.
5. **License is a gate.** All initial entries require release-, dataset-, or
   record-level license review. A public download URL is not proof of permission
   to redistribute data or use it for model training.
6. **Integration states are distinct.** Metadata registration does not mean
   download, preprocessing, simulator integration, or model training has occurred.
7. **Preserve provenance.** When a concrete dataset release is selected, record
   its version, citation, source identifiers, download date, checksum, license,
   and preprocessing recipe in a child record rather than overwriting the source
   family entry.

## Current acquisition priorities (2026-12-26)

At main 5bf95195, the registry has 60 entries: 47 metadata-registered,
11 acquired-verified-not-integrated, one ingested-for-connectome-pipeline,
and one catalog without a selected dataset. Parent entries can retain
metadata-only status while recording bounded partial or child acquisitions.
For detailed examples, see [current evidence and region plan](CURRENT_EVIDENCE_AND_INTEGRATION.md).
Do not reinterpret this count as files, full releases or biological validation.

1. H01: preserve the actual single-shard and soma identity proofs and known annotation disagreements; build only traceable circuit subsets.
2. Human Patch-seq: prioritize independently held-out near-threshold repeated stimulation and active-spike accuracy.
3. Hippocampus and cortical learning: choose specific source-backed region recordings and connectivity, including replay labels and appropriate controls.
4. Mouse visual, auditory, tactile, thalamic and basal-ganglia pathways: select versioned sources with anatomy, identity and stimulus metadata. Preserve species-specific constraints.
5. Allen Human Brain Atlas and HCP: contextual molecular and macro-network layers; HCP originals remain unacquired. Do not replace missing microconnectivity with macro estimates.

The registry intentionally does not automate bulk downloads. Review size,
terms, provenance, schema and compatibility first. Keep measured edges,
predicted signs, modeled priors and synthetic fixtures distinct.

### Verified acquisition without simulator integration

The `acquired_verified_not_integrated` status distinguishes a SHA-verified
research pilot with an executable acquisition/validation procedure from a
metadata-only record or a model-integrated dataset. The separate [human
Patch-seq pilot](HUMAN_PATCHSEQ_PILOT.md) was the first such record; four
selected assets were checked in that initial pilot, not the complete release. Subsequent independent cohorts are documented separately in the registry and the evidence index.
