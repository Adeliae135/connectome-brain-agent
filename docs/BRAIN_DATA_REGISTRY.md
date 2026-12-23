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

## Initial source inventory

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

## Recommended next acquisitions

1. Allen Cell Types: select a bounded, versioned subset with both morphology
   and electrophysiology for model calibration.
2. MICrONS: select a specific mouse visual-cortex release for structure/activity
   comparisons, keeping it in a separate species-specific model.
3. DANDI: select one exact Dandiset and version with intracellular or
   extracellular electrophysiology and clear stimulus metadata.
4. NeuroMorpho: select reconstructions with reliable species, region, cell-type,
   and publication metadata.
5. Allen Human Brain Atlas and HCP: use as contextual human molecular and
   macro-network layers, not as replacements for microcircuit data.

The registry intentionally does not automate bulk downloads. Each acquisition
should be reviewed for size, terms, provenance, schema, and compatibility first.

### Verified acquisition without simulator integration

The `acquired_verified_not_integrated` status distinguishes a SHA-verified
research pilot with an executable acquisition/validation procedure from a
metadata-only record or a model-integrated dataset. The separate [human
Patch-seq pilot](HUMAN_PATCHSEQ_PILOT.md) is the first such record; only four
selected source assets have been checked, not the complete release.
