# Real connectome input pilot: FlyWire v783 author-model graph

Sources and attribution: FlyWire Consortium, *FlyWire Whole-brain
Connectome Connectivity Data*, [Zenodo DOI 10.5281/zenodo.10676866](https://doi.org/10.5281/zenodo.10676866),
CC BY 4.0 for that original release; Dorkenwald et al.,
[Neuronal wiring diagram of an adult brain](https://doi.org/10.1038/s41586-024-07558-y).
Shiu et al., [A Drosophila computational brain model reveals sensorimotor processing](https://doi.org/10.1038/s41586-024-07763-9),
[author model repository, pinned commit](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960).
Their repository contains an MIT software license, copyright 2023 Philip
Shiu and Nico Spiller. The model files are transformed from FlyWire
and not a substitute for the original synapse annotation release.
Keep the source data and local exact subset research-only; no raw data
or root IDs redistributed in this repository. No deployed model weights.

## Actual source acquisition and QC

Direct public immutable GitHub raw URLs at the exact author commit,
HTTP 200, matching pinned Content-Length and ETag, bounded streaming,
disk SHA256 verified. Completeness_783.csv 3,327,347 bytes and
Connectivity_783.parquet 100,804,642 bytes. Full audited source table:
138,639 unique completed neuron IDs, 15,091,983 unique directed pairs,
54,492,922 summed multiplicities, no index/ID mismatch, duplicate pair,
mixed source-model sign, incomplete endpoint, or self-edge. All seven
int64 connectivity fields and row count checked; source index order
validated across batches. +9,059,302 and −6,032,681 signed model pairs.
The 33-node induced subset (top outgoing degree source and 32 strongest
targets by multiplicity, deterministic ties) contains 190 directed
pairs and 2,963 synapse counts. Pin the exact local subset digest.

Do not confuse this with 139,255 proofread neurons in the original
FAFB archive, nor label it human. The author-model sign is a predicted
transmitter-based assignment, not direct measurement of neurotransmitter
action or synaptic conductance. The signed count is dimensionless.
No anatomical or physiological inference beyond source fields.

## Actual small voltage-valued circuit experiment

An independent miniature LIF simulation uses the author-model's time
constants and voltage-valued weight scale; source equations from
[model.py](https://github.com/philshiu/Drosophila_brain_model/blob/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/model.py).
It uses a declared discrete arrival/threshold/reset schedule and direct
deterministic 10mV stimulus pulses, not exact Brian2 Poisson scheduling.
No conversion of mV to nS or replacement of Adelie's AdEx dynamics.
4000 steps at 0.1ms, 1.8ms delay, fixed multiplicity and signs.
Independent dense integer projection and sparse projection matched all
voltage, synaptic-drive and spike positions exactly. Highest induced
degree and highest positive multiplicity single-source stimuli produced
only stimulated-cell spikes (40 each); co-stimulating the 30 positive
source neurons recruited two additional neurons and 80 additional spikes
over zero recurrent edges (1,280 vs 1,200), no-input control zero spikes.
These are engineering simulations of a local induced subgraph with missing
external inputs, not validated biological behaviour, cognition, or a claim
of equal Brian2 trajectory. Preserve single-source negative outcomes.

Reproduction on authorized free compute: 
`python -m data.empirical.flywire.shiu_v783_audit --download --source-dir /your/research/cache --output /your/research/audit.json`;
then `python -m data.empirical.flywire.shiu_subset_lif --audit /your/research/audit.json --output /your/research/simulation.json`.
Use `--summary-only` for the structural report without raw IDs or edge rows.
Pinned published summaries record local full audit and simulation only.
GitHub Actions exercises small synthetic fixtures and pinned summaries;
it does not download the whole model or run large benchmarks.
