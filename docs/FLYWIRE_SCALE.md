# Source-derived FlyWire structural scale ladder

Research only. The original source identity and QC are documented in
[FlyWire source audit](FLYWIRE_SHIU_V783.md). The same pinned author model was
audited again. Deterministic largest-out-degree source plus the 32, 128 or
256 highest-multiplicity targets (ties by roster index) selects nested
induced subgraphs; no edge is filled in. These are deliberate hub-centered
samples, not representative random brain subgraphs.

The same source-inspired voltage LIF parameters, direct-pulse schedule, and
all-positive-model-source stimulation rule as the 33-node experiment are
used at each scale (4,000 steps, 40 pulses per stimulated neuron).
Source-assigned signs are predictions; synapse multiplicity is not a
measured weight or biological dynamics calibration. Sparse and dense
integer projections give identical spikes, voltage and synaptic state
for all three structural stimulus strata at all scales.

| Neurons | Directed pairs | Synapse count | Undriven spikes | Undriven spikes without recurrence |
|---:|---:|---:|---:|---:|
| 33 | 190 | 2,963 | 80 | 0 |
| 129 | 819 | 8,746 | 81 | 0 |
| 257 | 1,940 | 16,635 | 100 | 0 |

The 257-node all-positive-source experiment has 252 directly driven nodes,
10,080 imposed pulses, 10,180 total spikes and 255 active nodes. The
undriven counts are not normalized across scales: increasing the graph
also changes the stimulus population and denominator. No throughput,
learning speed, animal behavior, or human cognition claim. No raw source
rows or IDs are published. The small fixture CI does not download raw
data or run the scale ladder. Reproduce locally from exact pinned files:
`python -m data.empirical.flywire.shiu_scale_proof --source-dir <raw-dir> --output <new-summary.json>`.
