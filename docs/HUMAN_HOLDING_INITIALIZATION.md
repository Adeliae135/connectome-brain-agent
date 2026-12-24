# Research-only pre-step adaptation hypothesis

Prior human L1 repeat variability (#348) shows mean absolute first-event difference 22.15 ms across both-fired nominally repeated pairs, and prior 000142 AdEx (#380) missed both held-out firing sweeps. Do not relax the 10 ms first-event, 5 ms event matching, count or voltage standards. The reference initializes adaptation current to zero despite measured holding and near-stationary voltage.

Candidate: initialize the adaptation current with pre-step current balance, w0 = -gL(V0-EL) + gL Delta exp(clip((V0-VT)/Delta,-50,20)) + I_hold. This makes the initial derivative under the holding current zero, assuming stationarity; it does not claim measured adaptation or a unique mechanistic decomposition. No added fitted parameters. Compare to exact original zero-state fit; both retain same 0.1 ms dt, frozen passive constants, training-only objective, same random search and refinement, same accepted quality/current-group split. Separate fit runs before heldout scoring. No runtime default changes.

Reproduce locked previously disclosed DANDI cohorts 000142 and 000630 with the existing source integrity and quality checks, no outcome-based choice or replacement. Retain all insufficient cells. The second release is a distinct source replication, not a fresh blinded donor test. Report per-sweep observed/predicted first latency with no-spike as null, miss/false firing, conditional both-fired MAE, censored MAE (1000 ms for no event), count MAE, event F1 and voltage RMSE. Report repeat observed latency variability, not a true noise floor. Treat improvements as exploratory; no selection based on heldout results, no model promotion. Compare strictly with prior acceptance per sweep, not just silence successes. A later disjoint fresh dataset is required before general claims.

## Actual results (#397)

[Workflow 51605544309](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51605544309), 51 tests each, artifacts 17775568334 and 17776257945. Exact printed aggregate snapshots holding_initialization_000142_qc.json and holding_initialization_000630_qc.json. All 11 previously verified source files, 464,049,112 bytes, 3 compared cells, 6 heldout sweeps.

| Cell | Baseline/candidate voltage RMSE mV | Observed spiking sweeps / misses both | Censored latency MAE both (ms) |
|---|---:|---:|---:|
| fccb8527 | 8.687 / 8.386 | 2 / 2 | 866.06 |
| 6646f2ee | 3.978 / 2.708 | 0 / 0 | 0 (silence) |
| a8cf2b9c | 6.754 / 7.310 | 3 / 3 | 894.99 |

No spike-bearing heldout sweep met criteria and no candidate promotion. Prior training counts from #380/#350 reveal accepted near-onset brackets 10–40, 30–50, 20–50 pA, but the model underpredicts even the first observed training firing level (13→6, 2→1, 19→2). All heldout levels fall inside those coarse brackets, which cannot determine their true onset. Candidate below only changes a training objective, not acceptance.
