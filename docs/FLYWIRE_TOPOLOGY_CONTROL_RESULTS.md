# FlyWire matched topology control: no observed-graph advantage

The [frozen protocol](FLYWIRE_TOPOLOGY_CONTROL_PROTOCOL.md) was saved before any new dynamics. This is an offline Drosophila **author-model** experiment, not measured biological firing, proof of human cognition, or a replacement for the negative [episode](FLYWIRE_EPISODE_TRANSFER.md) and [timing](FLYWIRE_TIMING_TRANSFER.md) transfer results.

## Source and structural qualification

The source-pinned 33-vertex/190-pair subgraph is the same as the [source audit](FLYWIRE_SHIU_V783.md). Exact anonymous subset digest: `5f4700a8de1e00d9d715178709dc40986411e765f48c2fa4b839cbe5774e84b9`. The local audited input digest was verified and the source implementation blobs were checked against main at `6c23a882e99c24d4b82d63f1c4cfb56942c0768e`. No new raw acquisition, neural recording, paid compute, or GPU.

All five fixed controls qualified before any dynamics. The separately sealed [structural design](../evaluation/results/flywire_topology_control_design.json) SHA-256 is `25a08fe88920e695bcc542209f890e1881f3e7d8cb5ec66fd6c7e4e31353e950`.

| Control | Accepted / 4,000 proposals | Original movable pairs changed | Exact signed/count degree and readout-incidence match |
| --- | ---: | ---: | --- |
| 1 | 2,902 | 28 / 35 (80.0%) | Yes |
| 2 | 2,947 | 23 / 35 (65.7%) | Yes |
| 3 | 2,839 | 21 / 35 (60.0%) | Yes |
| 4 | 2,907 | 25 / 35 (71.4%) | Yes |
| 5 | 2,914 | 22 / 35 (62.9%) | Yes |

This is **not full-graph randomization**: all 155 edges incident to the three undriven readout vertices were fixed. Only 35 of 190 edges could move, of which 21–28 changed in each control. All original stimulus groups, output coordinates and signed/count-weighted node profiles were preserved. The highly constrained graph and direct voltage pulses can limit sensitivity to interior topology; do not generalize the negative comparison to other rewiring regimes.

## Actual held-out result

All six arms used the same new, predeclared jittered episode schedule, frozen held-out split, training/validation selection and predictor scoring. All were nondegenerate; each had 101 non-silent and 62 non-majority held-out bins. Each exposed spike, voltage and synaptic-current trajectory matched exactly between its own dense and sparse simulations: 3,920,400 positions per arm, 23,522,400 total. The count state remained frozen during selection/scoring. This comparison does not claim cross-arm equality of every trajectory.

All six **complete aggregate result records were identical**. Validation selected timing backoff at alpha 2 and did not qualify any confidence threshold.

| Arm | Prior Brier | Selected Brier | Prior-relative Brier skill | Balanced accuracy | Forced correct | Correct / accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Observed graph | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |
| Control 1 | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |
| Control 2 | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |
| Control 3 | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |
| Control 4 | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |
| Control 5 | 0.778422 | 0.712298 | 0.084947 | 36.14% | 37/120 | 0/0 |

Acceptance coverage was **0/120 (0%)** in every arm; accepted accuracy is undefined, not 100%. Matched coarse: 28/120 forced correct, Brier 0.746733; matched timed: 37/120 and 0.712298 for every arm. The relative gain against the marginal baseline is therefore **not an observed-topology advantage**: the predeclared required margin over all nulls and the unchanged confidence gate both failed. No output relabeling, seed replacement, or post-result retuning occurred. The negative result was retained.

The [aggregate report](../evaluation/results/flywire_topology_control_summary.json) SHA-256 is `711826289c41a31843eff8f5f9b6762c959ac0cb11c8f17788117aca13145e58`. All six completed checkpoint bindings and result content digests were independently checked against it after execution. Public output includes no raw identifiers, edge lists, per-neuron activity or private cache paths.

A scientifically independent next step would require different, prequalified stimulus/readout and regional graph evidence or measured perturbation recordings. The current fixed-readout comparison warrants neither a sweeping no-topology conclusion nor a more flexible post-hoc topology null. No model promotion.

For exact reproduction only after appropriate authorization, use the existing private audit and unchanged protocol with a new checkpoint/output path:

```sh
python -m evaluation.flywire_topology_control \
  --audit <previously-verified-local-audit.json> \
  --protocol docs/FLYWIRE_TOPOLOGY_CONTROL_PROTOCOL.md \
  --checkpoint <new-local-checkpoint> --output <new-local-summary.json>
```

A completed checkpoint can be read and verified; an existing final report cannot be overwritten.
