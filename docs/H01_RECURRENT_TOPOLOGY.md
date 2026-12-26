# Bounded H01 observed structural pulse experiment

This is a structural validation experiment, not a neural simulation or a brain-function benchmark. It reuses the [merged H01 network reconciliation](H01_NETWORK_RECONCILIATION.md), without a new provider request, and tests exactly the selected partial segmentation graph. The source's incomplete human cortical region is not a whole cell, whole connectome, or validated biological circuit.

## Evidence strata

Re-create the component from every endpoint in the two pinned Avro shards and soma matches. The existing private component hint only bounds saved raw centroid rows during a one-pass read; the recomputed component must match it exactly or the run aborts. Repeat every #525 proof check against the exact merged aggregate SHA-256 `c2949aa31de8f135d28248189c1d1c5665925912d41aee7c9f9d437f8c273555`, including cache receipts, relationship availability, matched annotation IDs, geometry, display codes and the two independent by-ID receipts. Reject any mismatch rather than replacing missing data.

The report distinguishes these (mutually exclusive) statuses for each ordered pair:

- **Cross-index verified positive**: an annotation ID is present in both expected relationship lists and its geometry and display code agree. The known annotation count is not a synaptic weight.
- **Unavailable**: at least one expected relationship list was unavailable. It must not be interpreted as a negative anatomical result.
- **Discrepant prior raw export**: an observable raw-shard relationship was not recovered from the published indexes. Do not insert an edge.
- **Other observable pair**: no verified intersection; this is not evidence of physiological absence.

Evaluate two separate, nested graphs. The first includes all cross-index verified positive relationships (13 directed pairs, 35 matched annotation IDs). The strict sensitivity arm includes a pair only when at least one unique raw centroid is also matched to the same annotation ID and exact geometry in both expected indexes. Do not conflate raw and display codes with physiological sign, and do not interpret the unmatched cross-index pairs as absence. No guessed connections, gap filling, raw geometry, source IDs, or identifier-to-slot map are exported. A by-ID check on one pair is not generalized to all others.

## Dynamics and independent checks

Start an isolated pulse from each of the 15 anonymous segmentation vertices. For 30 synchronous abstract steps, move the pulse exactly one verified directed edge per step. Binary union combines arrivals, so path multiplicity cannot increase amplitude; nodes have no implicit carryover. Edges carry no learned conductance, sign or anatomical time delay. Compare a Boolean matrix implementation against an independent explicit set traversal for every start, vertex and step. Use a separate strong-component computation and transitive-closure cross-check for cycle membership and reachable ordered pairs. At step 15, any surviving directed walk must reach a cycle within the observed 15-vertex graph. Report recurrent-component size, reachable ordered pairs, starts with returns, surviving starts and aggregate pulses with no per-node results. A return in this artificial graph is not measured neural bursting, persistent memory, or cognition. No observed cycle does not establish that none exists in the full tissue.

The relation source and model integrity gates remain unchanged. No source repair, graph completion, model promotion, GPU benchmark or hardware booking occurs.

## Reproduction

Production use requires the already locally verified source files and relation caches from #525, including the existing private target-local.json component hint in the component-cache directory. No download command is included. Run the following offline, with the repository's existing NumPy/SciPy/FastAvro/mmh3 dependencies:

```sh
python -m pytest -q tests/test_h01_recurrent_topology.py tests/test_h01_network_reconciliation.py
python -m data.microconnectome.h01_recurrent_topology \
  --first /local/H01/export000000000000 \
  --second /local/H01/export000000000001 \
  --somas /local/H01/somas.csv --info /local/H01/synapses-info.json \
  --local /local/H01/component-cache --previous /local/H01/pair-cache \
  --output /tmp/h01-recurrent-topology.json
```

The output path must be new. Existing CI exercises bounded generated graphs and the aggregate fixture, without accessing the raw source.

## Actual offline result

The second replay completed on the free Dot cloud CPU. Both pinned raw shards, every relationship receipt, selected geometry classifications, and both independent by-ID receipts reproduced the merged #525 aggregate exactly. No new bytes were obtained from the source. The aggregate report's SHA-256 is `0002f36ebb62f844efc661f4407ce548d385f8d2c668fa0af754224e51c29407`.

| Observation | Cross-index verified | Strict raw centroid + indexes |
| --- | ---: | ---: |
| Directed pairs used | 13 | 9 |
| Matched annotation IDs for the selected evidence stratum | 35 | 9 |
| Reachable ordered vertex pairs | 14 | 9 |
| Aggregate pulses at step 1 | 13 | 9 |
| Aggregate pulses at step 2 | 1 | 0 |
| Aggregate pulses at step 3 onward | 0 | 0 |
| Observed cyclic strongly connected components | 0 | 0 |
| Exact Boolean reference checks | 6,750 | 6,750 |
| Mismatches | 0 | 0 |

Of 225 potential ordered pairs, 15 are unavailable and 3 are prior-export discrepancies with available indexes; 194 other observable pairs lack a verified intersection. Four cross-index-positive pairs lack strict raw centroid corroboration for their pair. Neither verified graph contains a directed recurrence, so an actual recurrent H01 circuit is **not established by this bounded evidence**. The selected circuit is too incomplete to rule out recurrence in the tissue. Do not fabricate loops or tune artificial dynamics to force a recurrent finding. Obtaining further independently authorized, verified anatomical relationships remains necessary.
