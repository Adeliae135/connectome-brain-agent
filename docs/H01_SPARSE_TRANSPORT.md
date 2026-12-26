# Actual H01 shard: sparse frontier transport benchmark

Benchmarked the full 20210729 pinned H01 Avro shard already acquired
and audited in [unsigned structural proof](H01_UNSIGNED_PROOF.md):
1,638,507 segmentation vertices, 962,391 distinct directed pairs,
962,656 positive annotation multiplicities. This is **not** the full
human connectome or a full neuronal model. No inferred polarity.
It measures exactly one **unsigned directed graph projection**:
an active set reaches all outgoing target vertices. No membrane
integration, plasticity, learning, or text tokens.

Reference scans the whole CSR transpose per step with a dense frontier,
then returns sorted unique output indices. Candidate gathers only CSR
rows for the active sorted unique frontier and returns the identical
output representation. Both validate input indices; all results were
checked for exact index equality before timing. Independent seeded
frontiers (32 per trial) at each active fraction, identical between
paths; five paired trials alternating order, no data loading timed.
Actual Dot-owned cloud Linux x86_64, NumPy 2.3.5/SciPy 1.17.0;
9 visible logical CPUs, AMD EPYC 9V74 processor reported by /proc/cpuinfo,
not a dedicated physical CPU model guarantee, no GPU. CPU resource only.

| Active fraction | Reference projections/s | Active-row projections/s | Ratio of median rates | Paired wins |
|---:|---:|---:|---:|---:|
| 0.01% | 44.56 | 25,204.23 | 565.6x | 5/5 |
| 0.1% | 42.78 | 5,433.69 | 127.0x | 5/5 |
| 1% | 47.28 | 524.67 | 11.1x | 5/5 |
| 10% | 38.67 | 57.98 | 1.50x | 5/5 |
| 100% | 31.22 | 2.37 | 0.076x | 0/5 |

At 0.1% the candidate visits 30,926 of 30,796,512 reference logical
connection positions per 32 projections (~99.90% reduction).
The actual measured source blob was 2dabae2c291a9bfe2da16775f60ee74444aef4f2. The final implementation strengthens the conservative integer-overflow bound before timing; timed projection functions are unchanged. All five regimes are exact. Sparse wins strongly at low activity;
dense reference wins at 100%. Absolute time is environment-dependent.
No universal crossover, energy or full learning claim, and no model
default change. This suggests an activity-aware dispatch can be
evaluated as a separate follow-up with matched real structures.
No raw graph rows/IDs in the report. CI verifies small fixture and
pinned aggregate only; local actual benchmark was not run on GitHub.
Reproduce in a free adequate-memory cloud environment:
`python -m data.microconnectome.h01_sparse_transport --source <pinned-shard> --output <new-summary.json>`.
