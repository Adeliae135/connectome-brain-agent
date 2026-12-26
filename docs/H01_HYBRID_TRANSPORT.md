# H01 actual shard: activity-aware unsigned graph transport

Follow-up to [the sparse transport proof](H01_SPARSE_TRANSPORT.md).
Same exact pinned human C3 shard, 1,638,507 segmentation vertices,
962,391 directed pairs. No biological polarity, no neuronal dynamics,
no learning, no whole brain. Prepared graph owns an independent CSR
copy with read-only arrays, compact 32-bit source-index table and
sorted unique list of all reachable targets. Ordinary caller graph
is unchanged; returned full-activity target list is a copy, not
caller-mutable cached state. This does not promise protection against
deliberate mutation of a Python object.

Predefined routes: active-row gather for at most 1% of all source
vertices; boolean source mask/target marking for larger frontiers;
exact precomputed all-target shortcut only when the validated active
set contains every vertex. Same active representation and sorted
unique output as both reference paths. All input/output arrays verified
exact before timing; timed output counts also exact. New independent
seeded frontiers, 16 projections per trial, five cyclic paired trials,
same Dot cloud Linux CPU, NumPy 2.3.5/SciPy 1.17.0. Prepared copy uses
18,102,724 bytes, extra source indices/targets 9,380,812 bytes, prep
0.452 seconds (excluded from steady-state timing).

| Active fraction | Full scan /s | Sparse gather /s | Hybrid /s | Hybrid wins vs full / sparse |
|---:|---:|---:|---:|---:|
| 0.01% | 46.48 | 22,328.84 | 20,278.55 | 5/5, 4/5 |
| 0.1% | 47.42 | 4,345.76 | 5,890.86 | 5/5, 3/5 |
| 1% | 44.01 | 576.28 | 573.82 | 5/5, 1/5 |
| 5% | 44.05 | 120.10 | 183.08 | 5/5, 4/5 |
| 10% | 42.01 | 60.16 | 145.12 | 5/5, 5/5 |
| 25% | 41.47 | 18.08 | 114.77 | 5/5, 5/5 |
| 50% | 41.24 | 5.37 | 85.21 | 5/5, 5/5 |
| 100% | 30.61 | 2.75 | 677.54 | 5/5, 5/5 |

Low activity retains the earlier active-row path, so timing differences
there are overhead/noise, not a new algorithmic gain. The full-activity
shortcut is exact for this graph primitive only, not a shortcut for
changing neural states. Medium/high activity improves in this matched
test, but threshold is not universal. Remains opt-in, no default
or full recurrent-circuit speed claim. Raw data stay local; only small
fixture and aggregate pin run in CI. Reproduce locally:
`python -m data.microconnectome.h01_hybrid_transport --source <pinned-shard> --output <new-summary.json>`.
