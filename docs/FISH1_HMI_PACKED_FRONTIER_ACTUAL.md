# Fish1 HMI packed-frontier actual CPU measurement

## Exact receipt and scope

Recorded on the already acquired, generation-pinned Fish1 HMI workbook
archive, using the full observed-output graph qualified in #542: 841
workbook-referenced IDs, 1,212 distinct directed pairs, and 1,509
identified contact entries. The graph is partial: 42 graph vertices have
parsed output rows, only 40 have a positive observed outdegree, and 799
have a missing output field. Zero observed outdegree is not biological
inactivity.

The actual aggregate receipt is
`data/empirical/fish1_static/hmi_packed_frontier_actual.json`, 28,539
bytes, SHA-256
`364718257ef894b8d1dfd488538340623c4c32dab892736b4715ef0252dada0b`,
Git blob `bea1e22580c152dd3c60e961be8e60e33d95e250`.
Exact source: HMI archive generation 1778524806228774, SHA-256
`5507d2d32e0a111faf8a07ab69edb33f8325f4a1bbc3c74ddd5fb33f6383feca`;
HMI observed topology report blob
`434e6e2ee8697400e372c0391042c3f44d4eba96`; packed-screen script blob
`5150ede06b5c9dcc851f8e7e9d8b4a6b2935ed25`.
The full private observed graph digest is
`b942119281b09cd1cf302122344feb7d0d3d9100c1be918dd6faf7b4812df9ae`.
No raw data or identities are included in this report.

Root executed the pinned source screen on the already verified private
HMI archive in the Dot CPU environment (Linux x86-64, Python 3.12.16,
NumPy 2.3.5, SciPy 1.17.0; processor model not reported).
This is **binary engineering message projection**, not measured neuronal
firing, neural simulation steps, inference tokens, learning, or
biological activity. No E/I signs, delays or physiological weights are
assigned.

## Actual matched-workload results

Exactly 256 frozen active sets per regime, 5 paired repetitions per
method, five cyclic timing orders. All warm and all timed destination
arrays were checked exact against true dense boolean, including
duplicate visits; every all-edge-removed control produced an empty
destination array. The source matrix and candidate plan were unchanged.
Each row compares packed to the fastest of the four existing baselines
by median wall time for that regime. Paired speedup is the median of
the five individual baseline/packed time ratios, **not** the ratio of
the two separately reported median throughput values.

| Frozen activity regime | Active IDs | Fastest baseline | Baseline proj/s | Packed proj/s | Paired median speedup | Packed wins | Review screen | Empty projections |
|---|---:|---|---:|---:|---:|---:|---|---:|
| Uniform 0.1% (actual 0.1189%) | 1 | active CSR | 156,296.9 | 282,792.9 | 1.7341x | 5/5 | pass | 245/256 |
| Uniform 1% (actual 0.9512%) | 8 | dense boolean | 123,316.7 | 153,911.5 | 1.3518x | 5/5 | pass | 171/256 |
| Uniform 10% (actual 9.9881%) | 84 | full CSR | 85,004.7 | 61,475.6 | 0.7123x | 0/5 | fail | 5/256 |
| Uniform 100% | 841 | hybrid | 251,522.6 | 245,620.3 | 0.9661x | 2/5 | fail | 0/256 |
| Observed-nonzero-outdegree singleton (separate diagnostic) | 1 | dense boolean | 130,346.6 | 299,610.0 | 2.2537x | 5/5 | pass | 0/256 |

The predeclared review screen is >=1.05 paired median speedup and 5/5
wins against that fastest baseline. Uniform low-activity speedups are
influenced by empty **observed** outgoing rows. The separate predetermined
singleton diagnostic cycles through all 40 positive-observed-outdegree
sources and therefore tests only nonempty projections; it also passes.
At medium activity the packed general path is slower than the fastest
baseline, and at full activity the existing cached hybrid path remains
faster by the review criterion. These negative regimes are retained,
rather than presenting the low-activity result as a general speedup.

Selected observed directed-pair visits across 256 projections were
250, 3,312, 30,147, 310,272 and 7,526 respectively in table order;
raw contact multiplicities 304, 4,123, 37,496, 386,304 and 9,376.
These differ because repeated contacts share a directed pair; convergent
pair visits above unique destinations were 0, 0, 1,419, 97,792 and 0.
They are logical observed-graph work metrics (not hardware load counts
or neural operations).

## Setup, memory, and qualification

Separate one-time measured preparation: packed 0.877 ms; hybrid 0.621 ms;
full CSR transpose 0.134 ms; dense bool 2.498 ms; active CSR no additional
preparation. Persistent accounted buffer payloads: active CSR reuses
the source, full CSR transpose 17,912 bytes, dense bool 707,281 bytes,
hybrid copied graph plus extra indexes 29,400 bytes, packed owned
NumPy payload 14,856 bytes plus estimated Python tuple/unique integer
objects 11,800 bytes (26,656 bytes accounted). The theoretical fixed-width
packed-mask capacity is 89,146 bytes, not additional actual allocation.
These measurements are not process RSS, peak memory, or memory traffic.

The measured result supports **opt-in low-activity/singleton structural
transport research only** on this observed graph. It does not support a
universal packed-path default, a neural runtime switch, or extrapolation
to larger graphs / GPU / other hardware. A prospective independent
measurement would be needed before any broader adaptive dispatch
qualification; the current data must not be reused to tune and claim
independent results. Defaults, functional integration readiness and
biological qualification remain unchanged.

The exact receipt guard
`tests/test_fish1_hmi_packed_actual_report.py` independently verifies
byte pins and every regime's median/rate/paired ratio/win/screen arithmetic,
denominator and workload identities, timing order, exact controls, and
retention of the failed rows. Three receipt-only tests passed using the
actual aggregate file, including mutation/refusal tests. This validates
the reported arithmetic and receipt, not a second physical benchmark.
