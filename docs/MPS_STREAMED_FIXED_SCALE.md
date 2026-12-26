# Bounded exact streamed fixed inference to 262K

Scale the verified wide split-key path to 131,072 and 262,144 neurons,
both degree16 and regional32 exact weight values per block. At 262K the
18-bit source leaves six local ID bits (including zero padding). Compare
the original 32-bit block-palette key with the wide split key at the same
model and input. No comparison across differing model sizes or with learning.

Reuse the existing tested periodic drive generator for stress and apply the
original sparse input rule with global timestep indexing. Build only the
two-row CPU source workload and retain the single unstimulated background
row. Generate at most 64 steps at once, including in the timing; no
full-horizon input tensor in the large-scale path. Independent per-row
formula checks every generated actual-device input value. Small CPU tests
compare the original full materialized inputs across irregular chunk
boundaries; real MPS input parity is also checked.

Keep the 512-step full horizon, 64-step native chunks and 32-step dense
reference tiles. Retain all graph and layout reserve factors, including
68 bytes per certified padded slot, and 12 host / 4 device bytes per
live input position; replace the full-horizon input dimension with the
enforced maximum live chunk dimension, plus a retained CPU base row.
Admission requires actual available host and MPS memory both before graph
construction and after certifying slots. Refuse insufficient headroom,
never bypass gates or omit full trace/checkpoint validation. Report
actual timings only for completed configurations; no default change.

## Actual free Metal results (PR #498)

Both 131K and 262K graph constructions passed the exact graph certificate
and native threshold checks on macOS 15.8.3 ARM64 / PyTorch 2.16.0 MPS.
At 131K both activity regimes completed all 67,108,864 generated input
positions each plus dense/native trace, flags, checkpoint and restoration.

| Neurons | Regime | Base steps/s | Split steps/s | Faster pairs |
|---:|---|---:|---:|---:|
| 131,072 | low | 386.09 | 358.74 | 1/5 |
| 131,072 | high | 365.92 | 377.68 | 3/5 |

Neither speed result qualifies. At 262K, the 4,194,304-edge graph had
6,501,920 certified padded slots, 2,645,189,248 bytes reserved at
construction versus 3,408,887,808 bytes host availability. Both native
variants reproduced all 116,508 threshold spikes, zero spike mismatches,
zero analog threshold errors. Full 512-step throughput was **not measured**:
both regimes refused the 64/32 live-buffer admission, requiring
2,325,373,568 bytes versus 1,957,724,160 and 1,957,888,000 available.
Do not treat the successful CI or threshold test as a throughput result.
Exact reports archived; no default change.
