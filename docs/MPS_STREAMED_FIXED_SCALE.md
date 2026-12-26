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
