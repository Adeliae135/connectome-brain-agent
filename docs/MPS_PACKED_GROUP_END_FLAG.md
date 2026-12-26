# Exact packed group-end rank metadata

PR #484 cut 67% of logical step packed-key visits in its actual 65K
conditions, but its throughput gain was only 3% for sparse activity and
not qualified. Group-end ranks carry eight int32 values per target; this
experiment packs them into two uint32 words (stored as raw int32 bits).

Only support the existing four-delay, eight-group native fixed circuit.
All cumulative ranks must be monotone and in 0..255; reject any target
outside that domain. Check a full exact CPU pack/decode round trip
before binding. The shader loads the two words once per target and
extracts the same eight unsigned byte endpoints. Retain original order,
keys, weights, flag handling, all present group-to-seed additions,
pending reconstruction, numerical precision, checkpoints and defaults.
No approximation. Test sign-bit words, 0/255, reject 256/negative/
nonmonotone/other shape/delay, compare decoded existing group layout,
then actual Metal signed-zero/burst/carry/restore and threshold checks.

The rank table is logically 32 bytes per target before, 8 bytes after;
at 65K this is 2,097,152 to 524,288 bytes. It is not measured bandwidth
or observed peak memory, and smaller metadata does not change the
logical visited key count. Retain prior memory ledger and add explicit
packing temporary reserve, without reducing admission.

Compare uncompressed group-end flag vs packed group-end flag on the
same fixed FP32 4K/65K degree16 512/256 sparse/stress full analog
workloads, actual free public GitHub Mac, five matched timings,
exact independent references and canonical restored boundaries, both
flag outputs and the same logical step key counts. No performance
claim or default promotion before actual qualified results.


## Actual PR #485 evidence

GitHub public macOS ARM64, PyTorch 2.16.0, actual MPS, run 51931506001,
synthetic merge 5370775d77faf86fe2cc9816158039055e6ecd1a.
Full analog fixed FP32 512/256, degree 16, five paired timings.
All four rows have zero spike mismatches and exact native restoration.

| Neurons | Activity | Baseline steps/s | Packed steps/s | Gain | Faster pairs | Qualified |
|---:|---|---:|---:|---:|---:|---|
| 4096 | sparse | 9924.89 | 9362.92 | -5.66% | 2/5 | no |
| 4096 | stress | 7608.73 | 7996.92 | +5.10% | 5/5 | yes |
| 65536 | sparse | 1428.34 | 1606.81 | +12.50% | 5/5 | yes |
| 65536 | stress | 1311.45 | 1418.25 | +8.14% | 5/5 | yes |

The 65K packed table is 524288 bytes vs 2097152. No physical memory
transaction measurement; logical step key counts unchanged. No default
change. Raw reports are byte pinned by the evidence test.
