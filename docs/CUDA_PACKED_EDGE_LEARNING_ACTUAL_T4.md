# CUDA packed-edge local learning: actual T4 screen (not qualified)

**Status:** valid completed screen, below its predeclared speed
qualification. Preserve the result for audit; do not promote the
candidate, change defaults, stack variants, or rerun solely to cross
the threshold. The isolated implementation was not added to main by
this archive.

## Measured source and change

Exact isolated commit
[`300014ce74fa528484c3caa6d7d42c73aef99582`](https://github.com/Adeliae135/connectome-brain-agent/tree/300014ce74fa528484c3caa6d7d42c73aef99582),
tree `990c3c9c621ec4df3fc3cee8a6f008ee4cc35ab4`. The
[original isolated design and preregistration](https://github.com/Adeliae135/connectome-brain-agent/blob/300014ce74fa528484c3caa6d7d42c73aef99582/docs/CUDA_PACKED_EDGE_LEARNING.md)
and [original CPU-only evidence plan](https://github.com/Adeliae135/connectome-brain-agent/blob/300014ce74fa528484c3caa6d7d42c73aef99582/evaluation/native_cuda_packed_edge_learning_plan.py)
remain at that commit; all 14 source/test Git blob IDs are in the
capture manifest. They are historical pins, not a claim about current
main.

The isolated local rule packs the canonical source (20 bits),
target (20 bits), delay-minus-one (10 bits) and inhibitory flag (1 bit)
in a checked nonnegative int64 slot. It reuses the private delay and
same-size guard clone without introducing persistent extra metadata.
Canonical graph, weights, delay semantics, FP32 rule order, ABI,
dispatches, learning and checkpoint semantics remain unchanged.

Local-update logical descriptor width: **25 to 8 bytes/edge**
(17 bytes or 68% less); at the measured 1,048,576 edges and 1,024
steps this is 18,253,611,008 logical byte-width opportunities.
This is not measured physical GPU traffic, bandwidth, cache behavior,
total resident/peak memory, latency or FLOPs. The existing #520
profile (approximately 35.42% of its instrumented native window in
`update_edge`) motivates the experiment but is not a stage profile
of this run.

The candidate and baseline are generic active, noncompact, unprofiled,
non-budget-identity, with no additional optimization stacked.
The independent edge-phase result in
[CUDA_EDGE_PHASE_LEARNING_ACTUAL_T4.md](CUDA_EDGE_PHASE_LEARNING_ACTUAL_T4.md)
remains separate; likewise do not pool these pairs with any previous
single-pass or identity-budget screen.

## Actual free Tesla T4 comparison

Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0.
Single bounded synthetic full-learning condition: 65,536 neurons,
1,048,576 edges, 1,024 steps, 512-step native chunks, batch one,
competitive float32 learning. Five alternating synchronized
uninstrumented warm pairs. The original internal 900-second limit
and external 950-second benchmark command cap were retained.
The dedicated test command took 215.322 s; the bounded benchmark
command completed in 223.033 s.

| Native variant | Median elapsed (s) | Steps/s |
|---|---:|---:|
| Generic active baseline | 0.994901807 | 1,029.247301 |
| Isolated packed edge | 0.948602031 | 1,079.483246 |

- Median throughput gain: approximately **4.88084%**.
- Median of the five paired ratios: **1.0488084301813518**.
- Candidate faster in **5/5** pairs.
- The predeclared gate is paired median >=1.05 **and** at least
  four wins. The raw median is below 1.05, so **not qualified**,
  irrespective of rounding, wins or successful numerical checks.

All three planning tests and six dedicated tests passed without
skips (operator-observed prerequisite commands and successful
receipt; not an independently archived full test transcript).
The checked host proofs included 58,450 kernel edge cases, 175,350 FP32
positions, and rejection of 4,800 malformed endpoint/delay cases
and 3,600 malformed packed-word cases. All five captured prerequisite
command exits were 0. The report-gates command completing successfully
does not imply that `screen_qualified` is true.

Both native threshold cases had 29,126 spikes, zero spike mismatch,
zero maximum absolute voltage error, and passed checkpoint checks.
The full signed native outputs and canonical checkpoint passed, as did
both restores and the independent chronological reference.
The trajectory checked 67,108,864 spike positions (0 mismatches),
268,435,456 analog positions at the unchanged tolerance, two native
chunks and 16 reference tiles. It produced 7,471,104 spikes and
839,325 changed edges. The largest reference trace errors were
0.0000228882 mV voltage, 0.0001220703 pA adaptation, 0.0005493164 pA
excitatory current and 0.0001831055 pA inhibitory current.

The native-state requirement was 3,473,408 elements, with the existing
limit of 10,000,000 untouched. The original host/CUDA requirements were
5,876,219,904 / 5,540,675,584 B, plus 268,435,456 B transient encoding
reserve on each, giving unchanged combined minima of
6,144,655,360 / 5,809,111,040 B. The early available host and free CUDA
memory were 11,493,507,072 / 15,420,162,048 B. The in-benchmark measured
available host and free CUDA memory were
11,478,818,816 / 15,420,162,048 B. Both strict gates passed; reservations
are not observed peaks. These observations came from a single free
allocation, with zero paid compute units and no sessions observed
after release. Runtime availability and cost observations are
operator-reported, not a provider-signed attestation.

## Immutable archived evidence

- [Exact completed report](../evaluation/results/native_cuda_packed_edge_learning_long_t4_qc.json):
  5,309 B; SHA-256 `9a1a954e0972c0e8be490c8b124a1444a46add6d88572ec4cdbfd3fcdc2b97ff`.
- [Exact original capture manifest](../evaluation/results/native_cuda_packed_edge_learning_long_t4_provenance.json):
  3,673 B; SHA-256 `6319e284ea8691904f9a1b0523fed451c1f4808c51f829e60a5a836ee9ba9d5f`.

Both original JSON files contain only synthetic benchmark results,
source hashes, environment versions and command receipts. Preserve
the byte-exact evidence with scoped `-text` checkout attributes.
Do not publish private notebook identifiers, account information,
browser captures, or untargeted logs. The archive-only standard-library
test verifies the exact bytes, historical condition and source pins,
prerequisite command statuses, both strict memory admissions,
logical descriptor arithmetic, exact/reference/restore result fields,
and independently recomputes the five-pair *unqualified* screen.
No CUDA import, compilation, network, model change or new measurement
is needed. Altered or CRLF-normalized evidence is rejected.

This is one synthetic full-learning screen, not fixed-weight inference,
biological validation, cognitive performance, performance on larger
circuits or a positive default-qualification result.
