# CUDA edge-phase wrap: actual T4 screen (not qualified)

**Status:** valid completed negative performance result. Both measured
native paths passed the original numerical and checkpoint gates. The
candidate did **not** meet its predeclared speed qualification and is
not promoted or combined with other candidates. The isolated source
remains available for audit; no implementation or default changes are
introduced by archiving this result.

## Measured source and change

Exact isolated commit `625c21f63010ef48e8aee9983b1d6f97eb97c1f0`,
tree `3d1ee641627f5e53a4912364a268b88ee8ae6564`, on
[`adelie/cuda-edge-phase-wrap-isolated-20261227`](https://github.com/Adeliae135/connectome-brain-agent/tree/625c21f63010ef48e8aee9983b1d6f97eb97c1f0).
The original [isolated source description](https://github.com/Adeliae135/connectome-brain-agent/blob/625c21f63010ef48e8aee9983b1d6f97eb97c1f0/docs/CUDA_EDGE_PHASE_LEARNING.md)
explains the checked integer wrap and host fixtures. All 12 measured
source/test Git blob identities are retained in the original capture
manifest. Before/after native FP32 operations, ABI, layouts, rule modes,
state cap, input/reward schedule, and validity guards were unchanged.
Only the checked host ring phase replaces a per-edge dynamic modulo
expression. The candidate and baseline use the generic active,
noncompact, unprofiled, non-budget-identity path.

#520 attributed approximately 35.42% of the instrumented 65K native
window to `update_edge`; that earlier profile is not a stage measurement
of this run. The previous #522/#527 identity-budget and #543 single-pass
emission candidates were not stacked or modified. Source inspection
and CPU proof established 1,073,741,824 logical delay-modulo opportunities
removed over the measured horizon, not physical GPU instructions,
memory transactions, latency improvement, or guaranteed speed.

## One actual free Tesla T4 comparison

Actual hardware: Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130,
CUDA 13.0. One bounded same-run comparison, 65,536 neurons,
1,048,576 edges, 1,024 steps, 512-step native chunks, batch one,
competitive FP32 full learning. Five alternating uninstrumented warm
pairs, identical inputs, synchronized full calls, unchanged validation.
The 900-second internal deadline and independently bounded 950-second
benchmark command were retained. The benchmark command completed in
233.5962 s; the actual five-test CUDA suite completed in 225.388 s.

| Native variant | Median elapsed (s) | Steps/s |
|---|---:|---:|
| Generic active baseline | 0.942893962 | 1,086.018196 |
| Isolated edge-phase wrap | 0.950062679 | 1,077.823624 |

- Median throughput change: **-0.754552%**.
- Paired median improvement: **+0.143052%**; candidate faster in **3/5** pairs.
- Predeclared minimum: paired median >=5%, with >=4/5 faster. **Not qualified**.
- Preserve the actual negative comparison; do not repeat solely to accumulate
  samples or assume this expression explains the measured bottleneck.

All three plan tests and five dedicated tests (including the actual CUDA
regression, no skips) passed. All five captured command exits were 0,
including the strict measured-free memory preflight, bounded run and
original report gate; those checks admit a valid completed result, not
a positive performance claim. The archived independent validator also
passed with `screen_qualified: false`. Both native full signed outputs
and canonical checkpoints, both restores and the independent chronological
reference passed. The comparison checked 67,108,864 spike positions
(zero mismatches), 268,435,456 analog positions at unchanged tolerance,
2 native chunks and 16 reference tiles. Both native threshold cases
produced 29,126 spikes with zero spike mismatch/voltage error; full
trajectories contained 7,471,104 spikes and 839,325 changed edges.

The original 10,000,000 native-state limit is unchanged, with 3,473,408
required elements. Before actual CUDA tests, measured available host
memory was 11,539,894,272 B and free CUDA memory 15,420,162,048 B,
against unchanged 5,876,219,904 B and 5,540,675,584 B requirements.
The benchmark's independent admission likewise passed (host
11,540,242,432 B; free CUDA 15,420,162,048 B). The single allocation
was observed to be free and disconnected after evidence capture; the
capture manifest is an observed receipt, not a provider-signed
attestation.

## Immutable evidence

- [Original actual report](../evaluation/results/native_cuda_edge_phase_learning_long_t4_qc.json):
  4,912 B, SHA-256 `f27240a67aaf631b3216bc1838bfc4b2d0f5820c93ca14340870440a0a552731`.
- [Original capture manifest](../evaluation/results/native_cuda_edge_phase_learning_long_t4_provenance.json):
  3,325 B, SHA-256 `7380267e90d5073c132e447130c328ad0dfb8bf11fea237528f1692563789edf`.

Both JSON files are byte-exact, with scoped `-text` checkout attributes
preventing CRLF conversion. The archive-only CPU regression checks the
byte hashes, captured source/condition, actual T4 metadata, original
memory gates, completed prerequisites, exact/reference/restore status
and independently recomputed *unqualified* five-pair timing. It pins the
five pre-existing baseline source files while leaving the seven isolated
candidate sources/tests on the measured commit; their full pinned
validator was independently run on the recovered bytes. It requires no
CUDA, compilation, network or new measurement.

This synthetic 65K full-learning screen is not fixed-weight inference,
not biological or cognitive validation, and not evidence of gains at
other circuit sizes or hardware. It does not justify default adoption,
a combined variant, an additional resource allocation, or pooling
its timing pairs with independent experiments.
