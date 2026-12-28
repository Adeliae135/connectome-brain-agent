# Actual 4K deferred Metal correctness (#566)

This is an archive of one completed, synthetic correctness qualification
of the isolated deferred-emission adapter, not a throughput benchmark
or a backend promotion. No additional execution is performed here.
The immutable raw receipt is
[`native_metal_deferred_4k_qualification_566_qc.json`](../evaluation/results/native_metal_deferred_4k_qualification_566_qc.json).

## Provider and source provenance

- [PR #566](https://github.com/Adeliae135/connectome-brain-agent/pull/566), first opened attempt only.
- [Actions run 52259627619, job 161610014939](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52259627619/job/161610014939);
  the existing two test commands and step 7, "One-shot actual deferred Metal 4K correctness only",
  completed successfully on 2026-12-28 UTC. Step 7 was not skipped.
- The job logged the reviewed event graph, actual source check
  (53 dependency blobs + 5 review blobs), runner exit 0, and
  bounded original JSON receipt. The base64 stream was decoded
  without reformatting. Independent readback matched every byte.
- Receipt: **24,394 bytes**, SHA-256
  `87c0b3528b38963b9c226d2cb0cf22c1d0ecb5f58dafaf5df83e8b1e8d97989e`,
  Git blob `aa315df55db98d0cee5832a01f893015b8bc68e9`.
- PR head `dbc3fd556a9ad824893c6d0ffa2f3abb3a0dfd5e`;
  event merge `026623341cf12ba3e326dfcc7c58c7a63d0dd10d`.
  Actual computation ran in a separate clean, detached checkout of
  [reviewed #565 commit](https://github.com/Adeliae135/connectome-brain-agent/commit/b3ff1b0280f1ab3adb82439946f63f84a8f61f02)
  `b3ff1b0280f1ab3adb82439946f63f84a8f61f02`,
  tree `a6fccc3e3862578c9c5f0bcb1732964a44cdae3e`,
  unchanged before and after. The exact reviewed plan and runner
  SHA-256 values and 53 dependency pins are in the report. Independent
  CPU verification of the original plan's `validate_complete` gate
  returned true; the 53 pins match the reviewed Git tree.
- Hosted `macos-15`, observed Apple M1 (Virtual), arm64,
  macOS 15.8.3, 7,516,192,768 bytes system RAM, three logical CPUs,
  Python 3.12.10, torch 2.16.0, actual MPS, explicit disabled fast math
  and CPU fallback. This is not an Apple M4 Pro measurement.

## Correctness and exact dispatch receipts

Fixed workload: 4,096 neurons, 65,536 directed synthetic edges, four
delays, competitive FP32 learning, batch 1, 128 main steps in chunks
of 64, independent chronological reference tiles of 32, plus
adversarial late-emission, replay, threshold and fault checks.
Native candidate versus native baseline matched all spike positions,
all four signed analog fields, and canonical state and pending rings
bit-for-bit. Each successful case was explicitly MPS synchronized.

| Native paired cases | Steps per side | Spike positions | Analog positions | Baseline calls | Candidate calls | Fused / avoided calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main two chunks | 128 | 524,288 | 2,097,152 | 402 | 292 | 110 (27.36%) |
| Main + late cases + threshold | 145 | 593,920 | 2,375,680 | 462 | 343 | 119 (25.76%) |
| All six valid cases including extra 64-step native replay | 209 | 856,064 | 3,424,256 | 663 | 489 | 174 (26.24%) |

Counts are paired positions, not doubled for the two sides. Replay
repeats the second main chunk, not a new independent trajectory.
All successful native submissions were acknowledged, with zero
unknown calls. Dispatch-count reductions are not wall-clock speedups.

The independent chronological reference used eight tiles for 144
steps plus a separate one-step threshold case: 593,920 spike
positions per native side, zero reference spike mismatches.
Both native sides satisfied the original rtol=1e-4, atol=2e-3
analog and checkpoint checks. In the four tiled cases the largest
absolute reference differences on either side were respectively
1.1444091796875e-5 mV (voltage), 1.52587890625e-5 pA (adaptation),
3.0517578125e-4 pA (excitatory current), and 6.103515625e-5 pA
(inhibitory current). The threshold fixture gives 1,820 spikes on
each side with zero spike mismatches and zero voltage error.

The two 1,116,930-byte synthetic checkpoint payloads were each
verified and decoded at step 64; canonical decoded state and each
live versus restored continuation matched bitwise. Separate variant
metadata gives different serialized payload hashes. No payload is
archived. Learning changed 52,392 excitatory edges and zero
inhibitory weights. The late case exercises 32,768 signed-negative-zero
pending positions, 4,096 final zero-reward spikes and nonempty
excitatory and inhibitory rings/current during continuation. A fresh
deliberately corrupted private layout was refused before learning
dispatch, permanently poisoned, and refused reuse with zero
attempted or unknown calls.

The four memory admissions passed without weakening the original
3,355,443,200-byte gate, the 1,048,576-byte adapter reserve, or the
10,000,000 native-state-element cap. Required bytes remained
3,356,491,776; the smallest observed effective admission headroom
above that requirement was 172,490,752 bytes.

## Limits and archive verification

No task timing was collected or inferred. This does not qualify 65K
operation, guarantee performance on larger circuits, or establish
biological fidelity. It does not promote the adapter, change any
runtime/default/CI or request another actual run. The existing
larger-scale correctness and independent five-pair performance gates
remain separate. The receipt contains only synthetic qualification
metadata, hashes, aggregate values and checks, not raw human data
or serialized model checkpoints.

The CPU-only archive guard always verifies the raw-byte digest,
immutable historical pin-set digest, source checkout identity and
exact totals. It also repeats the original actual report gate while
the live plan, runner and all 53 source blobs still match the
reviewed #565 checkout. Future legitimate source changes explicitly
skip only this live-source revalidation; the historical receipt and
independent archive checks remain intact, and changed source gains
no qualification from this archive. An altered/partial receipt is
always rejected. Run from the repository root:

```sh
python -m pytest -q tests/test_metal_deferred_4k_actual_evidence_archive.py
```
