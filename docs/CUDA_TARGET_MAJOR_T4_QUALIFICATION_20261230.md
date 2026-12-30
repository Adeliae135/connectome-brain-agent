# CUDA target-major actual T4 qualification, 2026-12-30

## Provenance and scope

Actual free Colab NVIDIA Tesla T4 (15 GiB class), CUDA 13.0, PyTorch
2.14.1+cu130, Python 3.13.18, GCC 13.3.0 and nvcc 13.0.88. Exact measured
historical candidate PR #583 commit `4652e0d5e897bd7efa0e37575ea664606b4996be`,
tree `d54d66aa23a7f679d2d0c1b1076b4679f1d1a746`, with all 61 recorded
Git blobs verified. The official Ninja wheel and executable were cryptographically
pinned; setup and independent recheck passed. The original failed version-text
check remains an independent terminal record, not a passed benchmark.

The actual raw result is `evaluation/results/native_cuda_target_major_learning_t4_qc_20261230.json`.
SHA-256 `1b7011897a3560e0fc63761b7cc3393e3562e1e1dd3007b53d952a5c75cf07d2` (10,100 bytes).
Run manifest SHA-256 `3316e7b314301b1980aa409137744609b8cc03005e4beb0adffe7b882903177d`.
Setup and recheck receipt SHA-256 respectively
`90471efe697406766239557abae27889204a3c61f7221b1a383707eec0c8c645` and
`ce72febcc638b73c5a1b5093752de88441804376a37d4a48782dc14eb0cad3fb`.
The operator released the free GPU immediately after completed verification.

## Actual measurement and gates

One synthetic full competitive-learning condition: 65,536 neurons,
1,048,576 edges, 1,024 steps, chunk 512, FP32. No 131K or larger-scale claim.

| Metric | Result |
|---|---:|
| Base median throughput | 1,131.57 steps/s |
| Target-major median throughput | 1,265.28 steps/s |
| Ratio of medians | 1.11816 (+11.82%) |
| Paired wins | 5/5 |
| Plan / CPU / actual tiny CUDA tests | 5/5, 9/9, 2/2 (zero skips) |
| Spike mismatches | 0 across 67,108,864 positions |
| Analog positions compared | 268,435,456 |
| Checkpoint/restore | Both variants passed |

The paired ratios are 1.10091, 1.07927, 1.11854, 1.12559 and 1.11816. The
original screen qualification gate (at least 1.05 paired ratio and at least
4 wins, all correctness and memory admission criteria) passed. Threshold
stress parity was exact (29,126 spikes each, no mismatches or voltage error).
The independent reference gates and native signed trace/checkpoint tests passed;
analog maximum differences are reported in the raw output, not claimed zero.

Private guard/tensor bytes were 57,889,280 vs 48,153,616 canonical guard bytes.
These are scoped logical backing allocations, not total process memory or
hardware traffic. The screen is a candidate result, not a default promotion,
a biological simulation claim, a human cognition result or a generalized
performance guarantee. No paid compute units were used.

## Current-main integration

The eight original measured candidate file blobs remain unchanged. Current
main at `23189c521eb6a956c599204ecbb0101f9e636f17` was independently
checked against all 52 source pins; they match. The two historically absent
byte-preservation rules are appended without removing other current rules.
The historical PR is preserved; this clean integration adds this evidence
and raw result without changing the tested candidate behavior. The actual
historical T4 result does not substitute for current-tree ordinary CI.
