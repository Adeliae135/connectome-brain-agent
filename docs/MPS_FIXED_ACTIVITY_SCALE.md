# Matched fixed-weight Metal inference scale and activity

This experiment measures the existing exact native inactive-event SELL
kernel versus the already validated single-pass traversal at matched
size and activity. It does not change the kernel, learning rules,
precision, structure or default. Prior measurements used different
horizons and devices; they cannot establish scale-independent throughput.

| Neurons | Directed edges, degree 16 |
| ---: | ---: |
| 4,096 | 65,536 |
| 65,536 | 1,048,576 |
| 131,072 | 2,097,152 |
| 262,144 | 4,194,304 |

All sizes use the same fixed batch-one FP32 model, 512 steps in two
256-step chunks, two deterministic low/high stimulation regimes and five
counterbalanced warm timing pairs. Each size runs in a separate actual
free public GitHub Mac process. Reference chunks are 32 steps. For each
admitted condition compare both native paths against the dense reference,
confirm exact native traces, every common-boundary canonical checkpoint,
and explicitly restored continuation. Threshold spike agreement and exact
activity counts are measured outside timing.

Report circuit steps/s, neuron-steps/s, actual emitted spike fraction
and potential outgoing synapse-event fraction (actual spikes times
outdegree). Potential event count is **not** the measured number of GPU
memory transactions, active neuron computations or FLOPs. Values do not
imply constant speed as model size increases, biological validation or
language model throughput.

Conservative construction planning on unified memory sums the previously
used separate host/device estimates. This retains the existing native
full-trace preflight; live headroom is checked before construction and
every timed condition. Refused conditions preserve memory evidence and
do not imply zero throughput or an estimate. Full report validation
requires every low/high condition measured or explicitly refused; no
precision or memory-admission relaxation and no paid resources.

Prior baseline evidence: PR #420, #422 (actual Metal), #421, #423, #424
(actual free T4). Measure matching scope before claiming an inference
scaling improvement.

## Actual free GitHub Mac measurements (2026-12-26, PR #482)

[Run 51927083019](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51927083019)
used exact source `54a04f7da3f8e0033a0d36f4dd7d2116dfe99e12` (tree
`6c1ff1b4860485a15a832466b6ae997b5982c696`) and tested merge
`8fa78a1a39de88420c66c6d542d3cd2f9af87604`. Actual ARM64 macOS
15.8.3, three logical CPUs, PyTorch 2.16.0, MPS device. Each size ran
independently on a free GitHub Mac; runner timing variance is expected.

| Neurons | Actual potential event fraction | Base steps/s | Single-pass steps/s | Qualified |
| ---: | ---: | ---: | ---: | :--- |
| 4,096 | 0.331% | 9,527.75 | 11,064.82 | yes |
| 4,096 | 11.133% | 4,291.92 | 3,835.25 | no |
| 65,536 | 0.331% | 1,354.01 | 1,576.47 | yes |
| 65,536 | 11.133% | 1,303.32 | 1,523.37 | yes |
| 131,072 | 0.331% | 625.64 | 720.83 | no (3/5 pairs faster) |
| 131,072 | 11.133% | 708.51 | 849.35 | yes |

Six actual full-analog reference cases passed with zero spike mismatches
and exact native traces and common-boundary canonical checkpoint/restore.
All threshold gates passed. The two 262,144-neuron conditions were
explicitly refused **before construction or timing**: required
3,590,324,224 bytes, actual host available 3,404,414,976 bytes. No
measurement or capacity claim for that size. The 65K to 131K sparse
single-pass throughput fell by approximately 54.3%; the corresponding
stress throughput fell by approximately 44.2%. No scale-independent
throughput, universal kernel gain, or default promotion.

All four original reports are byte-pinned under
`evaluation/results/metal_fixed_activity_scale_{4096,65536,131072,262144}_qc.json`
and checked by the original strict report validator.
