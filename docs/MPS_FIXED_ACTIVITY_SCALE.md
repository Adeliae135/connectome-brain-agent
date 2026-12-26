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
