# CUDA full-learning stage profile

**Status:** opt-in measurement tool; actual bounded 4K and 65K CUDA profiles are verified. No optimization speedup is claimed.
Neither the signal path, numerical precision, checkpoint format, dispatch order nor
default runtime configuration is changed.

## Why profile instead of guessing at a kernel?

At main `91f06e50ddb2e7d61e21596555cece73cd900d74`,
the completed [Tesla T4 report](../evaluation/results/native_cuda_learning_long_65k1024_qc.json)
has 65,536 neurons, 1,048,576 synapses and 1,024 full-competitive FP32 steps.
Changing chunk size 256 to 512 increased median throughput from **906.26 to
1,062.69 steps/s** (all five paired trials improved). This cut native extension
calls per horizon from four to two. It **did not** cut inner CUDA kernel launches:
four per step plus 128 rewarded budget launches = **4,224 per horizon** in both
modes. The last-chunk counters in the artifact (1,056 and 2,112) independently
agree. Wall time alone does not distinguish Python/checkpoint amortization,
changed host–device overlap, or time spent in a specific kernel.

There is separate, actual [M4 Pro Metal stage evidence](../evaluation/results/circleci_m4pro_large_stage.json).
At fixed 2,097,152 edges, moving from 131,072 to 262,144 neurons changed the
median interval sum across **32 probed steps**: integration 2.42 to 5.39 ms;
emission/projection 9.48 to 12.91 ms; edge update 9.90 to 9.62 ms. Those
are individually instrumented stages, not an additive end-to-end breakdown
or a CUDA measurement. Do not transfer a Metal bottleneck to NVIDIA hardware.

Pinned Git blob IDs: T4 report `5e88b41b271d2f1ace5cdeba02079b326353040c`;
Metal report `2bfe5595469c9030076dcdf28eb2ec5252ccb755`; native CUDA wrapper
`631c3e850538afc118a90593dcfb0a61a63dcfae`.

## Collect only on an already-confirmed free NVIDIA machine

Do not provision a runner, start a notebook, buy credits, or schedule this in CI
automatically. Use an exclusive GPU process, with repository dependencies, a
compatible CUDA compiler and a CUDA-enabled PyTorch with working Kineto/CUPTI
kernel tracing. The command can build the existing native extension on a cold cache.
First run the small case below. Only if its accuracy, capture and free-resource
checks pass, run the **separate** 65K case in the same verified free environment
to assess a more representative graph. No CPU/MPS fallback or fabricated trace.

```sh
python -m evaluation.native_cuda_stage_probe --output cuda-stage-4k.json
python -m evaluation.native_cuda_stage_probe --neurons 65536 --output cuda-stage-65k.json
```

Both bounds use 16 synapses/neuron, one batch, 32 deterministic stressed steps,
and mixed positive/negative/zero reward. Three warm profiled samples alternate
order with three synchronized unprofiled full-API wall controls. The probe
wraps **only** the single existing native extension invocation. No instrumented
kernel compilation, synchronization between kernels, or change of native code.
Raw traces stay temporary; output refuses to overwrite an existing file.

The parser checks the complete ordered event schedule against the independently
computed reward flags and the runtime dispatch counter (132 GPU kernels expected
for this 32-step graph). It rejects missing/CUPTI-disabled records, suspect
timings, mixed devices/streams, overlaps, copies, and unknown kernel names
rather than counting host launch API calls as GPU work. All four analog traces,
spikes and every field of the final checkpoint must be bitwise identical between
profiled/control executions; a serialized-and-restored split continuation must
also agree. The prepared implementation is an additional independent gate with
the existing repository tolerances; its maximum analog errors are reported.

## Interpretation

Use the three per-stage totals and gaps **within the same traced native GPU
interval**. A consistently large stage nominates a candidate for a same-size
controlled experiment. A large inter-kernel gap is *unattributed time on this
stream*, not proof of CPU starvation, a memory bottleneck, or a saving available
through fusion. Unprofiled wall time includes boundaries/validation; do not
subtract either measurement from the other. Only later paired, uninstrumented
benchmark data at the target horizon with exact checkpoint/trace checks can
establish a speed gain. Do not infer 1,024-step, 131K, fixed-weight inference,
Metal or real-time performance from the bounded 32-step probe.

CPU-only regression (trace fixtures, not a CUDA benchmark):
`python -m unittest discover -s tests -p test_native_cuda_stage_trace.py`.

## Actual free Tesla T4 evidence (PR #520)

Measured on exact commit `004a6e82e197762f5fa3a8e81d3ac7d9b883f626`,
tree `87c6e4436eb681ecf6199029fdd352a22a6527db`, PyTorch
2.14.1+cu130, CUDA 13.0, free Colab T4. Both reports have three complete
132-kernel profiles, exact profiled/unprofiled outputs and checkpoints,
exact restored split continuation and existing independent prepared
reference tolerance. The excitation error against the independent
reference is 0.00018310546875 pA, other analog errors are zero; exact
native comparisons are bitwise.

| Circuit (32 steps) | Native interval median | Emit/project | Update edge | Apply budget | Unprofiled full API median |
|---|---:|---:|---:|---:|---:|
| 4,096 / 65,536 edges | 3.772 ms | 61.70% | 15.45% | 9.87% | 12.105 ms |
| 65,536 / 1,048,576 edges | 29.345 ms | 34.41% | 35.42% | 24.69% | 90.497 ms |

Percentage columns are medians of per-run fractions of the profiled
native device interval, not end-to-end time. Integration/history/gaps
occupy the remainder. The 65K scale shifts the major work toward edge
updates and budget application as well as projection; prioritize each
with a matched experiment. Unprofiled wall time is only a control for
this 32-step scope, not a 1,024-step throughput claim.

Exact aggregate reports (no raw trace published):
- [4K](../evaluation/results/native_cuda_stage_4k_qc.json), SHA-256
  `32c2b47146a0c2794a6c2d8be25804e03861cebd6ccbed8b704a1cf31a18dde9`.
- [65K](../evaluation/results/native_cuda_stage_65k_qc.json), SHA-256
  `2b3c605ea569cd5550937d527fdf61e2022ee80aaf499983810546ef020019eb`.

The report bytes were independently rehashed after recovery from the
notebook output; no trace values or source code were modified.
