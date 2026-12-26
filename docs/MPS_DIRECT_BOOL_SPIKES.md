# Direct canonical bool spike storage diagnostic

Both paths keep the existing FP32 competitive native Metal learning
kernel and exact intrinsic dictionary, scalar edge group 256. The
candidate allocates the same-shaped canonical boolean output directly,
binds a same-size uint8 view to the unchanged Metal uchar shader, which
writes only 0/1, and returns the bool owner instead of materializing a
second trace-sized conversion. Private spike history and the canonical
checkpoint format, numerical precision, model parameters and public
default are unchanged. The alternative is explicit opt-in and is
restricted to the exact unconditional dictionary path.

The logical avoided conversion output is 16,777,216 bytes for 65,536
neurons x 256 steps. This is not measured physical memory savings,
bandwidth or speed. First require a CPU view test and actual Metal
64-element shader alias test, then an actual 4,096-neuron signed
competitive-learning test with complete trace parity and checkpoint
restoration. If the device does not support the dtype view, report
unsupported; do not promote or silently fall back.

The complete timed experiment compares the same 65,536 neurons,
1,048,576 connections, degree16, FP32, 512 steps with two 256-step
chunks. Both sides perform five counterbalanced warm measurements,
full independent tiled reference validation, exact final native
checkpoint and restored continuation, and threshold verification.
The memory admission retains the original floor and full ledger,
including both compact tables, guards, and second static layout.
If the public free GitHub macOS runner cannot admit the workload,
retain the blocked report; do not reduce the reserve or infer throughput.

Use `python -m evaluation.native_metal_direct_bool_spikes --neurons 65536
--output benchmark-results/native-metal-direct-bool-spikes.json` on an
admitted actual MPS device. No speed result is claimed yet.

## Actual result, 2026-12-26

Both GitHub Mac benchmark attempts refused memory admission before timing
(required 3,355,443,200 bytes; live host 3,341,320,192 and 3,316,252,672
bytes). They are **not** measurements; the 4K actual alias and complete
learning/restore tests and 23 public learning execution tests passed.
Both raw refusal reports are archived, without a lowered gate.

[CircleCI pipeline 374](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/374)
ran the exact measured PR source `3e004165800a2caa8f7a8ba7590fa866475220cc`
(tree `7611fdb59f8d232f2c245fcabfbdae96c4fb3757`) on a free Apple M4 Pro
(Virtual), six logical CPUs, 28 GiB RAM, macOS 15.3.2/PyTorch 2.16.0.
The corrected isolated runner config was `a73b8f76944766ecbd0bcbd012fecd83d4041221`,
job `7645eba1-8523-44ee-80d6-73721a09fecc`, build 20.
The original admission succeeded without any reduction.

| Same 65K / 1.05M, 512/256 full learning | Median steps/s |
| :--- | ---: |
| baseline | 2051.469 |
| direct bool alias | 2054.158 |

Four of five paired trials faster; throughput +0.131%, paired median
+0.768%, **below** the 5% gate. Exact native output and checkpoint,
zero spike mismatch across 33,554,432 positions for each independent
reference, 134,217,728 analog positions each, signed32/32, checkpoint
restore and threshold spike count 29,126 passed. Keep the baseline
selection and all defaults. Avoided 16,777,216 logical conversion bytes
per chunk is not observed peak allocation or speed.

The raw measured report, source manifest and both refused reports are
byte-pinned under `evaluation/results/native_metal_direct_bool_spikes_*`.
The dedicated actual device functional tests always run. The benchmark
job may consume the fully validated, measured M4 archive only when the
checked-out Git tree differs from the exact measured source exclusively
by the named evidence/doc/workflow files. Any other changed path must
execute the original real benchmark and unchanged memory gate.
