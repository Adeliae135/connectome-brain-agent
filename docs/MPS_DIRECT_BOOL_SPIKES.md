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
