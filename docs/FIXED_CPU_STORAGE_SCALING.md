# Fixed CPU named-storage scaling v1

This is a new small evaluation of the original fixed-weight FP32 CPU eager
active-CSR engine, after the additive inventory in #630. No cold-reader adapter
or runtime changes are involved. The Git base is
`20b9f6ace966f87e09229a8bb30d76af8f09c6ba`; the script verifies exact Git blob
hashes of the inventory, prepared engine, and five relevant dynamics/connectivity
sources. These seven direct pins are not a complete build attestation. Execute only
from an otherwise verified checkout with the existing CPU PyTorch dependency.
No download or GPU allocation is required.

## Prespecified synthetic cases and predictions (not empirical results)

| Case | Neurons N | Directed edges E | Degree | Predicted engine backing bytes | Predicted engine + checkpoint bytes |
|---|---:|---:|---:|---:|---:|
| base | 128 | 512 | 4 | 49,704 | 57,896 |
| more_neurons | 512 | 2,048 | 4 | 198,696 | 231,464 |
| more_edges | 512 | 8,192 | 16 | 684,072 | 716,840 |

Each neuron connects to the next 4 or 16 distinct IDs modulo N. Polarity is
determined by source-ID parity; delay 1 or 2 by offset parity. All weights
are 0.25 nS (fabricated engineering topology, not actual brain data). This
keeps four occupied (delay, polarity) groups in all cases. The first
comparison scales neurons and edges fourfold at equal degree; the second
increases only degree/edges. Both have a fixed group count, batch of two,
four integration steps at 0.2 ms and identical synthetic drive convention.
There is no timing or learning measurement.

The analytic hypothesis includes every named array in the existing inventory:

- Canonical graph: two int64 indices, float32 weight and bool flag = 21E.
- Guard snapshots of those four arrays plus bool sign-bit guard = 22E.
- Per-group row/pre/post int64, FP32 weight, CSR int64 order = 36E.
- Four CSR pointers of length N+1 and width 8 bytes = 32(N+1).
- Ten FP32 AdEx vectors = 40N; two FP32 decay scalars = 8.
- Thus predicted original-engine union = **79E + 72N + 40 bytes**.
- Two batch rows of voltage, adaptation and two conductances plus both
  two-slot-delay rings: **64N** optional checkpoint backing bytes.

Predictions require nonoverlapping exact storage of these named tensors;
an alias, capacity change, type change or different parameter count must be
reported as a discrepancy, not silently omitted. Slot counts, per-label logical
and storage bytes, all-name union, and overlap excess must all agree. Ordinary
graph and checkpoint validators remain in place. No guard reduction or default
engine modification is proposed.

## Execution and receipt

```sh
python -m unittest discover -s tests -p test_fixed_cpu_storage_scaling.py
python -B -m evaluation.fixed_cpu_storage_scaling
```

The second command is Linux-only and runs three sequential fresh subprocesses
with one CPU thread, a 60-second timeout per process, and no retries. Each case
uses the real engine and checks the actual saved checkpoint after exactly four
steps. The returned per-case receipt contains **actual** inventory reports,
configuration fingerprint, runtime versions, direct source pins, observed
kernel VmRSS and lifetime VmHWM at six named phases (after imports/thread
setup, after constructing config, immediately before/after prepared inventory,
and before/after checkpoint inventory). Input construction lists, drive and
trace are not held in the final phase. The main command emits a complete receipt
only if all three cases and source checks succeed; mismatches exit nonzero with
observed and expected category details in the error. Timeout or missing PyTorch
is failure to measure, not a zero result.

Named union counts process-virtual backing, not resident RAM. Small resident
changes can be quantized or obscured by interpreter, Torch allocator, graph
fingerprinting, validation temporaries, Python objects, pages, and OS accounting.
VmHWM is a whole-process lifetime peak and cannot be assigned to the named
phase. Neither VmRSS nor VmHWM is a sum of the named tensors. Do not equate
their difference to storage savings or extrapolate these tiny cases to 10B.
Use larger experiments only after a separately reviewed protocol. No GPU,
wall-clock performance, learning, cold cache or hardware memory-savings claim
is made by this script. Its deterministic arithmetic and receipt-format tests
are fabricated-unit controls, not proof that the actual measurement ran.

Actual measurements have not been collected until the full three-case receipt
exists. Report the prediction table as predictions until that condition is met.
