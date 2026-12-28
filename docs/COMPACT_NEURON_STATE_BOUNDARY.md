# Experimental exact compact neuron checkpoint boundary

**Status:** isolated, opt-in CPU storage representation proof; not a live
runtime layout or a new model default. No GPU run, whole-network capacity,
inference speed, biological acceptance or live RAM reduction is claimed.
The actual CPU adapter and circuit continuation tests are mandatory
normal-discovery tests and have not been executed in the local preparation
environment (Torch absent). Do not claim those gates before their real results.

## Source and scope

Prepared from exact main
`5d842f0994e7de7b431adf897fbc67c93a61c806`, tree
`f7b7d00c68c500339aa8f274a3418451775bcba1`. All 22 existing actual
procedural checkpoint bridge dependency blobs, original bridge and existing
adaptive codec separately verified unchanged:
- `scripts/procedural_checkpoint_bridge.py` Git blob
  `3955750cd641716b5d35617e313f338b4ab270a8`.
- `evaluation/adaptive_exact_field_storage.py` Git blob
  `52a5506477135a568e10d0d209d66cee5c010555`
  (22,754 bytes, SHA-256
  `42545ed6f8be03b6802fd0c99af33f1b24a3f25be379ffaba29276b4870d7718`).
- Existing heterogeneous AdEx state
  `core/dynamics/heterogeneous_adex_runtime_state.py` Git blob
  `52bd1333c10cc1ef9a26618acc44e408441bcfa6`.
- Existing complete circuit
  `core/dynamics/heterogeneous_adex_circuit.py` Git blob
  `fb3f43d84ffed2abf0539391c293c72ab313eea0`.
- Original `BrainStateManager` `core/state/brain_state.py` Git blob
  `daad017e904e8d639baf3877da8beafcd471f0e2`.

The existing adaptive exact field codec, procedural topology/weight overlay
proof, original source pins, checkpoint manager, engine, biological fitting,
native CUDA/MPS kernels and their existing guards are unchanged. The
separate protected CUDA #583 remains independent. The entire current brain
model need not change to test exact storage at one checkpoint boundary.

## Exact representation and compatibility

The actual heterogeneous runtime has two dense FP32 analog fields,
`voltage_mV` and `adaptation_pA` shaped [batch, neuron]. Only these
fields are represented by a test-only new wire format. Existing AdEx
checkpoint schema has no explicit refractory-state variable; no new variable
or physical mechanism is inferred.

Bind exact ordered neuron IDs, configuration fingerprint, shape, logical
step, explicit little-endian FP32 dtype, and immutable trusted one-row
initial words from the actual original CPU initializer (not from observing
silence). Voltage baseline is the exact per-neuron resting word; initial
adaptation must be positive-zero bits. Repeated row identity uses existing
`Layout(N, fanout=1, B, page_neurons=P)`; preserve original mapping
`batch*N + neuron`. Both fields use existing `PackedField` and exact
`choose_mode` cost with independent strict smaller sparse choices, dense
fallback for ties/greater sparse cost. Sparse records are absolute FP32
words, not numeric differences; signed zeros and finite subnormals survive.
A sparse absence represents exact equality to a fixed baseline, never
activity or firing state. The fixture still caps 65,536 total positions,
rejects other dtypes/nonfinite words, and does not allocate at analytical
large sizes. Current runtime FP64 support is unchanged.

The distinct wire envelope records expected identity/configuration/step/
shape/dtype/ordered ID and baseline digests, field modes/counts/lengths,
payload digests and full framed checksum. It validates canonical metadata,
signed/absolute words, exact counts, ordered unique in-range sparse entries,
directory, nonredundant overrides, no trailing data, finite restored words,
strict requested size and coexistence reservation. Checksums establish
consistency, not authorization to replace trusted config/step identity.
The small packed coexistence reservation includes original/restored raw
fields, baseline and framed/payload copies; Python objects, allocator
scratch, serializer and backend buffers are **not** a real peak-memory
admission proof.

The optional adapter in `evaluation/compact_neuron_state_boundary.py`
wraps original validated quiescent CPU sections, replacing only the two
neuron tensors with a single uint8 wire tensor. All other fields/sections
are copied, not changed: ordered IDs/configuration/epoch, conductance,
pending E/I, arrival/post/eligibility, weights, spike history and unrelated
extension state. No compressed tensor is passed implicitly to the engine.
Unpack explicitly into fresh canonical CPU FP32 tensors before calling
unchanged `HeterogeneousAdExRuntimeState.from_sections` or full
`HeterogeneousCircuitState.from_sections` and original checkpoint manager.
Malformed/duplicate dense+packed representations refuse; no loss-tolerant
conversion, no checkpoint migration/default change. Dense original remains
the rollback representation. No SSD or live neuron paging implemented.

## Actual fabricated byte evidence, not full checkpoint/RAM

Executed 8/8 original bounded stdlib raw-word unit tests in the Dot
environment; the finalized isolated staging mirror with the exact existing
PackedField source passed 9/9 bounded stdlib tests, including the added
independent reproduction of these four exact wires in memory. This is
fabricated storage evidence: no actual circuit, empirical recording, Torch,
GPU, profiling or capacity test. Each example has 256 neurons, batch 2
(512 field positions), page 64, 8 pages. Both original analog arrays
together have 4,096 raw bytes. The immutable trusted baseline row for
both fields is 2,048 external bytes when separately stored. Each measured
wire includes directory, field records, header/framing/checksum.
Four fabricated cases have exact independent raw byte restoration and
exact readback/checksum. Counts are *unequal FP32 words*, not firing rate.

| Fabricated V/w overrides | Modes (V,w) | Payload bytes | Framed wire bytes | Wire + separate baseline bytes |
| --- | --- | ---: | ---: | ---: |
| 0,0 | sparse,sparse | 72 | 923 | 2,971 |
| 17,12 | sparse,sparse | 304 | 1,159 | 3,207 |
| 512,12 | dense,sparse | 2,180 | 3,037 | 5,085 |
| 512,512 | dense,dense | 4,096 | 4,955 | 7,003 |

Exact SHA-256 of each wire, reproducible using
`test_four_fabricated_wire_receipts_exact_reproducible`:
- 923-byte baseline:
  `f2a2be5bff089ab52a961b5b750986c32ebdc0f426f18b8733b3f6f0ebadf375`
- 1,159-byte sparse:
  `20d8325aca676a2033883ab08eb263207323cfc6520ff4ea423b440c5bd81e98`
- 3,037-byte mixed:
  `fbdb04704d63dcfd6516f8b40c634b24ef976f6eb4126e75b866bb54be85b83b`
- 4,955-byte dense:
  `f8e121d09133c1cd359c269ec25cebbccf5eac3a03bd46345563079546fb4b5c`

The wire overhead can outweigh sparse benefit, especially if baseline
is stored per checkpoint. Dense mode avoids payload inflation but framed
dense can exceed bare dense arrays. These are not full BrainStateManager
`.pt` sizes, actual learned state occupancy, or system allocator usage.
The complete live circuit still materializes and updates dense state.
No real live RAM reduction or throughput change has been demonstrated.

The analytical 65,536-neuron B=1 P=4096 example has 262,144 dense bytes
per analog field, sparse cost 8*M+68 with directory and max strict
M=32,759 before dense wins. At 16 fanout, even base FP32 graph weights alone
are 4,194,304 bytes, before indices/learning/queue state. Dynamic analog
field savings do not imply similar gains for whole-network capacity.
64 decimal GB holds only 8 billion *isolated* FP32 V/w pairs; 16 billion
such pairs alone require 128 GB, without synapses. For illustration at
degree16 and delay4, summing 29 static ordered edge bytes + 12 mutable
competitive-learning edge bytes and 56 per-neuron logical bytes gives
41E+56N = 712 B/neuron, without any overhead, parameter vectors, compiler,
allocator, traces/outputs or copies. 64 decimal GB / 712 is ~89.9M
theoretical canonical-array neurons, not a capacity promise. Actual native
10M element guard remains 3E+N+D*N = 53N under the frozen degree16/D4
condition; math cap 188,679, not an executed workload. Current bounded
native 65K/131K validation and resource gates remain unchanged.
Lossless boundary proof precedes real resident memory management,
hierarchical neuron/synapse template use, dynamic activation or 4–8-bit
quantization; each needs separate exact/specified-tolerance validation.

## Required actual independent CPU tests

Portable raw-word tests use only stdlib and the unchanged exact PackedField:

```sh
python -m unittest discover -s tests -p test_compact_neuron_state_boundary.py -v
```

Normal discoverable actual CPU tests:

```sh
python -m unittest discover -s tests -p test_compact_neuron_state_cpu_continuation.py -v
```

Both actual test methods require the pinned bridge and all 22 source blobs
before importing actual Torch, with no skip, installation, CPU fallback
from GPU or synthetic substitution. One tests actual CPU tensor adapter
signed zero/subnormal restoration and corruption/nonfinite/duplicate
representations; the other uses original small independent synthetic
13-neuron/39-edge/2-batch materialization for fixed, pair and three-factor
learning on the real reference engine. Each has five predeclared splits;
original manager disk checkpoint integrity, complete canonical state and
exact chronological voltage, adaptation, spikes, separate E/I currents,
pending rings, all plasticity and final state compared bitwise. Nonvacuity
checks firing, changed state, pending E/I and configured learning history.
For the three-factor budget, the stimulus is frozen *before* any actual
result: choose first largest initial incoming target and first unsaturated
excitatory edge; budget equals the exactly representable initial maximum.
Check actual uncapped target exceeds that cap after its first predeclared
positive reward, while capped stays within unchanged original tolerance;
otherwise the actual test fails/abstains, not retuned or skipped. Fixed and
pair retain original stimulus. Restore Torch thread count after test.
This separate actual validation was not run locally (Torch absent).
A successful portable result alone cannot authorize merge/default
adoption or assert runtime/biological validation. Continue with independent
actual small CPU results; later measure complete checkpoint sizes, actual
occupancy, encode/decode/restore costs and live allocation on separately
authorized workloads before any production change.
