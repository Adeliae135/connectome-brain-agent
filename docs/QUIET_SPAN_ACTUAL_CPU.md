# Actual CPU fixed-weight quiet-span phase witness: qualification protocol

## Scope and evidence status

This is an independent, bounded **actual PyTorch reference-engine
correctness test**, intended to establish or reject whether the earlier
synthetic stationary span is valid on the actual ordered AdEx circuit.
It is **not** an adopted runtime, per-neuron event skipping, learning
optimization, biological calibration, throughput/energy benchmark, or
proof for CUDA/MPS/compiled backends.

Original synthetic witness commit:
`6e0c36c78bb34c4c9a67be8a32ecb4f419efe83a`.
Original synthetic script blob:
`100f01353b46c3f7e2315d08af04823fc87e34ee`.
That NumPy result is not reused as actual Torch evidence.

The actual reference and checkpoint sources were fetched and checked
at exact #547 main `db4d135bd84abddfa68185472618a34664239cf5`.
All 21 relevant raw source blobs (including core compatibility
aliases) are pinned in the separate actual helper script. Every
pin has an existing explicit `-text` attribute; no `.gitattributes`,
core, engine, checkpoint or default change is proposed.

**Local verification:** both proposed Python files compile; all 21
raw source blobs match exact fetched bytes; eight actual test
methods exist in the test class. The Dot CPU had no Torch installation.
No actual simulation or dynamic test discovery was executed locally;
there is no fake NumPy substitute. The actual Torch test has no
missing-Torch skip or synthetic fallback. A normal exact-source
CPU CI run must pass before reporting actual correctness.

## Source contract and conservative admission

The full reference `simulate_heterogeneous_circuit` executes
phase `logical_step % max_delay`, consumes/zeros the pending ring
slot, computes E/I conductance decay and current against pre-step
voltage, integrates the actual heterogeneous AdEx Euler step,
projects emitted spikes into future delay slots, and validates the
full final state. Each learning step would also update traces and
weights as configured; this proof rejects all learning and modulation.

Admission is bounded to ordinary fixed-weight explicit CPU Torch,
FP32 or FP64, <=64 neurons, <=256 edges, <=4 batches, <=16 phases
and substeps, <=256 input steps, finite bounded time/shape. It
requires actual ordinary contiguous tensor/config types, no
autograd, deterministic strict single-threaded CPU mode, no
autocast/inference mode or uncertain layout, positive-zero
external drive **for the entire requested span**, canonical
positive-zero stored E/I conductances and every pending ring slot,
nonnegative canonical graph weights (negative zero refused).
No gate for per-neuron silence or partial activity. Learning
configuration/state and any modulator are refused.

Inputs, actual graph raw tensor bytes and full original state
sections are copied to a local controlled, synchronous invocation.
The gate checks the actual validated configuration fingerprint,
ordered graph bit patterns, logical step and all source pins.
No mutable caller tensor becomes a cache authority. It explicitly
does not support concurrent/reentrant mutation or arbitrary
monkeypatched/alternate runtime implementations. It verifies the
actual original config, graph, drive and full input state are
unchanged after witness evaluations and before returning a result.

## Actual witness, oracle and restore

For P=validated delay period, execute P genuine one-step calls to the
unchanged actual Torch reference with the local snapshot. At **each**
ring phase require no emitted spikes, finite complete trace output,
normal actual validation and whole state section bitwise identity
to the origin except the two known matching logical-step fields.
Do not compare floats numerically: compare tensor dtype, shape,
device/layout and raw bytes, preserving signed zeros. All state
fields and ordered neuron IDs/config metadata remain exact. Any
drift, spontaneous firing, queued event, nonzero or noncanonical
input, learning or uncertain execution refuses the proposed span.
No partial result from failed admission or witness is committed.

For a passing case the same deterministic actual CPU reference
transition from the same entire state with the same input repeats
each ring phase. Repeat the witnessed complete analog/spike
outputs, including observed signed zero, through the requested
span. Reconstruct a fresh validated actual `from_sections` state
with just the logical step advanced; no persisted certificate.
The result is compared to a separate **uninterrupted per-step
actual reference trajectory**, not to a replay generated from the
same witnesses. This reference still uses the repository's explicit
edge projection; it is the full chronological dense-step oracle,
not an independent neuron implementation or a dense adjacency
matrix. No equivalence is claimed outside this controlled test.

Expected correctness gates (not yet observed locally):

1. FP32 and FP64 separately, three heterogeneous neurons, two
   batches, four graph delays, all four actual starting ring phases,
   lengths 5/17/65. Origins come from a genuine reference prefix.
   Every complete trace and final state must match the uninterrupted
   actual reference bitwise, including signed-zero E/I current
   outputs and no aliases. Require 12 certified spans per dtype
   (24 total), 48 actual witness-step calls and 300 logical steps
   replayed per dtype **only as control-flow counts, never speed**.
2. All four ring phases each dtype, 31-step witness span followed
   by actual repository `BrainStateManager` save/verify/load and
   canonical `HeterogeneousCircuitState.from_sections`. Active
   E and I pulses resume for 12 actual steps. Full prefix + quiet +
   active trace and final state must match independent uninterrupted
   actual reference; require nonzero spikes, E current and I
   current in all eight re-entry cases. No synthetic in-memory
   checkpoint substituted.
3. Default parameters, both dtypes: observe whether actual rest
   state is stationary, without assuming a pass or universal
   stationary rule. Independent actual phase evaluation confirms
   any refusal. The guaranteed fixture intentionally uses extreme
   capacitance (FP32 1e9 pF; FP64 1e20 pF) and zero adaptation
   coupling only to construct a numerical fixed-point test; not a
   realistic scaling result or biological parameter proposal.
4. Silent-but-drifting state at -55 mV, zero-drive spontaneous
   spike at +5 mV, actual future input pulse and future queued
   E/I arrival, nonzero stored conductance, signed-zero refusal,
   short span, empty graph, noncontiguous/uncertain execution,
   stale binding and invalid input/time/state all exercised.
5. Actual pair/three-factor learning refusal even with zero reward
   and no emitted spikes; independent real learning control must
   exhibit old arrival-trace decay and three-factor eligibility
   decay while weights remain unchanged. Do not infer learning
   identity from zero current, zero emissions or zero modulator.

Run only in the exact source-pinned checkout with legitimate
CPU Torch installed:

```sh
python -m unittest discover -s tests -p test_quiet_span_actual_cpu.py -v
```

The ordinary cross-platform repository test discovery can run the
same mandatory eight tests. Do not publish a performance claim or
production promotion from a passing fixture: the stationary
condition is very restrictive, full trace replay, validation and
admission have costs, and frequency/durations in representative
workloads remain unmeasured. Any actual latency claim needs an
independent same-workload, full boundary benchmark after correctness
and workload opportunity measurement. No paid/new hardware required
for this correctness gate.
