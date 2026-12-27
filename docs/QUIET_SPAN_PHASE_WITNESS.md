# Exact quiescent-span phase witness (synthetic, fixed weights only)

## Status and source scope

This is a bounded CPU synthetic correctness/refusal experiment, not a new AdEx runtime, not a learning optimization, and not a throughput result. No core module or default changed. Exact repository source reviewed at `d1aef3df15441ca47fdeb3fa12e6550e834c7604`:

| File | Git blob SHA-1 |
|---|---|
| `core/dynamics/adaptive_dynamics.py` | `fc5ca48c763301601bfe5e7469962593b2a97818` |
| `core/dynamics/heterogeneous_adex.py` | `f67ea2967343bb4ed25e7dec27a5fe2e2207b151` |
| `core/dynamics/heterogeneous_adex_circuit.py` | `fb3f43d84ffed2abf0539391c293c72ab313eea0` |
| `core/dynamics/heterogeneous_adex_runtime_state.py` | `52bd1333c10cc1ef9a26618acc44e408441bcfa6` |
| `core/connectivity/sparse_connectivity.py` | `00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6` |
| `core/plasticity/delayed_pair_stdp.py` | `ec5261594801194559354843a10d519c747d7309` |
| `core/plasticity/delayed_three_factor_stdp.py` | `563a2f8282c0aa63070a9d4de520f28c3773bc34` |
| `core/execution/prepared_heterogeneous_circuit.py` | `8445756e0846bda7d20be29759bc52af1ca4f2ed` |
| `core/execution/compiled_dynamics.py` | `d20587a3bb804570c445442f1ad84126957c7e9c` |
| `core/execution/event_driven_lif.py` | `9c52fd3cbfba8a6bb5fbfe9c6e9f8288d1a5423f` |
| `core/execution/event_driven_conductance.py` | `c0fdfdf641c552062060173bfd12af740253e2e7` |
| `core/execution/event_driven_conductance_plasticity.py` | `de969ba3ea0f79f09ebfb1d0b2c8f7fea5e5b56e` |
| `core/execution/event_driven_runtime.py` | `bb8e6b973d7e245d9459fcaae7f8705d25c157a9` |
| `core/state/runtime_state_checkpoint.py` | `93b64f07d9f5b7575477ec26acaf59207b9ab2eb` |
| `docs/AGI_ROADMAP.md` | `2ba726c57f39d0952227d389085db6a20f782f43` |

The Dot CPU had NumPy 2.3.5 but no Torch or exact local engine checkout. Only the standalone NumPy expression-order mirror was executed. NumPy operations and transcendental rounding are not proof of PyTorch, compiler or GPU equality. In-memory synthetic checkpoint roundtrip is not an actual repository checkpoint-manager test. No actual engine speed, parity, neural physiology, or energy claim.

## Existing code and obligations

- `core/dynamics/heterogeneous_adex.py` `HeterogeneousAdExNeuron._vectors` uses ordered, dtype-specific finite per-cell parameter vectors and checks positive denominators and cutoff/reset ordering. `initial_state` uses resting voltage and zero adaptation; `step` calls the shared `_integrate_adex_step`.
- `core/dynamics/adaptive_dynamics.py` `_integrate_adex_step` lines 58–116 integrates voltage and adaptation by explicit Euler substeps. Voltage derivative contains leak, bounded exponential, adaptation, external drive and synaptic current. Adaptation independently evolves with voltage and its own decay. The cutoff is tested on each candidate voltage; a crossing resets voltage, adds spike adaptation, and latches the spike within **this** outer step. Remaining substeps hold voltage at reset but still advance adaptation. There is no persistent refractory timer in this AdEx state; do not import a timer rule from LIF or assume silence means rest.
- `_integrate_conductance_step` lines 270–282 decays separate E/I conductances, adds due increments, evaluates each current against pre-step voltage, then sums. A cell with no new spikes may still receive delayed current or have nonzero conductance. The sign of zero-valued analog fields can differ.
- `simulate_heterogeneous_circuit` lines 321–360 consumes and clears current modulo-delay ring slot, integrates, projects emitted spikes using pre-update weights into separate pending E/I rings, then updates the learner. `PreparedFixedCircuit._run_tensor_chunk` retains this order and intermediate validity gates; active CSR/fused-CSR accelerates projection but does not establish a lazy no-event neuron integrator. State validation, fingerprint, logical step, every analog trace and pending ring must be preserved. `HeterogeneousCircuitState.to_sections/from_sections` and `HeterogeneousAdExRuntimeState` include neuron fields, pending and conductance state, learning fields when present and exact binding/time metadata.
- `DelayedPairSTDP._local_step_unchecked` lines 117–132 reads old arrival spikes via the delay/history ring even with no present emissions, decays arrival and post traces, evaluates local pair delta and overwrites the current history slot. `DelayedThreeFactorSTDP._zero_reward_update` lines 125–133 keeps weights but still updates eligibility and other traces; `_reward_update` lines 135–146 can change prior eligible edges without new spikes and applies a target incoming excitatory budget when enabled. Even a zero-spike interval cannot discard the history, trace decay or coupling/competition. Do not infer identity from zero reward, zero firing, or zero external current alone.
- Existing separate `ActiveEventLIF._advance_zero_current` assumes a below-threshold resting state and no input, uses elapsed passive exponential and an explicit discrete refractory timer, excludes AdEx/conductance/learning. `EventDrivenConductanceLIF` lazily advances zero-conductance passive LIF, but truncates small conductances with an explicit conditional error budget. These are useful separate model paths, not exact AdEx substitution evidence. `EventDrivenConductancePlasticity` lazily uses timestamped decays and includes active eligible edges on nonzero modulation; `materialize` computes elapsed exponentials. Do not assume exact equivalence to the delayed per-step dense learner or erase timestamps. `SparseEventQueue.pop_due` rejects overdue events; a time advance must not jump across scheduled events.

## Conservative sufficient condition

Start only with an entire small **fixed-weight** circuit/batch, not individually silent neurons while neighbors continue. Use a validated immutable graph/configuration, dtype-specific FP32 reference arithmetic, exact logical step, finite state, positive-zero external drive for **every** step of the requested span, both conductances and **all** pending ring slots canonical positive zero, and nonnegative canonical weights. Reject learning mode altogether, even zero reward. The prototype snapshots inputs and state, and requires the span to be longer than one ring period. It does not infer quiescence from firing rate or static voltage thresholds.

Let P be the validated delay ring period. Execute P genuine reference-transition witnesses in the *same synthetic FP32 model*, beginning at the requested absolute step. For each ring phase require no spikes and all state arrays bitwise equal to the starting state, excluding only logical step. Any nonstationary state/spontaneous spike or input/ring/learning refusal uses ordinary fixed-weight simulation (or routes learning to the actual regular runtime, which this synthetic proof does not implement). No partial result from a failed witness is committed. For a passing witness every ring phase repeats the same deterministic stationary transition with the same validated graph, parameters and identical drive. By induction the recorded per-phase analog/spike outputs and exact state bits repeat; advance only logical step and replay witnessed trace values. Preserve each analog output, including negative zero, rather than replacing currents with all positive zeros. The certificate applies to this exact invocation only and is invalidated by any input, graph/configuration, dtype/backend, integration or state change. No cached certificate travels across a checkpoint or backend.

This proves a sufficient numerical fixed-point condition for a **whole quiescent span** of this synthetic transition. It neither proves that general AdEx can be lazily integrated nor accelerates active cells or full learning. It does not require a biologically stationary resting potential. Exact closed-form elapsed advancement is not assumed.

## Predeclared validation and executed result

Run:
```sh
python -m scripts.quiet_span_phase_witness
```
In the read-only Dot environment the exact script was executed directly from stdin. **13/13 synthetic CPU tests passed.** All twelve stationary spans (3 heterogeneous synthetic cells, 2 batches, delay period 4, four possible initial ring phases × lengths 5/17/65) matched the complete dense NumPy trajectory and in-memory array checkpoint bitwise. There were 48 phase witness evaluations and 300 logical steps replayed rather than integrated, strictly synthetic control-flow counts, **not** an actual speed or resource measurement. A deliberately extreme 1e9 pF capacitance and zero adaptation coupling made the stationary fixture explicit; those are not biological model proposals. Additional tests covered empty graph, re-entry from a serialized synthetic checkpoint with nonzero excitatory and inhibitory input, exact subsequent output/state, no alias of copied outputs, signed zero, invalid state/shape/time, short span and every refusal gate.

Counterexamples:
- Zero external input, zero conductance/ring, and no emitted spike: at initial -55 mV, one default-parameter FP32 mirrored step changed voltage to -55.09803771972656 mV and adaptation from 0 to 0.039822738617658615 pA. A -25 mV initial state spontaneously emitted under zero external drive. A default-rest fixture -65 mV/0 adaptation happened to remain bit-identical on this NumPy FP32 path due numerical rounding; it is not a universal stationary assertion, especially across dtype, parameters or backend.
- Nonzero adaptation/conductance, queued future arrival/current and noncanonical signed-zero drive, conductance, ring and weights all force refusal. A queued event in a later phase and a later external pulse require real evaluation even if the current step is silent.
- Repeating 100 FP32 decays (0.7 initial, 0.2 ms step, 5 ms time constant) gave 0.01282102894037962, whereas one elapsed exponential multiplication gave 0.012820946983993053, 88 positive-float ULPs apart. These are NumPy arithmetic examples, not a measured error for a particular existing LIF/AdEx/backend path.
- Illustrative FP32 expression-order learning scalars: no event leaves arrival trace 0.75→0.74253738, post 0.5→0.49502492 and eligibility 0.25→0.24990001. Nonzero reward increases a 0.5 weight to 0.74989998 even without a new spike; an old history spike can still add an arrival and produce a nonzero pair delta. These are algebraic control examples, not actual STDP-engine execution.

The source order is mirrored only with NumPy operations. Witness and fallback execute independently over the same synthetic transition; exact outputs come from that deterministic transition, not independent empirical replication. Full recording, validation, phase witnesses, copying and fallback work all have costs; no runtime or memory improvement is asserted.

## Smallest next actual-engine gate

On an exact checked-out, CPU Torch-enabled fixed-weight reference only, repeat the same witness with genuine `simulate_heterogeneous_circuit`, exact source/config/backend binding and full `HeterogeneousCircuitState` section comparison at every ring phase. Compare bitwise voltage/adaptation/E-I currents/spikes, pending rings, all intermediate validity outcomes, logical step, checkpoint manager roundtrip and active-input re-entry against independent uninterrupted reference. Verify default and altered parameters, FP32/FP64 separately, all ring phases and signed-zero edge cases before any opt-in engine patch. Record the rate and duration of certified windows on realistic workloads and compare actual end-to-end memory/latency (including admission/witness costs); not before.

Subsequent per-neuron optimization would need a backend-specific exact stationary-state or exact transition proof, all previously scheduled and newly delivered events and changing external drive as wake conditions, plus correct projection, history, traces, learning and competition for the remaining active network. A phase of globally quiet fixed weights is not evidence for safe skipping of an individual silent neuron in an active circuit. Do not collapse decays or truncate nonzero state without a separately explicit tolerance contract and qualification.
