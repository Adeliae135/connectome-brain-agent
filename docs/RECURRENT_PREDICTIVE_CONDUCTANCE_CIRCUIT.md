# Recurrent Predictive Conductance Circuit

## Scope

This increment extends the predictive sensory-afferent circuit with a distinct
recurrent connectivity graph. The recurrent graph must be square and match the
postsynaptic population size of the sensory graph.

At each logical step:

1. Predict the sensory feature vector and route prediction-error-selected input
   features through the sensory graph.
2. Pop recurrent event batches scheduled for the current logical step.
3. Integrate sensory and due recurrent conductance events in one conductance-LIF
   update.
4. Update sensory-afferent STDP using routed sensory pre-events and actual output
   spikes.
5. Update recurrent STDP using the recurrent presynaptic spikes associated with
   events delivered now and the actual output spikes.
6. Project current output spikes through the recurrent graph and schedule the
   resulting conductance events for a future step.

The minimum recurrent delay is one integer step. A spike emitted at step t
cannot affect the population in the same step; with delay d, its events are
delivered at t + d.

## API

- Construct RecurrentPredictiveConductanceCircuit(sensory_connectivity,
  recurrent_connectivity, recurrent_delay_steps=1, ...).
- Create state with initial_state(batch_size).
- Advance with step(actual_features, state, step_index, dt_ms, ...).
- Save with state.to_sections() and restore with restore_state(sections).

The recurrent graph has its own plasticity state and weight bounds. Excitatory /
inhibitory polarity remains fixed topology metadata; STDP changes conductance
magnitudes only. Sensory and recurrent third-factor signals are caller-supplied
independently and are not assumed to represent dopamine or reward.

## Queue and checkpoint guarantees

Pending recurrent batches store the projected sparse conductance payload and
the presynaptic spike indices that generated it. Checkpoints preserve delivery
steps, event tensors, pre-spike provenance, queue pop position, recurrent
plasticity traces/eligibility/weights, and the sensory circuit state. Restore
validates population dimensions, device/dtype conversion, and logical-step
consistency. The queue uses deterministic delivery-step ordering.

## Limitations

- Delays are fixed positive integer multiples of dt_ms, not continuous axonal
  conduction times or distributed delay kernels.
- The conductance LIF integrator remains fixed-step for active neurons; this is
  not an exact continuous-time event solver.
- The recurrent graph is explicitly supplied; no anatomical inference or
  connectome reconstruction is performed.
- Recurrent STDP uses delivered presynaptic spike provenance and actual
  postsynaptic spikes. Its third factor remains externally supplied.
- The sensory predictor and router still score dense input feature tensors.
  End-to-end efficiency depends on downstream work avoided outweighing routing,
  queue, and sparse-gather overhead.
- No CUDA/MPS speedup, biological fidelity, or consciousness claim is made.

## Validation

Tests cover delayed propagation, the absence of same-step feedback, multi-step
delays, deterministic delivery, recurrent STDP event provenance, topology
validation, and checkpoint split-run equivalence with pending events. Runtime
performance and task-quality tradeoffs still require measured workloads.
