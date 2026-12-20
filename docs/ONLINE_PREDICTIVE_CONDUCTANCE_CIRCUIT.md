# Online Predictive Conductance Circuit

## Scope

This increment connects three existing components into one sensory-driven neural path:

1. A local online temporal predictor estimates each input feature from its previous value and a smoothed first-difference term.
2. PredictiveSparseRuntime routes only features whose normalized prediction error exceeds the configured threshold, while forcing each batch's first observation through as a warm-up.
3. ActiveEventProjector maps selected input-feature events over an explicit sparse connectivity graph into EventDrivenConductanceLIF. EventDrivenConductancePlasticity updates the input-to-neuron synapses using local pre/post events and an explicit caller-provided third factor.

This provides an end-to-end path from observed input to sparse neural activation and event-local synaptic adaptation.

## Predictor

For feature vector x(t):

- predicted(t) = x(t-1) + velocity(t-1)
- velocity(t) = velocity(t-1) + alpha * ((x(t)-x(t-1)) - velocity(t-1))
- uncertainty(t) = decay * uncertainty(t-1) + (1-decay) * abs(x(t)-predicted(t))

The first observation for each batch is treated as warm-up and all its features are routed. Thereafter, the predictor and uncertainty estimate adapt online. This is a lightweight first-order baseline, not a trained deep predictive model or a validated model of cortical predictive coding.

## Circuit API

- Construct `PredictiveConductanceCircuit(connectivity, ...)`.
- Create state with `initial_state(batch_size)`.
- Call `step(actual_features, state, step_index, dt_ms, salience, mandatory_mask, modulator)`.
- Save with `state.to_sections()` and restore with `circuit.restore_state(sections)`.

The connectivity graph's presynaptic dimension must equal the input feature count. Its postsynaptic dimension defines the LIF population size. Graph polarity is fixed; plasticity updates conductance magnitudes only.

## Causality and current limits

- Selected sensory events are delivered to the conductance LIF population in the same logical step. Explicit axonal delay is not modeled by this adapter.
- This first integrated adapter does not yet re-project output spikes through recurrent edges. It is a sparse sensory-afferent circuit with event-local input-to-population plasticity, not a complete recurrent brain network.
- The third-factor/modulator is caller-supplied. It is not inferred to be dopamine, reward, or a biological neuromodulator.
- The predictor is first-order and feature-local; it has no learned cross-feature dynamics, hierarchy, latent world model, or multimodal binding.
- First-observation warm-up intentionally bypasses sparsity to initialize a reliable baseline.
- The router still scores dense feature tensors. End-to-end savings depend on the avoided downstream circuit work exceeding prediction, residual scoring, event extraction, and memory traffic.
- No CUDA/MPS speedup or biological fidelity claim is made.

## Validation

Tests cover online trend prediction, uncertainty tracking, checkpoint continuity, predictable-input suppression, surprise-triggered routing, sparse projection into conductance LIF, event-local plasticity, circuit checkpoint split-run equivalence, and configuration/step validation.

Next validation should compare dense and predictive-gated execution at matched task quality, quantify missed salient events, and measure end-to-end latency, memory traffic, and energy across CPU, CUDA, and Apple Silicon.
