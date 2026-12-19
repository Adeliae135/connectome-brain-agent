# Eligibility traces and three-factor STDP

## Scope

This module adds an explicit local-learning path without replacing the existing
pair-based STDP rule or integrating reward generation into the neural runtime.
The caller supplies a scalar or per-batch modulatory signal. Positive values
potentiate eligible synapses; negative values depress them.

This is an engineering model inspired by three-factor plasticity, not a claim
that a scalar reward signal is a complete model of dopamine or biological
neuromodulation.

## Update order

For each timestep:

1. Decay pre- and post-synaptic traces.
2. Compute a local pair-STDP eligibility increment using prior traces and
   current spikes. Simultaneous pre/post events use prior traces only.
3. Decay the existing eligibility state and add the local increment.
4. Apply the caller-supplied third factor to eligibility to update weights.
5. Add current spikes to pre/post traces and advance the logical step.

The conceptual update is:

```
e_ij(t) = exp(-dt/tau_e) * e_ij(t-1) + local_pair_update_ij(t)
delta_w_ij(t) = learning_rate * modulator(t) * e_ij(t)
w_ij(t+1) = clip(w_ij(t) + delta_w_ij(t), w_min, w_max)
```

The modulator is not inferred by this module. A future reward-prediction-error
component must define its baseline, sign, scale, delay, and causal source.

## Tensor contract

- Pre spikes: bool `[batch, n_pre]`.
- Post spikes: bool `[batch, n_post]`.
- Edge endpoints: int64 `[edge]`.
- Pre trace: float `[batch, n_pre]`.
- Post trace: float `[batch, n_post]`.
- Eligibility and weights: float `[batch, edge]`.
- Modulator: finite scalar or float `[batch]`.
- Batch lanes are independent; topology is shared.

## State and portability

`ThreeFactorSTDPState` exports traces, eligibility, weights, logical step, and
configuration fingerprint through `to_sections()`. `from_sections()` checks
the expected fingerprint and restores tensors to a selected device/dtype.
This state can be passed to the generic runtime checkpoint envelope. Exact
continuation is tested by comparing uninterrupted and interrupted runs.

## Current limitations

- No reward prediction error or dopamine dynamics are computed here.
- The local eligibility increment is pair-based STDP; it is not a full model of
  dendritic, triplet, or cell-type-specific plasticity.
- No recurrent population integration is included in this first increment.
- No task benchmark yet demonstrates delayed-reward learning or transfer.
- No biological equivalence or cognitive capability is claimed.

## Validation

Tests cover event ordering, positive/negative modulation, eligibility decay,
batch isolation, weight bounds, configuration compatibility, checkpoint
round-trip, and interrupted/resumed equivalence. The next experiment should
supply a controlled delayed reward and compare fixed weights, pair-STDP,
three-factor STDP, and a matched backpropagation baseline.
