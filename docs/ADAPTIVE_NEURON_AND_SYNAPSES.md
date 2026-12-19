# Adaptive neuron and conductance synapse baselines

This module adds two explicit engineering baselines alongside the existing LIF
implementation. Neither is fitted to a biological specimen yet.

## Adaptive exponential integrate-and-fire (AdEx)

```text
C dV/dt = -gL(V-EL) + gL*DeltaT*exp((V-VT)/DeltaT) - w + I + Isyn
tau_w dw/dt = a(V-EL) - w
```

Units are pF, mV, nS, pA, and ms. Each outer time step uses configurable
explicit-Euler substeps. The exponential argument is bounded to avoid numerical
overflow. Crossing the configured spike cutoff emits a discrete spike, resets
voltage, and increments adaptation by b. Spike events are not differentiable.
The default values are placeholders, not estimates for a particular cell type.

## Conductance-based synapses

Excitatory and inhibitory conductances decay exponentially and receive
non-negative event increments in nS:

```text
g(t+dt) = g(t) exp(-dt/tau) + event
I_syn = g_exc (E_exc - V) + g_inh (E_inh - V)
```

Because nS*mV=pA, synaptic currents are returned in pA. Conductance state is
explicit and caller-owned, so independent streams do not share hidden state.
This first-order model does not yet include receptor subunit kinetics, axonal
delays, stochastic vesicle release, short-term plasticity, or STDP.

## Validation and next steps

Tests cover resting stability, spike/reset/adaptation, batched operation,
conductance polarity/decay, state isolation, and invalid inputs. These tests
validate implementation behavior, not biological fidelity.

Next empirical milestone: acquire a permitted Allen Cell Types NWB specimen,
retain source hashes and sweep metadata, fit parameters on training sweeps,
select hyperparameters on validation sweeps, and report final metrics on held-out
sweeps. Add a separate specimen-held-out evaluation before claiming
generalization across cells. Keep the existing LIF model as a baseline.
