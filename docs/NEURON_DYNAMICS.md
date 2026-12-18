# Initial LIF neuron dynamics baseline

This implementation adds a vectorized, single-compartment leaky integrate-and-fire
(LIF) neuron. It is a controlled simulator baseline, not a complete neuron model
and not yet calibrated to a biological specimen.

## Units and equation

The implementation uses:
- membrane voltage and reversal/resting potential: mV
- injected current: pA
- membrane capacitance: pF
- leak conductance: nS
- time and time step: ms

For constant current during one time step:

`tau_m = C_m / g_L`

`V_inf = E_L + I / g_L`

`V(t + dt) = V_inf + (V(t) - V_inf) exp(-dt / tau_m)`

The exact passive update avoids the numerical stability restriction of forward
Euler integration for this constant-current subproblem. Threshold crossing emits
a discrete spike, resets voltage, and starts an absolute refractory interval.

## Usage

```python
import torch
from core.neuron_dynamics import LIFNeuron, LIFParameters

neuron = LIFNeuron(LIFParameters())
currents = torch.zeros(1000, 16)  # [time, neuron], pA
trace = neuron.simulate(currents, dt_ms=0.1)
```

## Limits and next calibration step

- Defaults are engineering starting values, not measurements from H01 or Allen.
- This is a point-neuron model; it has no morphology, dendritic compartments,
  synaptic conductance dynamics, adaptation currents, or cell-type heterogeneity.
- Threshold/reset events are discrete and do not provide surrogate gradients.
- No E/I identity should be inferred from this model.
- Validate against a versioned Allen Cell Types NWB sweep before describing
  parameters as empirical. Preserve stimulus, response, sampling rate, sweep
  metadata, specimen metadata, and source citation together.
