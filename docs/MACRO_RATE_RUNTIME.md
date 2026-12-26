# Macro-Scale Wilson-Cowan Rate Runtime

`core/multiscale/macro_rate_runtime.py` adds a concrete, explicitly coarse-grained
population-rate model for the Macro resolution tier and an executor adapter for
`AdaptiveMultiScaleRuntime`.

## Model

The state variables are population activity rates (Hz) and a slow adaptation
variable. Each population is marked excitatory or inhibitory. The connectivity
matrix stores non-negative connection magnitudes; presynaptic polarity supplies
the sign during recurrent input aggregation.

The model uses a Wilson-Cowan-style first-order rate relaxation:

- recurrent drive is the weighted sum of presynaptic population activity;
- inhibitory populations contribute negative recurrent drive;
- an optional adaptation term subtracts from the input drive;
- a sigmoid transfer function determines target population rate;
- activity and adaptation relax toward their targets with separate time
  constants.

Integration uses explicit Euler. The implementation requires the timestep not
to exceed either configured time constant. This is a conservative numerical
guard, not a proof of stability for every network coupling strength. Users
should still perform timestep-convergence and boundedness tests for their
specific network.

## State and resumption

`MacroRateState` stores activity, adaptation, logical step, and a
configuration fingerprint. The fingerprint includes model version, timestep,
parameters, connection magnitudes, and population polarity. A resumed run
rejects incompatible topology or dynamics configuration. A split-run test
compares resumed execution with an uninterrupted run.

`MacroRateTierExecutor` implements the existing Macro executor
contract. It accepts a `MacroRateRequest` payload, consumes an optional
`MacroRateState` supplied by the orchestration context, and returns a
`TierExecutionResult` with the final state and updated logical step.

## Scientific boundaries

This is an engineering approximation at population resolution. It does not
simulate individual action potentials, membrane voltages, dendritic
compartments, synaptic event timing, or STDP traces. The rate transfer function,
time constants, weights, and adaptation parameters must be calibrated for a
specific circuit before making biological claims. Tests use synthetic
parameters and do not constitute empirical cortical validation.

The new executor only registers for `ResolutionTier.MACRO`. No
automatic conversion from Macro rate state to existing Meso or Micro state is
provided. Such transitions still require separately justified mappings and
conformance tests.
