# Timestep Convergence Evaluator

## Purpose

Compare neural simulation traces produced with multiple fixed integration
timesteps. Every run must use the same model, initial state, stimulus, neuron
ordering, and recorded time interval. Timestep resolution is the intended
experimental variable.

## API

- TimestepRun: timestep, uniform sample grid, per-neuron membrane-voltage
  traces, three caller-provided experiment fingerprints, and optional spike
  trains.
- evaluate_timestep_convergence: requires at least three distinct timestep
  runs and compares adjacent resolutions from coarse to fine.
- TimestepComparison: voltage RMSE, maximum absolute voltage error, spike-count
  mismatch, maximum paired spike-time error, and threshold result.
- TimestepConvergenceReport: all adjacent comparisons and the overall
  finite-resolution criterion.

## Comparison method

For each adjacent coarse/fine pair, the finer voltage trace is linearly
interpolated onto the coarser sample times. Voltage RMSE and maximum absolute
error are calculated over every neuron and coarse sample. When spike trains
are supplied, the evaluator checks per-neuron spike-count agreement and the
maximum absolute difference between corresponding ordered spike times.

The overall converged flag is true only when both adjacent comparisons among
the three finest resolutions pass all configured tolerances. This requires
stabilization across more than one refinement step.

## Scientific and numerical limitations

- This is a finite-resolution consistency test, not proof of asymptotic
  convergence or correctness of the differential-equation model.
- The finest run is not assumed to be ground truth; interpolation only places
  samples on a common comparison grid.
- Linear interpolation can smooth narrow action-potential peaks. Maximum error
  is reported alongside RMSE, and spike timing/counts are checked separately
  when supplied.
- Spike times are caller-provided; this module does not choose a voltage
  threshold or perform spike detection.
- Fingerprints are caller-provided identifiers. The evaluator cannot verify
  that they encode all model parameters, random streams, solver settings, or
  input waveforms.
- Different timesteps may change threshold crossings or event ordering. A
  spike-count mismatch fails the spike criterion even if voltage RMSE is low.
- Synthetic tests validate software behavior only; they are not biological
  validation. No biological-fidelity score is generated.

For stronger validation, compare against independently measured current-clamp
traces, repeat with multiple cell identities and stimulus protocols, and keep
reference data held out from parameter fitting.
