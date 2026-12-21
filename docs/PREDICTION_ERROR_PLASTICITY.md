# Prediction-error modulation of three-factor plasticity

PredictionErrorPlasticityBridge connects a normalized prediction-error signal
to the existing ThreeFactorSTDP eligibility rule.

The bridge computes:

    effective_modulator = task_modulator * (1 + error_gain * prediction_error * precision)

The task-provided signed modulator controls potentiation/depression direction.
Prediction error and precision only scale the magnitude of the update. At zero
prediction error the bridge exactly preserves the original task modulator.

## Scientific boundaries

- Raw sensory prediction error is not reward-prediction error.
- The bridge does not infer a dopamine signal, reward value, or update direction.
- The signed task signal remains an explicit input from the task/circuit.
- Error and precision must be normalized to [0, 1] and calibrated for the
  relevant representation and task.
- This bridge wraps the reference ThreeFactorSTDP rule; it does not yet
  automatically connect every recurrent population or event-driven circuit.
