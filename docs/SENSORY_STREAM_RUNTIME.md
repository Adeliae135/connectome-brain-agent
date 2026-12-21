# Sensory stream runtime

`SensoryStreamRuntime` is a synchronous orchestration layer over the existing
sensor adapter, bounded sensory queue, adaptive dispatch controller, and
`SensoryCortex`.

## One processing cycle

1. Call `SensorAdapter.read_all()` once.
2. Optionally attach caller-computed `prediction_error`, `novelty`, and
   `quality` scores through a score provider.
3. Enqueue packets using an explicit bounded overflow policy.
4. Drain the queue and call adaptive SensoryCortex dispatch.
5. Return encoded signals, deferred packets, invalid/unsupported observations,
   queue depth, and cumulative drop/reject counters.

Deferred observations are reported but not retried with stale timestamps.
The next capture cycle supplies a fresh observation for the controller to
consider. Invalid and unsupported packets retain the existing explicit status
semantics.

## Boundaries

- `step()` is synchronous; it does not create threads or background tasks.
- The caller controls the capture cadence by deciding when to call `step()`.
- The current runtime gates encoding after capture. It does not yet adjust
  camera, screen, or microphone hardware sampling rates.
- Prediction error and novelty are only as meaningful as the caller-supplied
  score provider. Automatic temporal-predictor feedback is a later integration.
- Visual/audio semantic fusion and event-memory persistence are not performed
  here. Those require a calibrated shared embedding space and temporal
  alignment policy rather than assuming modality embeddings are interchangeable.
