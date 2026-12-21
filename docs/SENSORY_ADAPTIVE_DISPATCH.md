# Adaptive SensoryCortex dispatch

`process_adaptive` is the bridge between the modality-neutral SensoryCortex
and an external adaptive processing controller.

For each valid packet with a registered encoder, the dispatcher passes
caller-provided `prediction_error`, `novelty`, and `quality` values from
packet metadata (defaulting to 0, 0, and 1) to the controller. If the controller
defers the packet, the expensive encoder is not invoked and the packet is
returned in `deferred_packets`.

Invalid and unsupported packets bypass scheduling and are still reported by
the ordinary SensoryCortex result. Decision modality and timestamp provenance
are checked before dispatch.

This is processing-time gating after capture. It does not yet control hardware
sampling frequency, estimate prediction error, or automatically enqueue raw
data. The controller's recommended interval can be consumed by a future
capture scheduler. The caller must calibrate all score metadata to [0, 1].
