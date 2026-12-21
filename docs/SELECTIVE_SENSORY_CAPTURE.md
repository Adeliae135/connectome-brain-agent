# Selective sensory capture

`PlatformSensorAdapter.read_modalities(...)` captures only the requested
modalities. This lets an upstream cadence controller avoid invoking expensive
camera, microphone, screen, or loopback capture callbacks when their next
sampling deadline has not arrived.

`read_all()` remains backward-compatible and delegates to
`read_modalities(tuple(SensorModality))`.

Sequence counters advance only for requested modalities. Unconfigured
requested modalities still produce explicit `UNAVAILABLE` packets; modalities
that were not requested are omitted, not misreported as unavailable.

This is the hardware-facing primitive for future adaptive capture cadence. The
current adaptive processing controller still operates after capture, and no
capture cadence is changed automatically by this adapter alone.
