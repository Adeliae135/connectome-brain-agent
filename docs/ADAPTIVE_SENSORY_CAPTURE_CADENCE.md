# Adaptive sensory capture cadence

The sensory stream runtime schedules hardware capture independently for each
configured modality. It uses a monotonic clock and each processing decision's
recommended interval to set the next capture deadline.

The first call captures all configured modalities. Later calls use selective
adapter capture and invoke only modalities whose own deadlines have elapsed.
PlatformSensorAdapter exposes configured modalities so absent devices are not
polled repeatedly.

Online temporal prediction feedback is evaluated after encoding. Its normalized
embedding prediction error is attached to a later observation of the same
modality and can shorten that modality's future capture interval. It never
retroactively controls capture of the observation that generated the error.

Adapters without selective read_modalities retain the read_all fallback. They
remain compatible but cannot reduce hardware capture work.

Capture deadlines use monotonic time; packet timestamps remain wall-clock
timestamps. This is synchronous orchestration, not a threaded real-time capture
engine. Prediction error is not semantic novelty and requires calibration for
the exact encoder and predictor versions.
