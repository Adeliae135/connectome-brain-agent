# Timestamped Multimodal Window Assembly

## Purpose

Sensor adapters already preserve wall-clock timestamps, source identifiers,
sequence numbers, and optional process-local monotonic timestamps. This module
adds a deterministic alignment boundary before learned encoders or recurrent
multimodal integration consume observations.

## Clock domains

- `SensorPacket.timestamp_ns` is Unix wall-clock nanoseconds and is the only
  timestamp used for cross-source alignment.
- `SensorPacket.monotonic_ns` is local-process latency instrumentation. It
  must not be compared across processes or machines.
- `clock_offsets_ns` applies a configured per-source correction:
  `aligned_time = timestamp_ns + offset_ns`. The offset must come from an
  explicit calibration procedure; the assembler does not estimate clock drift.
- Corrected timestamps below zero are rejected.

## Window semantics

`TimestampedSensorWindowAssembler` accepts timestamped `SensorBatch` objects
and emits a `SensorWindow` for the inclusive interval
`[end - window_duration, end]`.

- Out-of-order packets are accepted within `max_lateness_ns` of the greatest
  corrected timestamp observed so far.
- Duplicate identity is `(modality, source, sequence)`.
- Packets are sorted by corrected timestamp, source, then sequence.
- Future packets remain buffered for a later window.
- Packets older than the requested window are discarded and counted as stale.
- Invalid/permission-denied packets remain visible for diagnostics, but do not
  satisfy a required modality.
- Missing modalities are explicit; no zero tensor or synthetic observation is
  created.

## Scope and limitations

This is a deterministic packet-windowing primitive, not a learned temporal
binding mechanism. It does not resample audio, interpolate video frames,
estimate clock drift, infer semantic synchrony, or guarantee that two events
were causally related. A later encoder/fusion stage must decide how to consume
multiple samples per modality and how to handle incomplete windows.

## Example

```python
from perception import SensorBatch, SensorModality
from perception.alignment import TimestampedSensorWindowAssembler

assembler = TimestampedSensorWindowAssembler(
    window_duration_ns=250_000_000,
    max_lateness_ns=50_000_000,
    clock_offsets_ns={"camera-0": 2_000_000},
    required_modalities=(SensorModality.SCREEN, SensorModality.SYSTEM_AUDIO),
)
assembler.ingest(sensor_adapter.read_all())
window = assembler.build_window(end_timestamp_ns=target_unix_time_ns)
if not window.missing_modalities:
    # Pass the real packets to a trained modality encoder/fusion stage.
    ...
```
