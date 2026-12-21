from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from perception.contracts import SensorBatch, SensorModality
from perception.sensory_cortex import EncodedSensorySignal, EncoderDescriptor, SensoryCortex
from perception.sensory_stream import SensoryStreamRuntime
from perception.platform_adapters import PlatformSensorAdapter


@dataclass(frozen=True)
class Decision:
    modality: SensorModality
    timestamp_ns: int
    should_process: bool
    recommended_interval_ns: int = 100


class Controller:
    def __init__(self, interval=100):
        self.interval = interval
        self.errors = []

    def evaluate(self, modality, timestamp_ns, *, prediction_error, novelty, quality):
        self.errors.append((modality, prediction_error))
        return Decision(modality, timestamp_ns, True, self.interval)


class Encoder:
    def __init__(self, modality):
        self.descriptor = EncoderDescriptor(
            modality=modality, encoder_id=f"encoder-{modality.value}",
            version="1", output_dim=2,
        )

    def encode(self, packet):
        return EncodedSensorySignal(
            modality=packet.modality, source=packet.source, sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns, encoder_id=self.descriptor.encoder_id,
            encoder_version="1", representation=torch.tensor([1.0, 0.0]),
        )


def test_platform_adapter_skips_modalities_before_their_deadlines():
    calls = []
    adapter = PlatformSensorAdapter({
        SensorModality.SCREEN: lambda: calls.append("screen") or b"screen",
        SensorModality.MICROPHONE: lambda: calls.append("mic") or b"audio",
    })
    cortex = SensoryCortex()
    cortex.register_encoder(Encoder(SensorModality.SCREEN))
    cortex.register_encoder(Encoder(SensorModality.MICROPHONE))
    clock = [0]
    runtime = SensoryStreamRuntime(adapter, cortex, Controller(), clock_ns=lambda: clock[0])

    first = runtime.step()
    assert first.requested_modalities == (SensorModality.SCREEN, SensorModality.MICROPHONE)
    assert calls == ["screen", "mic"]
    clock[0] = 50
    second = runtime.step()
    assert second.requested_modalities == ()
    assert second.captured_batch.packets == ()
    assert calls == ["screen", "mic"]
    clock[0] = 100
    third = runtime.step()
    assert third.requested_modalities == (SensorModality.SCREEN, SensorModality.MICROPHONE)
    assert calls == ["screen", "mic", "screen", "mic"]


def test_capture_deadlines_are_independent_per_modality():
    calls = []
    adapter = PlatformSensorAdapter({
        SensorModality.SCREEN: lambda: calls.append("screen") or b"screen",
        SensorModality.MICROPHONE: lambda: calls.append("mic") or b"audio",
    })
    cortex = SensoryCortex()
    cortex.register_encoder(Encoder(SensorModality.SCREEN))
    cortex.register_encoder(Encoder(SensorModality.MICROPHONE))
    clock = [0]
    runtime = SensoryStreamRuntime(adapter, cortex, Controller(), clock_ns=lambda: clock[0])
    runtime.step()
    runtime._next_capture_ns[SensorModality.SCREEN] = 200
    runtime._next_capture_ns[SensorModality.MICROPHONE] = 50
    clock[0] = 60
    result = runtime.step()
    assert result.requested_modalities == (SensorModality.MICROPHONE,)
    assert calls == ["screen", "mic", "mic"]


def test_temporal_error_is_used_on_a_later_cycle():
    class Feedback:
        def observe(self, signal):
            return SimpleNamespace(ready=True, normalized_error=0.75)

    adapter = PlatformSensorAdapter({SensorModality.SCREEN: lambda: b"screen"})
    cortex = SensoryCortex()
    cortex.register_encoder(Encoder(SensorModality.SCREEN))
    controller = Controller()
    clock = [0]
    runtime = SensoryStreamRuntime(
        adapter, cortex, controller, temporal_feedback=Feedback(), clock_ns=lambda: clock[0]
    )
    runtime.step()
    clock[0] = 100
    runtime.step()
    assert controller.errors[-1] == (SensorModality.SCREEN, 0.75)


def test_nonselective_adapter_keeps_read_all_compatibility():
    class Adapter:
        def __init__(self):
            self.calls = 0
        def read_all(self):
            self.calls += 1
            return SensorBatch((), timestamp_ns=1)

    adapter = Adapter()
    runtime = SensoryStreamRuntime(adapter, SensoryCortex(), Controller(), clock_ns=lambda: 0)
    assert runtime.step().capture_cadence_supported is False
    assert runtime.step().capture_cadence_supported is False
    assert adapter.calls == 2


def test_clock_must_be_monotonic():
    adapter = PlatformSensorAdapter({SensorModality.SCREEN: lambda: b"screen"})
    clock = [10]
    runtime = SensoryStreamRuntime(adapter, SensoryCortex(), Controller(), clock_ns=lambda: clock[0])
    runtime.step()
    clock[0] = 9
    with pytest.raises(ValueError, match="move backwards"):
        runtime.step()
