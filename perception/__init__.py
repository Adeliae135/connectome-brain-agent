"""Perception input contracts and sensor adapters."""

from .adapters import UnavailableSensorAdapter
from .alignment import AlignedSensorPacket, SensorWindow, TimestampedSensorWindowAssembler
from .contracts import SensorAdapter, SensorBatch, SensorModality, SensorPacket, SensorStatus
from .encoding import SensorBatchEncoder, SensorEmbeddingBatch
from .platform_adapters import PlatformSensorAdapter
from .system_audio import MacOSVirtualLoopbackCapture, WindowsWasapiLoopbackCapture

__all__ = [
    "AlignedSensorPacket",
    "MacOSVirtualLoopbackCapture",
    "PlatformSensorAdapter",
    "SensorAdapter",
    "SensorBatch",
    "SensorBatchEncoder",
    "SensorEmbeddingBatch",
    "SensorModality",
    "SensorPacket",
    "SensorStatus",
    "SensorWindow",
    "TimestampedSensorWindowAssembler",
    "UnavailableSensorAdapter",
    "WindowsWasapiLoopbackCapture",
]
