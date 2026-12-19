"""Perception input contracts and sensor adapters."""

from .adapters import UnavailableSensorAdapter
from .contracts import SensorAdapter, SensorBatch, SensorModality, SensorPacket, SensorStatus
from .encoding import SensorBatchEncoder, SensorEmbeddingBatch
from .platform_adapters import PlatformSensorAdapter
from .system_audio import MacOSVirtualLoopbackCapture, WindowsWasapiLoopbackCapture

__all__ = [
    "MacOSVirtualLoopbackCapture",
    "PlatformSensorAdapter",
    "WindowsWasapiLoopbackCapture",
    "SensorAdapter",
    "SensorBatchEncoder",
    "SensorEmbeddingBatch",
    "SensorBatch",
    "SensorModality",
    "SensorPacket",
    "SensorStatus",
    "UnavailableSensorAdapter",
]
