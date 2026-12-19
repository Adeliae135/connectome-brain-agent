"""Perception input contracts and sensor adapters."""

from .adapters import UnavailableSensorAdapter
from .alignment import AlignedSensorPacket, SensorWindow, TimestampedSensorWindowAssembler
from .contracts import SensorAdapter, SensorBatch, SensorModality, SensorPacket, SensorStatus
from .encoding import SensorBatchEncoder, SensorEmbeddingBatch
from .platform_adapters import PlatformSensorAdapter
from .system_audio import MacOSVirtualLoopbackCapture, WindowsWasapiLoopbackCapture
from .temporal_prediction import (\n    TemporalWindowBatch,\n    TemporalVisualPredictor,\n    build_temporal_windows,\n    persistence_baseline_mse,\n    split_session_ids,\n    temporal_prediction_loss,\n)\nfrom .vision import (
    FramePreprocessor,
    SelfSupervisedVisionEncoder,
    VisionEmbeddingBatch,
    VisionSensorEncoder,
    reconstruction_loss,
)

__all__ = [
    "AlignedSensorPacket",
    "FramePreprocessor",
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
    "SelfSupervisedVisionEncoder",
    "TimestampedSensorWindowAssembler",\n    "TemporalWindowBatch",\n    "TemporalVisualPredictor",\n    "build_temporal_windows",\n    "persistence_baseline_mse",\n    "split_session_ids",\n    "temporal_prediction_loss",
    "UnavailableSensorAdapter",
    "VisionEmbeddingBatch",
    "VisionSensorEncoder",
    "WindowsWasapiLoopbackCapture",
    "reconstruction_loss",
]
