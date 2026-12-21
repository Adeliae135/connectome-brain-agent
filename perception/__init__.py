"""Perception input contracts and sensor adapters."""

from .adapters import UnavailableSensorAdapter
from .audio import (
    AudioEmbeddingBatch,
    AudioPreprocessor,
    AudioSensorEncoder,
    SelfSupervisedAudioEncoder,
    audio_reconstruction_loss,
)
from .alignment import AlignedSensorPacket, SensorWindow, TimestampedSensorWindowAssembler
from .contracts import SensorAdapter, SensorBatch, SensorModality, SensorPacket, SensorStatus
from .encoding import SensorBatchEncoder, SensorEmbeddingBatch
from .platform_adapters import PlatformSensorAdapter
from .system_audio import MacOSVirtualLoopbackCapture, WindowsWasapiLoopbackCapture
from .temporal_prediction import (
    TemporalWindowBatch,
    TemporalVisualPredictor,
    build_temporal_windows,
    persistence_baseline_mse,
    split_session_ids,
    temporal_prediction_loss,
)
from .vision import (
    FramePreprocessor,
    SelfSupervisedVisionEncoder,
    VisionEmbeddingBatch,
    VisionSensorEncoder,
    reconstruction_loss,
)

__all__ = [
    "AlignedSensorPacket",
    "AudioEmbeddingBatch",
    "AudioPreprocessor",
    "AudioSensorEncoder",
    "SelfSupervisedAudioEncoder",
    "audio_reconstruction_loss",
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
    "TimestampedSensorWindowAssembler",
    "TemporalWindowBatch",
    "TemporalVisualPredictor",
    "build_temporal_windows",
    "persistence_baseline_mse",
    "split_session_ids",
    "temporal_prediction_loss",
    "UnavailableSensorAdapter",
    "VisionEmbeddingBatch",
    "VisionSensorEncoder",
    "WindowsWasapiLoopbackCapture",
    "reconstruction_loss",
]
