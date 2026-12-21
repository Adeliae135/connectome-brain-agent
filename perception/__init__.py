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
from .sensory_budget import (\n    AdaptiveSensoryProcessingController,\n    BoundedSensoryQueue,\n    OverflowPolicy,\n    QueuePushResult,\n    SensoryBudgetPolicy,\n    SensoryProcessingDecision,\n)\nfrom .sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
    SensoryCortexBatch,
    SensoryDomain,
    SensoryEncoder,
    SensoryQuality,
    SpatialReference,
    default_sensory_domain,
)
from .system_audio import MacOSVirtualLoopbackCapture, WindowsWasapiLoopbackCapture
from .temporal_prediction import (
    TemporalEmbeddingPredictor,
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
    "AdaptiveSensoryProcessingController",\n    "BoundedSensoryQueue",\n    "OverflowPolicy",\n    "QueuePushResult",\n    "SensoryBudgetPolicy",\n    "SensoryProcessingDecision",\n    "AlignedSensorPacket",
    "AudioEmbeddingBatch",
    "AudioPreprocessor",
    "AudioSensorEncoder",
    "SelfSupervisedAudioEncoder",
    "audio_reconstruction_loss",
    "EncodedSensorySignal",
    "EncoderDescriptor",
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
    "SensoryCortex",
    "SensoryCortexBatch",
    "SensoryDomain",
    "SensoryEncoder",
    "SensoryQuality",
    "SpatialReference",
    "TimestampedSensorWindowAssembler",
    "TemporalEmbeddingPredictor",
    "TemporalWindowBatch",
    "TemporalVisualPredictor",
    "build_temporal_windows",
    "default_sensory_domain",
    "persistence_baseline_mse",
    "split_session_ids",
    "temporal_prediction_loss",
    "UnavailableSensorAdapter",
    "VisionEmbeddingBatch",
    "VisionSensorEncoder",
    "WindowsWasapiLoopbackCapture",
    "reconstruction_loss",
]
