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
from .sensory_budget import (
    AdaptiveSensoryProcessingController,
    BoundedSensoryQueue,
    OverflowPolicy,
    QueuePushResult,
    SensoryBudgetPolicy,
    SensoryProcessingDecision,
)
from .sensory_adaptive_dispatch import (
    ProcessingDecision,
    ScheduledSensoryCortexBatch,
    SensoryProcessingController,
    process_adaptive,
)
from .sensory_encoder_adapters import (
    AudioSensoryEncoderAdapter,
    VisionSensoryEncoderAdapter,
    register_existing_sensory_encoders,
)
from .sensory_cortex import (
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
from .hemispheric_prediction_bridge import HemisphericPredictionPublisher
from .top_down_learning import (
    TopDownLearningObservation,
    TopDownPredictionRequest,
    TopDownSensoryLearningRuntime,
)
from .sensory_stream import SensoryStreamRuntime, SensoryStreamStep
from .capture_adapters import PlatformMultimodalCaptureAdapter
from .top_down_prediction import (
    SensoryPredictionError,
    TopDownPredictionBuffer,
    TopDownSensoryPredictor,
    top_down_prediction_loss,
    TopDownSensoryPrediction,
    TopDownSensoryPredictionComparator,
)
from .top_down_prediction import (
    SensoryPredictionError,
    TopDownPredictionBuffer,
    TopDownSensoryPrediction,
    TopDownSensoryPredictionComparator,
)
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
    "AdaptiveSensoryProcessingController",
    "AudioSensoryEncoderAdapter",
    "BoundedSensoryQueue",
    "OverflowPolicy",
    "QueuePushResult",
    "SensoryBudgetPolicy",
    "SensoryProcessingDecision",
    "SensoryProcessingController",
    "ScheduledSensoryCortexBatch",
    "AlignedSensorPacket",
    "AudioEmbeddingBatch",
    "AudioPreprocessor",
    "AudioSensorEncoder",
    "SelfSupervisedAudioEncoder",
    "audio_reconstruction_loss",
    "EncodedSensorySignal",
    "EncoderDescriptor",
    "FramePreprocessor",
    "HemisphericPredictionPublisher",
    "MacOSVirtualLoopbackCapture",
    "PlatformSensorAdapter",
    "SensoryPredictionError",
    "TopDownPredictionBuffer",
    "TopDownSensoryPredictor",
    "TopDownLearningObservation",
    "TopDownPredictionRequest",
    "TopDownSensoryLearningRuntime",
    "top_down_prediction_loss",
    "TopDownSensoryPrediction",
    "TopDownSensoryPredictionComparator",
    "SensoryPredictionError",
    "TopDownSensoryPrediction",
    "TopDownPredictionBuffer",
    "TopDownSensoryPredictionComparator",
    "ProcessingDecision",
    "SensorAdapter",
    "SensorBatch",
    "SensorBatchEncoder",
    "SensorEmbeddingBatch",
    "SensorModality",
    "SensorPacket",
    "SensorStatus",
    "SensorWindow",
    "SelfSupervisedVisionEncoder",
    "SensoryStreamRuntime",
    "SensoryStreamStep",
    "PlatformMultimodalCaptureAdapter",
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
    "VisionSensoryEncoderAdapter",
    "process_adaptive",
    "register_existing_sensory_encoders",
    "VisionSensorEncoder",
    "WindowsWasapiLoopbackCapture",
    "reconstruction_loss",
]
