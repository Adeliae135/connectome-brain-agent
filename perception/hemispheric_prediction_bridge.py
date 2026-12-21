"""Bridge hemispheric cortical activity into versioned sensory predictions.

This module is an orchestration boundary: core/brain_model.py exposes the
left/right activity context, while perception owns encoder contracts and
prediction transport. It does not infer semantic content from the context.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Iterable

import torch

from .contracts import SensorModality
from .sensory_cortex import SensoryCortex
from .top_down_prediction import (
    TopDownPredictionBuffer,
    TopDownSensoryPrediction,
    TopDownSensoryPredictor,
)


class HemisphericPredictionPublisher:
    """Publish modality-specific predictions from an actual dual-cortex output.

    One publisher/runtime instance represents one independent stream. The
    current mailbox contract permits one prediction per modality and target
    timestamp, so this API intentionally accepts one cortical context vector.
    """

    def __init__(
        self,
        predictors: Mapping[SensorModality, TopDownSensoryPredictor],
        buffer: TopDownPredictionBuffer,
        *,
        source_region: str = "association_cortex",
    ) -> None:
        if not isinstance(predictors, Mapping) or not predictors:
            raise ValueError("predictors must be a non-empty modality mapping")
        if not isinstance(buffer, TopDownPredictionBuffer):
            raise TypeError("buffer must be a TopDownPredictionBuffer")
        if not source_region.strip():
            raise ValueError("source_region must be non-empty")
        normalized: dict[SensorModality, TopDownSensoryPredictor] = {}
        for modality, predictor in predictors.items():
            if not isinstance(modality, SensorModality):
                raise TypeError("predictor keys must be SensorModality values")
            if not isinstance(predictor, TopDownSensoryPredictor):
                raise TypeError("predictor values must be TopDownSensoryPredictor modules")
            normalized[modality] = predictor
        self.predictors = normalized
        self.buffer = buffer
        self.source_region = source_region
        self._sequence = 0

    def publish(
        self,
        hemispheric_context: torch.Tensor,
        sensory_cortex: SensoryCortex,
        *,
        target_timestamp_ns: int,
        generated_timestamp_ns: int,
        modalities: Iterable[SensorModality] | None = None,
    ) -> tuple[TopDownSensoryPrediction, ...]:
        """Generate predictions from [2 * hidden_dim] left/right activity."""
        if not isinstance(hemispheric_context, torch.Tensor) or hemispheric_context.ndim != 1:
            raise TypeError("hemispheric_context must be a rank-1 tensor for one stream")
        if not hemispheric_context.is_floating_point() or not torch.isfinite(hemispheric_context).all():
            raise ValueError("hemispheric_context must be finite floating point")
        if not isinstance(sensory_cortex, SensoryCortex):
            raise TypeError("sensory_cortex must be a SensoryCortex")
        selected = tuple(self.predictors) if modalities is None else tuple(modalities)
        if len(set(selected)) != len(selected):
            raise ValueError("modalities must not contain duplicates")
        unknown = set(selected) - set(self.predictors)
        if unknown:
            raise ValueError(f"no top-down predictor configured for modalities: {sorted(x.value for x in unknown)}")

        messages: list[TopDownSensoryPrediction] = []
        for modality in selected:
            descriptor = sensory_cortex.encoder_descriptor(modality)
            if descriptor is None:
                raise ValueError(f"no sensory encoder registered for {modality.value}")
            predictor = self.predictors[modality]
            if predictor.context_dim != hemispheric_context.numel():
                raise ValueError(
                    f"{modality.value} predictor expects context_dim={predictor.context_dim}, "
                    f"got {hemispheric_context.numel()}"
                )
            if predictor.embedding_dim != descriptor.output_dim:
                raise ValueError(
                    f"{modality.value} predictor embedding_dim={predictor.embedding_dim} "
                    f"does not match encoder output_dim={descriptor.output_dim}"
                )
            self._sequence += 1
            message = predictor.predict(
                hemispheric_context,
                modality=modality,
                target_timestamp_ns=target_timestamp_ns,
                generated_timestamp_ns=generated_timestamp_ns,
                source_region=self.source_region,
                encoder_id=descriptor.encoder_id,
                encoder_version=descriptor.version,
                prediction_id=f"{modality.value}:{generated_timestamp_ns}:{target_timestamp_ns}:{self._sequence}",
            )
            self.buffer.publish(message)
            messages.append(message)
        return tuple(messages)


__all__ = ["HemisphericPredictionPublisher"]
