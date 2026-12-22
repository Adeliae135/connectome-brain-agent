"""Bridge hemispheric cortical activity into versioned sensory predictions.

The publisher consumes the left/right activity context from HemisphericDualCortex
and routes it to modality-specific top-down predictors. It does not infer
semantic content from the context or train the predictors.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from .contracts import SensorModality
from .sensory_cortex import SensoryCortex
from .top_down_prediction import (
    TopDownPredictionBuffer,
    TopDownSensoryPrediction,
    TopDownSensoryPredictor,
)


class HemisphericPredictionPublisher:
    """Publish encoder-versioned predictions for one independent sensory stream.

    The current prediction mailbox is keyed by modality and target timestamp.
    Therefore this API accepts exactly one stream context vector per call and
    rejects batched contexts rather than risking cross-stream collisions.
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
        if not isinstance(source_region, str) or not source_region.strip():
            raise ValueError("source_region must be a non-empty string")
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

    @staticmethod
    def _validate_timestamp(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")

    def publish(
        self,
        hemispheric_context: torch.Tensor,
        sensory_cortex: SensoryCortex,
        *,
        target_timestamp_ns: int,
        generated_timestamp_ns: int,
        modalities: Sequence[SensorModality] | None = None,
    ) -> tuple[TopDownSensoryPrediction, ...]:
        """Generate and publish predictions from one [2 * hidden_dim] context."""
        if not isinstance(hemispheric_context, torch.Tensor) or hemispheric_context.ndim != 1:
            raise TypeError("hemispheric_context must be a rank-1 tensor for one stream")
        if not hemispheric_context.is_floating_point() or not torch.isfinite(hemispheric_context).all():
            raise ValueError("hemispheric_context must be finite floating point")
        if not isinstance(sensory_cortex, SensoryCortex):
            raise TypeError("sensory_cortex must be a SensoryCortex")
        self._validate_timestamp("target_timestamp_ns", target_timestamp_ns)
        self._validate_timestamp("generated_timestamp_ns", generated_timestamp_ns)

        selected = tuple(self.predictors) if modalities is None else tuple(modalities)
        if not selected:
            raise ValueError("at least one modality must be selected")
        if any(not isinstance(item, SensorModality) for item in selected):
            raise TypeError("modalities must contain SensorModality values")
        if len(set(selected)) != len(selected):
            raise ValueError("modalities must not contain duplicates")
        unknown = set(selected) - set(self.predictors)
        if unknown:
            values = sorted(item.value for item in unknown)
            raise ValueError(f"no top-down predictor configured for modalities: {values}")

        # Validate all encoder/predictor pairs before generating or publishing
        # any messages, preventing partial mailbox updates on configuration errors.
        configured = []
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
            parameter = next(predictor.parameters(), None)
            if parameter is not None and (
                parameter.device != hemispheric_context.device
                or parameter.dtype != hemispheric_context.dtype
            ):
                raise ValueError(
                    f"{modality.value} predictor parameters must match context device and dtype"
                )
            configured.append((modality, predictor, descriptor))

        messages: list[TopDownSensoryPrediction] = []
        next_sequence = self._sequence
        for modality, predictor, descriptor in configured:
            next_sequence += 1
            messages.append(
                predictor.predict(
                    hemispheric_context,
                    modality=modality,
                    target_timestamp_ns=target_timestamp_ns,
                    generated_timestamp_ns=generated_timestamp_ns,
                    source_region=self.source_region,
                    encoder_id=descriptor.encoder_id,
                    encoder_version=descriptor.version,
                    prediction_id=(
                        f"{modality.value}:{generated_timestamp_ns}:"
                        f"{target_timestamp_ns}:{next_sequence}"
                    ),
                )
            )
        for message in messages:
            self.buffer.publish(message)
        self._sequence = next_sequence
        return tuple(messages)


__all__ = ["HemisphericPredictionPublisher"]
