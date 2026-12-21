"""Online learning loop for higher-cortex-to-sensory predictions.

The caller publishes a prediction from a higher-cortical context before its
target observation. When the matching encoded observation arrives, this
runtime trains the predictor on that exact context/target pair and exposes the
measured prediction error as an explicit, non-negative plasticity salience
signal. It does not infer reward, dopamine, or a signed teaching signal.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Mapping

import torch

from .contracts import SensorModality
from .sensory_cortex import EncodedSensorySignal
from .top_down_prediction import (
    SensoryPredictionError,
    TopDownPredictionBuffer,
    TopDownSensoryPrediction,
    TopDownSensoryPredictor,
    top_down_prediction_loss,
)


@dataclass(frozen=True, slots=True)
class TopDownLearningObservation:
    """Result of matching and training one prediction against one observation."""

    prediction_error: SensoryPredictionError
    training_loss: float
    optimizer_step: int
    plasticity_modulator: float

    def __post_init__(self) -> None:
        if not torch.isfinite(torch.tensor(self.training_loss)).item():
            raise ValueError("training_loss must be finite")
        if self.optimizer_step < 1:
            raise ValueError("optimizer_step must be positive")
        if (not torch.isfinite(torch.tensor(self.plasticity_modulator)).item()
                or self.plasticity_modulator < 0.0):
            raise ValueError("plasticity_modulator must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class TopDownPredictionRequest:
    """Metadata for predicting one future sensory observation from a cortical batch row."""

    batch_index: int
    modality: SensorModality
    target_timestamp_ns: int
    generated_timestamp_ns: int
    encoder_id: str
    encoder_version: str
    prediction_id: str
    source_region: str = "association_cortex"
    target_source: str | None = None
    target_sequence: int | None = None


@dataclass
class _PredictorBinding:
    modality: SensorModality
    encoder_id: str
    encoder_version: str
    predictor: TopDownSensoryPredictor
    optimizer: torch.optim.Optimizer
    context_dim: int
    embedding_dim: int
    optimizer_steps: int = 0

    @property
    def key(self) -> tuple[SensorModality, str, str]:
        return self.modality, self.encoder_id, self.encoder_version


@dataclass(frozen=True)
class _PendingContext:
    binding_key: tuple[SensorModality, str, str]
    modality: SensorModality
    target_timestamp_ns: int
    target_source: str | None
    target_sequence: int | None
    context: torch.Tensor


class TopDownSensoryLearningRuntime:
    """Pair cortical contexts with future sensory observations and learn online.

    One predictor is registered per (modality, encoder ID, encoder version).
    Predictions are timestamped and pass through the same bounded mailbox used
    by the sensory stream. The original context is retained only while its
    prediction is pending; stale and overflowed contexts are discarded too.

    The positive plasticity_modulator in each observation is the
    precision-weighted prediction-error magnitude. It can be passed explicitly
    to a local-plasticity runtime as a salience/learning-gain signal. It is not
    a signed reward signal and must not be interpreted as dopamine.
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        *,
        prediction_buffer: TopDownPredictionBuffer | None = None,
        max_pending_per_modality: int = 16,
        learning_rate: float = 1e-3,
        device: torch.device | str | None = None,
    ) -> None:
        if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
                or not torch.isfinite(torch.tensor(float(learning_rate))).item()
                or learning_rate <= 0.0):
            raise ValueError("learning_rate must be finite and positive")
        self.buffer = prediction_buffer or TopDownPredictionBuffer(
            max_pending_per_modality=max_pending_per_modality
        )
        if not isinstance(self.buffer, TopDownPredictionBuffer):
            raise TypeError("prediction_buffer must be a TopDownPredictionBuffer")
        self.learning_rate = float(learning_rate)
        self.device = torch.device(device) if device is not None else None
        self._bindings: dict[tuple[SensorModality, str, str], _PredictorBinding] = {}
        self._pending: dict[str, _PendingContext] = {}
        self._pending_by_modality: dict[SensorModality, deque[str]] = defaultdict(deque)

    def register_predictor(
        self,
        modality: SensorModality,
        encoder_id: str,
        encoder_version: str,
        *,
        context_dim: int,
        embedding_dim: int,
        hidden_dim: int | None = None,
        learning_rate: float | None = None,
        device: torch.device | str | None = None,
    ) -> TopDownSensoryPredictor:
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality")
        if not isinstance(encoder_id, str) or not encoder_id.strip():
            raise ValueError("encoder_id must be non-empty")
        if not isinstance(encoder_version, str) or not encoder_version.strip():
            raise ValueError("encoder_version must be non-empty")
        key = (modality, encoder_id, encoder_version)
        if key in self._bindings:
            raise ValueError("a predictor is already registered for this encoder binding")
        target_device = torch.device(device) if device is not None else self.device
        predictor = TopDownSensoryPredictor(
            context_dim=context_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
        )
        if target_device is not None:
            predictor = predictor.to(target_device)
        rate = self.learning_rate if learning_rate is None else float(learning_rate)
        if not torch.isfinite(torch.tensor(rate)).item() or rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        optimizer = torch.optim.AdamW(predictor.parameters(), lr=rate)
        self._bindings[key] = _PredictorBinding(
            modality, encoder_id, encoder_version, predictor, optimizer,
            context_dim, embedding_dim,
        )
        return predictor

    def predictor_for(
        self, modality: SensorModality, encoder_id: str, encoder_version: str
    ) -> TopDownSensoryPredictor:
        key = (modality, encoder_id, encoder_version)
        try:
            return self._bindings[key].predictor
        except KeyError as exc:
            raise KeyError(
                f"no predictor registered for {modality.value}/{encoder_id}/{encoder_version}"
            ) from exc

    def _remove_pending(self, prediction_id: str) -> None:
        pending = self._pending.pop(prediction_id, None)
        if pending is None:
            return
        queue = self._pending_by_modality.get(pending.modality)
        if queue is not None:
            try:
                queue.remove(prediction_id)
            except ValueError:
                pass
            if not queue:
                self._pending_by_modality.pop(pending.modality, None)

    def publish(
        self,
        context: torch.Tensor,
        *,
        modality: SensorModality,
        target_timestamp_ns: int,
        generated_timestamp_ns: int,
        source_region: str,
        encoder_id: str,
        encoder_version: str,
        prediction_id: str,
        target_source: str | None = None,
        target_sequence: int | None = None,
    ) -> TopDownSensoryPrediction:
        """Predict a future encoded observation and retain its source context."""
        if not isinstance(context, torch.Tensor) or context.ndim != 1:
            raise TypeError("context must be a rank-1 cortical state tensor")
        if not context.is_floating_point() or not torch.isfinite(context).all():
            raise ValueError("context must contain finite floating-point values")
        if not isinstance(prediction_id, str) or not prediction_id.strip():
            raise ValueError("prediction_id must be a non-empty string")
        if prediction_id in self._pending:
            raise ValueError("prediction_id is already pending")
        if (target_source is None) != (target_sequence is None):
            raise ValueError("target_source and target_sequence must be provided together")
        if target_source is not None:
            if not isinstance(target_source, str) or not target_source.strip():
                raise ValueError("target_source must be a non-empty string")
            if isinstance(target_sequence, bool) or not isinstance(target_sequence, int) or target_sequence < 0:
                raise ValueError("target_sequence must be a non-negative integer")
        key = (modality, encoder_id, encoder_version)
        try:
            binding = self._bindings[key]
        except KeyError as exc:
            raise KeyError(
                "no predictor is registered for the requested modality/encoder version"
            ) from exc
        if context.numel() != binding.context_dim:
            raise ValueError(f"context must contain {binding.context_dim} features")
        parameter = next(binding.predictor.parameters())
        stored_context = context.detach().to(
            device=parameter.device, dtype=parameter.dtype
        ).clone()
        prediction = binding.predictor.predict(
            stored_context,
            modality=modality,
            target_timestamp_ns=target_timestamp_ns,
            generated_timestamp_ns=generated_timestamp_ns,
            source_region=source_region,
            encoder_id=encoder_id,
            encoder_version=encoder_version,
            prediction_id=prediction_id,
            target_source=target_source,
            target_sequence=target_sequence,
        )

        queue = self._pending_by_modality[modality]
        if len(queue) >= self.buffer.max_pending_per_modality:
            self._remove_pending(queue[0])
        self.buffer.publish(prediction)
        self._pending[prediction_id] = _PendingContext(
            key, modality, target_timestamp_ns, target_source, target_sequence, stored_context
        )
        self._pending_by_modality[modality].append(prediction_id)
        return prediction

    def observe(self, signal: EncodedSensorySignal) -> TopDownLearningObservation | None:
        """Match an encoded observation, train its predictor, and return error."""
        if not isinstance(signal, EncodedSensorySignal):
            raise TypeError("signal must be an EncodedSensorySignal")
        error = self.buffer.compare(signal)
        matched = (
            self._pending.get(error.prediction_id)
            if error is not None and error.prediction_id is not None
            else None
        )
        queue = self._pending_by_modality.get(signal.modality)
        if queue:
            for prediction_id in tuple(queue):
                pending_item = self._pending.get(prediction_id)
                if pending_item is None:
                    self._remove_pending(prediction_id)
                elif pending_item.target_source is None:
                    if pending_item.target_timestamp_ns <= signal.timestamp_ns:
                        self._remove_pending(prediction_id)
                elif (pending_item.target_source == signal.source
                      and pending_item.target_sequence <= signal.sequence):
                    self._remove_pending(prediction_id)
        if error is None or error.prediction_id is None or matched is None:
            return None
        pending = matched
        binding = self._bindings[pending.binding_key]
        parameter = next(binding.predictor.parameters())
        target = signal.representation
        if not isinstance(target, torch.Tensor):
            target = torch.as_tensor(target)
        if target.ndim != 1 or not target.is_floating_point():
            raise ValueError("encoded target must be a floating-point feature vector")
        if target.numel() != binding.embedding_dim:
            raise ValueError("encoded target dimension does not match its registered predictor")
        target = target.detach().to(device=parameter.device, dtype=parameter.dtype).unsqueeze(0)
        context = pending.context.to(device=parameter.device, dtype=parameter.dtype).unsqueeze(0)

        binding.predictor.train()
        binding.optimizer.zero_grad(set_to_none=True)
        predicted, log_variance = binding.predictor(context)
        loss = top_down_prediction_loss(predicted, log_variance, target)
        if not torch.isfinite(loss).item():
            binding.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(
                "non-finite top-down prediction loss; optimizer state was not advanced"
            )
        loss.backward()
        for parameter_value in binding.predictor.parameters():
            if parameter_value.grad is not None and not torch.isfinite(parameter_value.grad).all():
                binding.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    "non-finite top-down predictor gradient; optimizer state was not advanced"
                )
        binding.optimizer.step()
        binding.optimizer_steps += 1
        binding.predictor.eval()
        return TopDownLearningObservation(
            prediction_error=error,
            training_loss=float(loss.detach().item()),
            optimizer_step=binding.optimizer_steps,
            plasticity_modulator=error.precision_weighted_error,
        )

    def publish_from_cortical_contexts(
        self,
        contexts: torch.Tensor,
        requests: tuple[TopDownPredictionRequest, ...] | list[TopDownPredictionRequest],
    ) -> tuple[TopDownSensoryPrediction, ...]:
        """Publish predictions directly from the current cortical output batch.

        The caller supplies only target-observation metadata; cortical context
        vectors are taken from the actual output of the executing cortex.
        """
        if not isinstance(contexts, torch.Tensor) or contexts.ndim != 2:
            raise TypeError("contexts must have shape [batch, hidden]")
        if not contexts.is_floating_point() or not torch.isfinite(contexts).all():
            raise ValueError("contexts must contain finite floating-point values")
        if not isinstance(requests, (tuple, list)):
            raise TypeError("requests must be a tuple or list")
        # Validate the complete batch before mutating the prediction buffer or
        # pending-context map. A rejected batch must have no partial effects.
        seen_ids: set[str] = set()
        seen_targets: set[tuple[Any, ...]] = set()
        validated: list[TopDownPredictionRequest] = []
        for request in requests:
            if not isinstance(request, TopDownPredictionRequest):
                raise TypeError("every request must be a TopDownPredictionRequest")
            if isinstance(request.batch_index, bool) or not isinstance(request.batch_index, int):
                raise TypeError("batch_index must be an integer")
            if not 0 <= request.batch_index < contexts.shape[0]:
                raise ValueError("request batch_index is outside the cortical context batch")
            if request.prediction_id in seen_ids:
                raise ValueError("prediction IDs must be unique within one publication batch")
            if not isinstance(request.modality, SensorModality):
                raise TypeError("request modality must be a SensorModality")
            if not isinstance(request.prediction_id, str) or not request.prediction_id:
                raise ValueError("prediction_id must be a non-empty string")
            if not isinstance(request.encoder_id, str) or not request.encoder_id:
                raise ValueError("encoder_id must be a non-empty string")
            if not isinstance(request.encoder_version, str) or not request.encoder_version:
                raise ValueError("encoder_version must be a non-empty string")
            if (
                isinstance(request.target_timestamp_ns, bool)
                or not isinstance(request.target_timestamp_ns, int)
                or isinstance(request.generated_timestamp_ns, bool)
                or not isinstance(request.generated_timestamp_ns, int)
            ):
                raise TypeError("prediction timestamps must be integers")
            if request.target_timestamp_ns <= request.generated_timestamp_ns:
                raise ValueError("target timestamp must be later than generation timestamp")
            if not isinstance(request.source_region, str) or not request.source_region:
                raise ValueError("source_region must be a non-empty string")
            if (request.target_source is None) != (request.target_sequence is None):
                raise ValueError("target_source and target_sequence must be provided together")
            if request.target_source is not None:
                if not isinstance(request.target_source, str) or not request.target_source.strip():
                    raise ValueError("target_source must be a non-empty string")
                if (isinstance(request.target_sequence, bool)
                        or not isinstance(request.target_sequence, int)
                        or request.target_sequence < 0):
                    raise ValueError("target_sequence must be a non-negative integer")
            # Resolve the binding now, so a missing encoder registration cannot
            # leave earlier predictions in the batch published.
            self.predictor_for(
                request.modality, request.encoder_id, request.encoder_version
            )
            target_key = (
                request.batch_index,
                request.modality,
                request.target_source,
                request.target_sequence,
                request.target_timestamp_ns if request.target_source is None else None,
            )
            if target_key in seen_targets:
                raise ValueError("duplicate prediction target in one publication batch")
            seen_targets.add(target_key)
            seen_ids.add(request.prediction_id)
            validated.append(request)

        published = []
        for request in validated:
            published.append(self.publish(
                contexts[request.batch_index].detach(),
                modality=request.modality,
                target_timestamp_ns=request.target_timestamp_ns,
                generated_timestamp_ns=request.generated_timestamp_ns,
                source_region=request.source_region,
                encoder_id=request.encoder_id,
                encoder_version=request.encoder_version,
                prediction_id=request.prediction_id,
                target_source=request.target_source,
                target_sequence=request.target_sequence,
            ))
        return tuple(published)


    def pending_count(self, modality: SensorModality | None = None) -> int:
        if modality is None:
            return len(self._pending)
        if not isinstance(modality, SensorModality):
            raise TypeError("modality must be a SensorModality or None")
        return len(self._pending_by_modality.get(modality, ()))

    def state_dict(self) -> dict[str, Any]:
        """Serialize registered predictors and optimizer states for checkpoints."""

        bindings = {}
        for key, binding in self._bindings.items():
            name = "|".join((key[0].value, key[1], key[2]))
            bindings[name] = {
                "modality": key[0].value,
                "encoder_id": key[1],
                "encoder_version": key[2],
                "context_dim": binding.context_dim,
                "embedding_dim": binding.embedding_dim,
                "predictor": {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in binding.predictor.state_dict().items()
                },
                "optimizer": binding.optimizer.state_dict(),
                "optimizer_steps": binding.optimizer_steps,
            }
        return {"format_version": self.FORMAT_VERSION, "bindings": bindings}

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        """Restore weights after registering the same encoder-version bindings."""
        if not isinstance(payload, Mapping) or payload.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("unsupported top-down learning checkpoint format")
        saved = payload.get("bindings")
        if not isinstance(saved, Mapping):
            raise ValueError("top-down learning checkpoint bindings are malformed")
        current = {
            "|".join((key[0].value, key[1], key[2])): binding
            for key, binding in self._bindings.items()
        }
        if set(saved) != set(current):
            raise ValueError("checkpoint predictor bindings do not match registered encoders")
        for name, binding in current.items():
            item = saved[name]
            if item.get("context_dim") != binding.context_dim or item.get("embedding_dim") != binding.embedding_dim:
                raise ValueError("checkpoint predictor dimensions do not match")
            binding.predictor.load_state_dict(item["predictor"])
            binding.optimizer.load_state_dict(item["optimizer"])
            binding.optimizer_steps = int(item.get("optimizer_steps", 0))
        # Pending predictions are deliberately transient: callers must publish
        # fresh predictions after restore so no stale wall-clock pairing occurs.
        self.buffer.clear()
        self._pending.clear()
        self._pending_by_modality.clear()



__all__ = [
    "TopDownLearningObservation",
    "TopDownPredictionRequest",
    "TopDownSensoryLearningRuntime",
]
