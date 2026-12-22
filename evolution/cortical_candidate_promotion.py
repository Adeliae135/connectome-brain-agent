"""Autonomous promotion of independently evaluated cortical candidates.

Replay-trained candidates remain isolated until they pass a disjoint holdout
comparison and an independent state-integrity check. Promotion is transactional:
the prior live state is returned as a digest-verified recovery point.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import islice
import time
from typing import Iterable

import torch
from torch import nn

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy
from evolution.hippocampal_cortical_transfer import (
    CorticalRepresentationEncoder,
    CorticalTransferExample,
)


@dataclass(frozen=True)
class CorticalPromotionReport:
    promoted: bool
    baseline_loss: float
    candidate_loss: float
    example_count: int
    provenance: str
    recovery_state: dict[str, torch.Tensor] | None
    recovery_digest: str | None
    candidate_digest: str
    relative_improvement: float = 0.0
    required_improvement: float = 0.0
    evaluation_seconds: float = 0.0


class CorticalCandidatePromoter:
    """Promote only non-regressing candidates using disjoint bounded holdouts."""

    def __init__(
        self,
        *,
        max_examples: int = 512,
        max_tensor_elements: int = 16_777_216,
        max_regression: float = 0.0,
        max_adaptive_margin: float = 0.02,
        history_limit: int = 128,
    ) -> None:
        if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 1:
            raise ValueError("max_examples must be a positive integer")
        if isinstance(max_tensor_elements, bool) or not isinstance(max_tensor_elements, int) or max_tensor_elements < 1:
            raise ValueError("max_tensor_elements must be a positive integer")
        if not isinstance(max_regression, (int, float)) or isinstance(max_regression, bool):
            raise TypeError("max_regression must be a finite non-negative number")
        if not torch.isfinite(torch.tensor(float(max_regression))).item() or max_regression < 0:
            raise ValueError("max_regression must be a finite non-negative number")
        self.max_examples = max_examples
        self.max_tensor_elements = max_tensor_elements
        if not isinstance(max_adaptive_margin, (int, float)) or isinstance(max_adaptive_margin, bool):
            raise TypeError("max_adaptive_margin must be a finite non-negative number")
        if not torch.isfinite(torch.tensor(float(max_adaptive_margin))).item() or not 0 <= max_adaptive_margin <= 0.1:
            raise ValueError("max_adaptive_margin must be finite and between 0 and 0.1")
        if isinstance(history_limit, bool) or not isinstance(history_limit, int) or history_limit < 3:
            raise ValueError("history_limit must be an integer of at least 3")
        self.max_regression = float(max_regression)
        self.max_adaptive_margin = float(max_adaptive_margin)
        self.history_limit = history_limit
        self._history: list[dict[str, object]] = []
        self.safety_policy = SafetyPolicy()

    @property
    def history(self) -> tuple[dict[str, object], ...]:
        return tuple(dict(item) for item in self._history)

    @staticmethod
    def _holdout_signature(embeddings: torch.Tensor, targets: torch.Tensor) -> str:
        """Bucket comparable holdouts by schema and coarse input/target distribution."""
        def summary(value: torch.Tensor) -> tuple[float, float]:
            sample = value.detach().to(dtype=torch.float64)
            return (round(float(sample.mean().item()), 2), round(float(sample.std(unbiased=False).item()), 2))

        payload = repr((
            tuple(embeddings.shape), str(embeddings.dtype),
            summary(embeddings), summary(targets),
        )).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def longitudinal_metrics(self) -> dict[str, float | int]:
        """Summarize bounded promotion outcomes and measured evaluation cost."""
        history = self._history[-self.history_limit:]
        count = len(history)
        if not count:
            return {
                "observation_count": 0, "promotion_count": 0,
                "promotion_rate": 0.0, "median_relative_improvement": 0.0,
                "median_baseline_loss": 0.0, "median_candidate_loss": 0.0,
                "holdout_examples": 0, "total_evaluation_seconds": 0.0,
                "median_evaluation_seconds": 0.0,
            }
        import statistics
        promoted = sum(bool(item["promoted"]) for item in history)
        durations = [float(item.get("evaluation_seconds", 0.0)) for item in history]
        return {
            "observation_count": count,
            "promotion_count": promoted,
            "promotion_rate": promoted / count,
            "median_relative_improvement": statistics.median(float(item["relative_improvement"]) for item in history),
            "median_baseline_loss": statistics.median(float(item["baseline_loss"]) for item in history),
            "median_candidate_loss": statistics.median(float(item["candidate_loss"]) for item in history),
            "holdout_examples": sum(int(item["example_count"]) for item in history),
            "total_evaluation_seconds": sum(durations),
            "median_evaluation_seconds": statistics.median(durations),
        }

    def _adaptive_required_improvement(self, evaluation_signature: str | None = None) -> float:
        """Adapt only from recent outcomes in the same holdout distribution bucket."""
        recent = self._history[-self.history_limit:]
        if evaluation_signature is not None:
            recent = [item for item in recent if item.get("evaluation_signature") == evaluation_signature]
        gains = [float(item["relative_improvement"]) for item in recent]
        if len(gains) < 3 or self.max_adaptive_margin == 0.0:
            return 0.0
        ordered = sorted(gains)
        median = ordered[len(ordered) // 2] if len(ordered) % 2 else (
            ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]
        ) / 2.0
        deviations = sorted(abs(value - median) for value in gains)
        mad = deviations[len(deviations) // 2] if len(deviations) % 2 else (
            deviations[len(deviations) // 2 - 1] + deviations[len(deviations) // 2]
        ) / 2.0
        return min(self.max_adaptive_margin, 0.7413 * mad)

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "history_limit": self.history_limit,
            "history": [dict(item) for item in self._history],
        }

    def load_state_dict(self, payload: dict[str, object]) -> None:
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("unsupported cortical promotion history schema")
        if payload.get("history_limit") != self.history_limit:
            raise ValueError("cortical promotion history limit mismatch")
        history = payload.get("history")
        if not isinstance(history, list) or len(history) > self.history_limit:
            raise ValueError("invalid cortical promotion history")
        restored = []
        for item in history:
            if not isinstance(item, dict):
                raise ValueError("invalid cortical promotion history record")
            try:
                baseline = float(item["baseline_loss"])
                candidate = float(item["candidate_loss"])
                gain = float(item["relative_improvement"])
                required = float(item["required_improvement"])
                count = item["example_count"]
                promoted = item["promoted"]
                provenance = item["provenance"]
                evaluation_signature = item.get("evaluation_signature", "legacy")
                evaluation_seconds = float(item.get("evaluation_seconds", 0.0))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("malformed cortical promotion history record") from exc
            values = (baseline, candidate, gain, required, evaluation_seconds)
            if not all(torch.isfinite(torch.tensor(value, dtype=torch.float64)).item() for value in values):
                raise ValueError("cortical promotion history contains non-finite metrics")
            if baseline < 0 or candidate < 0 or required < 0 or count < 1 or evaluation_seconds < 0:
                raise ValueError("cortical promotion history contains invalid metrics")
            if (not isinstance(promoted, bool) or not isinstance(provenance, str) or not provenance.strip()
                    or not isinstance(evaluation_signature, str) or not evaluation_signature.strip()):
                raise ValueError("cortical promotion history metadata is invalid")
            restored.append({
                "baseline_loss": baseline,
                "candidate_loss": candidate,
                "relative_improvement": gain,
                "required_improvement": required,
                "example_count": int(count),
                "promoted": promoted,
                "provenance": provenance,
                "evaluation_signature": evaluation_signature,
                "evaluation_seconds": evaluation_seconds,
            })
        self._history = restored

    def _record_observation(
        self, *, baseline_loss: float, candidate_loss: float,
        relative_improvement: float, required_improvement: float,
        example_count: int, promoted: bool, provenance: str,
        evaluation_signature: str = "legacy", evaluation_seconds: float = 0.0,
    ) -> None:
        self._history.append({
            "baseline_loss": baseline_loss,
            "candidate_loss": candidate_loss,
            "relative_improvement": relative_improvement,
            "required_improvement": required_improvement,
            "example_count": example_count,
            "promoted": promoted,
            "provenance": provenance,
            "evaluation_signature": evaluation_signature,
            "evaluation_seconds": evaluation_seconds,
        })
        self._history = self._history[-self.history_limit:]

    @staticmethod
    def _module_ids(model: nn.Module) -> set[int]:
        return {id(module) for module in model.modules()}

    @staticmethod
    def _storage_ids(model: nn.Module) -> set[tuple[str, int]]:
        return {
            (str(tensor.device), tensor.untyped_storage().data_ptr())
            for tensor in (*tuple(model.parameters()), *tuple(model.buffers()))
            if tensor.numel()
        }

    @staticmethod
    def state_digest(state: dict[str, torch.Tensor]) -> str:
        digest = hashlib.sha256()
        for name in sorted(state):
            value = state[name]
            if not torch.is_tensor(value):
                raise TypeError("model state must contain tensors only")
            tensor = value.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(repr(tuple(tensor.shape)).encode("ascii"))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    @staticmethod
    def _validate_state(candidate: nn.Module, live: nn.Module) -> str:
        candidate_state = candidate.state_dict()
        live_state = live.state_dict()
        if set(candidate_state) != set(live_state):
            raise ValueError("candidate and live cortex architectures differ")
        for name, reference in live_state.items():
            value = candidate_state[name]
            if value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError(f"candidate state schema mismatch at {name}")
            if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all().item():
                raise FloatingPointError(f"candidate state contains non-finite values at {name}")
        # This digest is computed independently of the training optimizer and
        # checked again immediately before and after the live-state write.
        return CorticalCandidatePromoter.state_digest(candidate_state)

    @staticmethod
    def _loss(model: nn.Module, embeddings: torch.Tensor, targets: torch.Tensor) -> float:
        encoder = CorticalRepresentationEncoder(model)
        encoder.eval()
        with torch.inference_mode():
            prediction = encoder(embeddings)
            if prediction.shape != targets.shape:
                raise ValueError("cortical output shape does not match holdout targets")
            if not torch.isfinite(prediction).all().item():
                raise FloatingPointError("cortical holdout prediction is non-finite")
            loss = torch.nn.functional.mse_loss(prediction, targets)
            if not torch.isfinite(loss).item():
                raise FloatingPointError("cortical holdout loss is non-finite")
            return float(loss.item())

    def evaluate_and_promote(
        self,
        live_model: nn.Module,
        candidate_model: nn.Module,
        holdout_examples: Iterable[CorticalTransferExample],
        *,
        provenance: str,
        training_provenance: Iterable[str],
    ) -> CorticalPromotionReport:
        if not isinstance(live_model, nn.Module) or not isinstance(candidate_model, nn.Module):
            raise TypeError("live_model and candidate_model must be torch modules")
        if live_model is candidate_model:
            raise PermissionError("candidate cortex must be isolated from the live cortex")
        if self._module_ids(live_model).intersection(self._module_ids(candidate_model)):
            raise PermissionError("candidate and live cortex share module instances")
        if self._storage_ids(live_model).intersection(self._storage_ids(candidate_model)):
            raise PermissionError("candidate and live cortex share parameter or buffer storage")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("promotion provenance must be a non-empty string")

        training_sources = set(training_provenance)
        try:
            examples = tuple(islice(iter(holdout_examples), self.max_examples + 1))
        except TypeError as exc:
            raise TypeError("holdout_examples must be an iterable") from exc
        if not examples:
            raise ValueError("independent holdout examples are required for promotion")
        if len(examples) > self.max_examples:
            raise ValueError(f"holdout count exceeds max_examples={self.max_examples}")
        if any(not isinstance(item, CorticalTransferExample) for item in examples):
            raise TypeError("holdout must contain CorticalTransferExample values")
        if training_sources.intersection(item.provenance for item in examples):
            raise ValueError("holdout provenance overlaps replay-training provenance")

        parameter = next(live_model.parameters(), None)
        candidate_parameter = next(candidate_model.parameters(), None)
        if parameter is None or candidate_parameter is None:
            raise ValueError("live and candidate cortex must contain parameters")
        if parameter.device != candidate_parameter.device or parameter.dtype != candidate_parameter.dtype:
            raise ValueError("live and candidate cortex must share device and dtype")
        elements = sum(item.embedding.numel() + item.target_representation.numel() for item in examples)
        if elements > self.max_tensor_elements:
            raise ValueError("holdout payload exceeds configured tensor-element budget")
        embeddings = torch.cat([item.embedding for item in examples], dim=0)
        targets = torch.cat([item.target_representation for item in examples], dim=0)
        if embeddings.device != parameter.device or targets.device != parameter.device:
            raise ValueError("holdout tensors must be on the live cortex device")
        if embeddings.dtype != parameter.dtype or targets.dtype != parameter.dtype:
            raise ValueError("holdout tensors must match the live cortex dtype")
        if not torch.isfinite(embeddings).all().item() or not torch.isfinite(targets).all().item():
            raise FloatingPointError("holdout tensors must be finite")

        self._validate_state(live_model, live_model)
        candidate_digest = self._validate_state(candidate_model, live_model)
        candidate_state = {
            name: value.detach().clone()
            for name, value in candidate_model.state_dict().items()
        }
        live_state = {
            name: value.detach().clone()
            for name, value in live_model.state_dict().items()
        }
        recovery_digest = self.state_digest(live_state)
        baseline_modes = tuple((module, module.training) for module in live_model.modules())
        candidate_modes = tuple((module, module.training) for module in candidate_model.modules())
        evaluation_started = time.perf_counter()
        try:
            baseline_loss = self._loss(live_model, embeddings, targets)
            candidate_loss = self._loss(candidate_model, embeddings, targets)
            # Recompute integrity after evaluation: a custom forward must not
            # mutate candidate parameters or buffers during validation.
            if self._validate_state(candidate_model, live_model) != candidate_digest:
                raise PermissionError("candidate state changed during independent evaluation")
            if self.state_digest(live_model.state_dict()) != recovery_digest:
                raise PermissionError("live cortex changed during independent evaluation")
        except Exception:
            if self.state_digest(live_model.state_dict()) != recovery_digest:
                live_model.load_state_dict(live_state, strict=True)
                if self.state_digest(live_model.state_dict()) != recovery_digest:
                    raise RuntimeError("live cortex evaluation rollback failed")
            if self.state_digest(candidate_model.state_dict()) != candidate_digest:
                candidate_model.load_state_dict(candidate_state, strict=True)
                if self.state_digest(candidate_model.state_dict()) != candidate_digest:
                    raise RuntimeError("candidate evaluation rollback failed")
            raise
        finally:
            for module, training in (*baseline_modes, *candidate_modes):
                module.training = training

        evaluation_seconds = time.perf_counter() - evaluation_started
        evaluation_signature = self._holdout_signature(embeddings, targets)
        relative_improvement = (
            (baseline_loss - candidate_loss) / max(abs(baseline_loss), 1e-12)
        )
        required_improvement = self._adaptive_required_improvement(evaluation_signature)
        passed = (
            candidate_loss <= baseline_loss * (1.0 + self.max_regression)
            and relative_improvement >= required_improvement
        )
        if not passed:
            self._record_observation(
                baseline_loss=baseline_loss,
                candidate_loss=candidate_loss,
                relative_improvement=relative_improvement,
                required_improvement=required_improvement,
                example_count=len(examples),
                promoted=False,
                provenance=provenance,
                evaluation_signature=evaluation_signature,
                evaluation_seconds=evaluation_seconds,
            )
            return CorticalPromotionReport(
                False, baseline_loss, candidate_loss, len(examples), provenance,
                None, None, candidate_digest, relative_improvement,
                required_improvement, evaluation_seconds,
            )

        self.safety_policy.enforce(
            SafetyAction.PROMOTE_CANDIDATE,
            SafetyContext(
                provenance_present=True,
                candidate_isolated=True,
                evaluation_passed=True,
                independent_validation_passed=True,
                rollback_available=True,
                resource_budgeted=True,
            ),
        )
        try:
            if self.state_digest(live_model.state_dict()) != recovery_digest:
                raise PermissionError("live cortex changed before candidate promotion")
            if self._validate_state(candidate_model, live_model) != candidate_digest:
                raise PermissionError("candidate integrity changed before promotion")
            live_model.load_state_dict(candidate_model.state_dict(), strict=True)
            if self.state_digest(live_model.state_dict()) != candidate_digest:
                raise RuntimeError("promoted live cortex failed post-write integrity verification")
        except Exception:
            live_model.load_state_dict(live_state, strict=True)
            if self.state_digest(live_model.state_dict()) != recovery_digest:
                raise RuntimeError("live cortex rollback integrity verification failed")
            raise

        self._record_observation(
            baseline_loss=baseline_loss,
            candidate_loss=candidate_loss,
            relative_improvement=relative_improvement,
            required_improvement=required_improvement,
            example_count=len(examples),
            promoted=True,
            provenance=provenance,
            evaluation_signature=evaluation_signature,
            evaluation_seconds=evaluation_seconds,
        )
        return CorticalPromotionReport(
            True, baseline_loss, candidate_loss, len(examples), provenance,
            live_state, recovery_digest, candidate_digest,
            relative_improvement, required_improvement, evaluation_seconds,
        )


__all__ = ["CorticalPromotionReport", "CorticalCandidatePromoter"]
