"""Apply open-ended parameter evolution to real PyTorch modules.

The session owns an isolated model copy. Each candidate is created from the
current model, receives the proposed scalar parameter genome, and is evaluated
by the caller. Successful evaluations advance the owned model unconditionally,
including when measured quality regresses.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Optional, Tuple

import torch
from torch import nn

from evolution.continuous_evolution import ContinuousEvolutionEngine, EvolutionStep
from evolution.efficiency_evolution import EvolutionMetrics
from evolution.parameter_evolution import ParameterGenome, ParameterSpec, validate_genome


class ModuleParameterEvolutionSession:
    """Connect ContinuousEvolutionEngine to scalar parameters of an nn.Module.

    Only explicitly listed scalar named_parameters are mutated. All other
    tensors and the module's structure are copied unchanged before evaluation.
    The evaluator may train or otherwise update the isolated candidate model;
    that candidate becomes the next parent after a successful metrics return.

    The engine checkpoint stores genome, lineage, metrics, and RNG seed.
    Persist session.model separately with RuntimeCheckpointStore. On resume,
    restore that model first, then call from_checkpoint().
    """

    def __init__(
        self,
        model: nn.Module,
        specs: Tuple[ParameterSpec, ...],
        evaluator: Callable[[nn.Module], EvolutionMetrics],
        *,
        evaluation_suite_id: str,
        environment_fingerprint: str,
        run_id: str,
        seed: int = 0,
        mutation_rate: float = 0.25,
        sigma_scale: float = 1.0,
        source_revision: Optional[str] = None,
        validate_candidate: Optional[Callable[[ParameterGenome], None]] = None,
        checkpoint_path: str | None = None,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        self.model = copy.deepcopy(model)
        self.specs = tuple(specs)
        self.evaluator = evaluator
        self.validate_candidate = validate_candidate
        self._pending_model: Optional[nn.Module] = None

        initial_genome = self.genome_from_model(
            self.model, self.specs, candidate_id=f"{run_id}:0"
        )
        self.engine = ContinuousEvolutionEngine(
            initial_genome,
            self.specs,
            self._evaluate_candidate,
            evaluation_suite_id=evaluation_suite_id,
            environment_fingerprint=environment_fingerprint,
            run_id=run_id,
            seed=seed,
            mutation_rate=mutation_rate,
            sigma_scale=sigma_scale,
            source_revision=source_revision,
            validate_candidate=validate_candidate,
            checkpoint_path=checkpoint_path,
        )

    @staticmethod
    def genome_from_model(
        model: nn.Module,
        specs: Tuple[ParameterSpec, ...],
        *,
        candidate_id: Optional[str] = None,
        generation: int = 0,
        schema_id: str = "torch-module-scalar-parameters-v1",
    ) -> ParameterGenome:
        named = dict(model.named_parameters())
        values = {}
        for spec in specs:
            parameter = named.get(spec.name)
            if parameter is None:
                raise ValueError(f"model has no named parameter {spec.name!r}")
            if parameter.numel() != 1:
                raise ValueError(
                    f"{spec.name!r} must be scalar; tensor-wide evolution needs an explicit encoding"
                )
            value = float(parameter.detach().item())
            if not math.isfinite(value):
                raise ValueError(f"{spec.name!r} is non-finite")
            values[spec.name] = value
        genome = ParameterGenome(
            values=values,
            schema_id=schema_id,
            generation=generation,
            candidate_id=candidate_id,
        )
        validate_genome(genome, specs)
        return genome

    @staticmethod
    def apply_genome(
        model: nn.Module,
        genome: ParameterGenome,
        specs: Tuple[ParameterSpec, ...],
    ) -> None:
        validate_genome(genome, specs)
        named = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in genome.values.items():
                parameter = named.get(name)
                if parameter is None:
                    raise ValueError(f"candidate model has no parameter {name!r}")
                if parameter.numel() != 1:
                    raise ValueError(f"candidate parameter {name!r} is no longer scalar")
                parameter.copy_(parameter.new_tensor(value).reshape_as(parameter))

    def _evaluate_candidate(self, genome: ParameterGenome) -> EvolutionMetrics:
        candidate_model = copy.deepcopy(self.model)
        self.apply_genome(candidate_model, genome, self.specs)
        metrics = self.evaluator(candidate_model)
        if not isinstance(metrics, EvolutionMetrics):
            raise TypeError("module evaluator must return EvolutionMetrics")
        self._pending_model = candidate_model
        return metrics

    @property
    def generation(self) -> int:
        return self.engine.generation

    @property
    def history(self):
        return self.engine.history

    def step(self) -> EvolutionStep:
        self._pending_model = None
        result = self.engine.step()
        if self._pending_model is None:
            raise RuntimeError("successful evolution step did not produce a candidate model")
        self.model = self._pending_model
        self._pending_model = None
        return result

    def run(self, *, steps: int | None = None, stop_when=None):
        if steps is not None and (
            isinstance(steps, bool) or not isinstance(steps, int) or steps < 0
        ):
            raise ValueError("steps must be a non-negative integer or None")
        completed = 0
        while steps is None or completed < steps:
            result = self.step()
            completed += 1
            yield result
            if stop_when is not None and stop_when(result):
                break

    def save_evolution_checkpoint(self):
        return self.engine.save_checkpoint()

    @classmethod
    def from_checkpoint(
        cls,
        model: nn.Module,
        specs: Tuple[ParameterSpec, ...],
        evaluator: Callable[[nn.Module], EvolutionMetrics],
        checkpoint_path: str,
        *,
        validate_candidate: Optional[Callable[[ParameterGenome], None]] = None,
    ) -> "ModuleParameterEvolutionSession":
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        session = cls.__new__(cls)
        session.model = copy.deepcopy(model)
        session.specs = tuple(specs)
        session.evaluator = evaluator
        session.validate_candidate = validate_candidate
        session._pending_model = None

        session.engine = ContinuousEvolutionEngine.from_checkpoint(
            checkpoint_path,
            session.specs,
            lambda _genome: (_ for _ in ()).throw(
                RuntimeError("checkpoint evaluator placeholder must not be called")
            ),
            validate_candidate=validate_candidate,
        )
        session.engine.evaluator = session._evaluate_candidate

        actual = session.genome_from_model(
            session.model,
            session.specs,
            candidate_id=session.engine.current_genome.candidate_id,
            generation=session.engine.current_genome.generation,
            schema_id=session.engine.current_genome.schema_id,
        )
        expected = session.engine.current_genome
        if actual.schema_id != expected.schema_id or actual.generation != expected.generation:
            raise ValueError("restored model does not match evolution checkpoint generation")
        for name, value in expected.values.items():
            if not math.isclose(actual.values[name], value, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(
                    f"restored model parameter {name!r} does not match evolution checkpoint"
                )
        return session


__all__ = ["ModuleParameterEvolutionSession"]
