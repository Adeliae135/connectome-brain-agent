"""Resumable, open-ended orchestration for parameter-space evolution.

Every successfully evaluated candidate becomes the next parent. Metrics are
recorded for analysis, but no quality floor or elite-selection gate blocks
performance regressions. The caller controls interruption by consuming a
finite number of steps or closing the run iterator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Callable, Iterator, Mapping, Optional, Tuple

from evolution.efficiency_evolution import EvolutionCandidate, EvolutionMetrics
from evolution.parameter_evolution import (
    ParameterGenome,
    ParameterSpec,
    mutate_genome,
    validate_genome,
)

CHECKPOINT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EvolutionStep:
    """One evaluated mutation, retained regardless of its measured quality."""

    candidate: EvolutionCandidate
    genome: ParameterGenome
    mutation_seed: int
    mutated_parameters: Tuple[str, ...]
    unchanged_parameters: Tuple[str, ...]


def _canonical_json(value: Mapping) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _spec_payload(specs: Tuple[ParameterSpec, ...]) -> list[dict]:
    return [asdict(spec) for spec in specs]


def _step_to_dict(step: EvolutionStep) -> dict:
    candidate = step.candidate
    return {
        "candidate": {
            "candidate_id": candidate.candidate_id,
            "generation": candidate.generation,
            "evaluation_suite_id": candidate.evaluation_suite_id,
            "environment_fingerprint": candidate.environment_fingerprint,
            "metrics": asdict(candidate.metrics),
            "parent_ids": list(candidate.parent_ids),
            "source_revision": candidate.source_revision,
        },
        "genome": {
            "values": dict(step.genome.values),
            "schema_id": step.genome.schema_id,
            "generation": step.genome.generation,
            "parent_id": step.genome.parent_id,
            "candidate_id": step.genome.candidate_id,
        },
        "mutation_seed": step.mutation_seed,
        "mutated_parameters": list(step.mutated_parameters),
        "unchanged_parameters": list(step.unchanged_parameters),
    }


def _step_from_dict(data: Mapping) -> EvolutionStep:
    candidate_data = data["candidate"]
    genome_data = data["genome"]
    metrics = EvolutionMetrics(**candidate_data["metrics"])
    candidate = EvolutionCandidate(
        candidate_id=candidate_data["candidate_id"],
        generation=int(candidate_data["generation"]),
        evaluation_suite_id=candidate_data["evaluation_suite_id"],
        environment_fingerprint=candidate_data["environment_fingerprint"],
        metrics=metrics,
        parent_ids=tuple(candidate_data.get("parent_ids", ())),
        source_revision=candidate_data.get("source_revision"),
    )
    genome = ParameterGenome(
        values=genome_data["values"],
        schema_id=genome_data["schema_id"],
        generation=int(genome_data["generation"]),
        parent_id=genome_data.get("parent_id"),
        candidate_id=genome_data.get("candidate_id"),
    )
    return EvolutionStep(
        candidate=candidate,
        genome=genome,
        mutation_seed=int(data["mutation_seed"]),
        mutated_parameters=tuple(data["mutated_parameters"]),
        unchanged_parameters=tuple(data["unchanged_parameters"]),
    )


class ContinuousEvolutionEngine:
    """Open-ended mutation/evaluation loop with resumable generation checkpoints.

    This engine intentionally has no maximum-generation setting and does not
    reject a candidate because its cognitive, biological, or stability score
    decreased. The evaluation callback must return measured EvolutionMetrics.
    A caller may interrupt and resume the iterator at any generation.
    """

    def __init__(
        self,
        initial_genome: ParameterGenome,
        specs: Tuple[ParameterSpec, ...],
        evaluator: Callable[[ParameterGenome], EvolutionMetrics],
        *,
        evaluation_suite_id: str,
        environment_fingerprint: str,
        run_id: str,
        seed: int = 0,
        mutation_rate: float = 0.25,
        sigma_scale: float = 1.0,
        source_revision: Optional[str] = None,
        validate_candidate: Optional[Callable[[ParameterGenome], None]] = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        if not callable(evaluator):
            raise TypeError("evaluator must be callable")
        if not run_id or not run_id.strip():
            raise ValueError("run_id must not be empty")
        if not evaluation_suite_id or not evaluation_suite_id.strip():
            raise ValueError("evaluation_suite_id must not be empty")
        if not environment_fingerprint or not environment_fingerprint.strip():
            raise ValueError("environment_fingerprint must not be empty")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        if not math.isfinite(mutation_rate) or not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be within [0, 1]")
        if not math.isfinite(sigma_scale) or sigma_scale <= 0:
            raise ValueError("sigma_scale must be finite and positive")

        self.specs = tuple(specs)
        validate_genome(initial_genome, self.specs)
        self.evaluator = evaluator
        self.evaluation_suite_id = evaluation_suite_id
        self.environment_fingerprint = environment_fingerprint
        self.run_id = run_id
        self.next_seed = seed
        self.mutation_rate = mutation_rate
        self.sigma_scale = sigma_scale
        self.source_revision = source_revision
        self.validate_candidate = validate_candidate
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path else None
        initial_id = initial_genome.candidate_id or f"{run_id}:{initial_genome.generation}"
        self.current_genome = ParameterGenome(
            values=initial_genome.values,
            schema_id=initial_genome.schema_id,
            generation=initial_genome.generation,
            parent_id=initial_genome.parent_id,
            candidate_id=initial_id,
        )
        self.generation = self.current_genome.generation
        self._history: list[EvolutionStep] = []

    @property
    def history(self) -> Tuple[EvolutionStep, ...]:
        return tuple(self._history)

    def step(self) -> EvolutionStep:
        """Evaluate one child and advance to it unconditionally after success."""
        next_generation = self.generation + 1
        candidate_id = f"{self.run_id}:{next_generation}"
        mutation = mutate_genome(
            self.current_genome,
            self.specs,
            seed=self.next_seed,
            mutation_rate=self.mutation_rate,
            sigma_scale=self.sigma_scale,
            candidate_id=candidate_id,
            validate_candidate=self.validate_candidate,
        )
        metrics = self.evaluator(mutation.genome)
        if not isinstance(metrics, EvolutionMetrics):
            raise TypeError("evaluator must return EvolutionMetrics")

        candidate = EvolutionCandidate(
            candidate_id=candidate_id,
            generation=next_generation,
            evaluation_suite_id=self.evaluation_suite_id,
            environment_fingerprint=self.environment_fingerprint,
            metrics=metrics,
            parent_ids=(self.current_genome.candidate_id,),
            source_revision=self.source_revision,
        )
        result = EvolutionStep(
            candidate=candidate,
            genome=mutation.genome,
            mutation_seed=self.next_seed,
            mutated_parameters=mutation.mutated_parameters,
            unchanged_parameters=mutation.unchanged_parameters,
        )

        # No quality threshold, Pareto gate, or rollback on a lower score.
        self.current_genome = mutation.genome
        self.generation = next_generation
        self.next_seed += 1
        self._history.append(result)
        if self.checkpoint_path is not None:
            self.save_checkpoint()
        return result

    def run(
        self,
        *,
        steps: int | None = None,
        stop_when: Optional[Callable[[EvolutionStep], bool]] = None,
    ) -> Iterator[EvolutionStep]:
        """Yield generations indefinitely unless caller supplies a stop condition.

        `steps=None` means no predetermined generation ceiling. The caller can
        interrupt iteration at any time; configure checkpoint_path to resume.
        """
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

    def save_checkpoint(self) -> Path:
        if self.checkpoint_path is None:
            raise ValueError("checkpoint_path was not configured")
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "run": {
                "run_id": self.run_id,
                "evaluation_suite_id": self.evaluation_suite_id,
                "environment_fingerprint": self.environment_fingerprint,
                "next_seed": self.next_seed,
                "mutation_rate": self.mutation_rate,
                "sigma_scale": self.sigma_scale,
                "source_revision": self.source_revision,
            },
            "specs": _spec_payload(self.specs),
            "generation": self.generation,
            "current_genome": {
                "values": dict(self.current_genome.values),
                "schema_id": self.current_genome.schema_id,
                "generation": self.current_genome.generation,
                "parent_id": self.current_genome.parent_id,
                "candidate_id": self.current_genome.candidate_id,
            },
            "history": [_step_to_dict(step) for step in self._history],
        }
        encoded = _canonical_json(payload)
        envelope = {
            "payload": payload,
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }
        output = _canonical_json(envelope)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{self.checkpoint_path.name}.",
                suffix=".tmp", dir=self.checkpoint_path.parent, delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(output)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.checkpoint_path)
        except Exception:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            raise
        return self.checkpoint_path

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        specs: Tuple[ParameterSpec, ...],
        evaluator: Callable[[ParameterGenome], EvolutionMetrics],
        *,
        validate_candidate: Optional[Callable[[ParameterGenome], None]] = None,
    ) -> "ContinuousEvolutionEngine":
        path = Path(checkpoint_path).expanduser()
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("evolution checkpoint is unreadable") from exc
        if not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), dict):
            raise ValueError("malformed evolution checkpoint")
        payload = envelope["payload"]
        expected = envelope.get("sha256")
        actual = hashlib.sha256(_canonical_json(payload)).hexdigest()
        if not isinstance(expected, str) or expected != actual:
            raise ValueError("evolution checkpoint integrity verification failed")
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported evolution checkpoint schema")
        if payload.get("specs") != _spec_payload(tuple(specs)):
            raise ValueError("evolution checkpoint parameter schema does not match")

        run = payload["run"]
        genome_data = payload["current_genome"]
        genome = ParameterGenome(
            values=genome_data["values"],
            schema_id=genome_data["schema_id"],
            generation=int(genome_data["generation"]),
            parent_id=genome_data.get("parent_id"),
            candidate_id=genome_data.get("candidate_id"),
        )
        engine = cls(
            genome,
            tuple(specs),
            evaluator,
            evaluation_suite_id=run["evaluation_suite_id"],
            environment_fingerprint=run["environment_fingerprint"],
            run_id=run["run_id"],
            seed=int(run["next_seed"]),
            mutation_rate=float(run["mutation_rate"]),
            sigma_scale=float(run["sigma_scale"]),
            source_revision=run.get("source_revision"),
            validate_candidate=validate_candidate,
            checkpoint_path=path,
        )
        engine.generation = int(payload["generation"])
        if engine.generation != genome.generation:
            raise ValueError("evolution checkpoint generation does not match current genome")
        engine._history = [_step_from_dict(item) for item in payload.get("history", [])]
        if engine._history and engine._history[-1].candidate.generation != engine.generation:
            raise ValueError("evolution checkpoint history does not end at current generation")
        return engine


__all__ = ["CHECKPOINT_SCHEMA_VERSION", "EvolutionStep", "ContinuousEvolutionEngine"]
