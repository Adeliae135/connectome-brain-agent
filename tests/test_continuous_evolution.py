import json

import pytest

from evolution.continuous_evolution import ContinuousEvolutionEngine
from evolution.efficiency_evolution import EvolutionMetrics
from evolution.parameter_evolution import ParameterGenome, ParameterSpec


SPECS = (
    ParameterSpec(
        "gain", "unitless", 0.1, 2.0, 0.05,
        "engineering_prior", "test-only parameter interval",
    ),
)


def initial_genome():
    return ParameterGenome(
        values={"gain": 1.0},
        schema_id="test-v1",
        candidate_id="seed",
    )


def degrading_evaluator(genome):
    # Deliberately makes every later generation score worse.
    score = max(0.0, 1.0 - genome.generation * 0.1)
    return EvolutionMetrics(
        cognitive_score=score,
        biological_fidelity=score,
        stability_score=score,
        latency_ms=1.0,
        operation_count=10.0,
        peak_memory_bytes=1024.0,
    )


def make_engine(**kwargs):
    return ContinuousEvolutionEngine(
        initial_genome(),
        SPECS,
        degrading_evaluator,
        evaluation_suite_id="unit-test-v1",
        environment_fingerprint="cpu-test",
        run_id="open-ended-test",
        seed=41,
        mutation_rate=1.0,
        **kwargs,
    )


def test_evolution_advances_through_quality_regression_without_a_generation_cap():
    engine = make_engine()
    results = list(engine.run(steps=150))
    assert len(results) == 150
    assert engine.generation == 150
    assert engine.current_genome.generation == 150
    assert results[-1].candidate.metrics.cognitive_score == 0.0
    assert engine.current_genome.candidate_id == "open-ended-test:150"


def test_evolution_iterator_can_run_without_a_preconfigured_generation_limit():
    engine = make_engine()
    iterator = engine.run()
    first = next(iterator)
    second = next(iterator)
    assert first.candidate.generation == 1
    assert second.candidate.generation == 2
    iterator.close()
    assert engine.generation == 2


def test_checkpoint_resume_preserves_seed_lineage_and_next_mutation(tmp_path):
    path = tmp_path / "evolution.json"
    engine = make_engine(checkpoint_path=path)
    list(engine.run(steps=4))

    resumed = ContinuousEvolutionEngine.from_checkpoint(
        path, SPECS, degrading_evaluator
    )
    uninterrupted_next = engine.step()
    resumed_next = resumed.step()

    assert resumed.generation == engine.generation == 5
    assert resumed_next.mutation_seed == uninterrupted_next.mutation_seed
    assert dict(resumed_next.genome.values) == dict(uninterrupted_next.genome.values)
    assert resumed_next.candidate.parent_ids == uninterrupted_next.candidate.parent_ids


def test_failed_evaluation_does_not_advance_parent_or_seed():
    calls = {"count": 0}

    def evaluator(_genome):
        calls["count"] += 1
        raise RuntimeError("synthetic evaluator failure")

    engine = ContinuousEvolutionEngine(
        initial_genome(), SPECS, evaluator,
        evaluation_suite_id="unit-test-v1",
        environment_fingerprint="cpu-test",
        run_id="failed-evaluation",
        seed=9,
    )
    parent_before = engine.current_genome
    with pytest.raises(RuntimeError, match="synthetic evaluator failure"):
        engine.step()
    assert engine.current_genome is parent_before
    assert engine.generation == 0
    assert engine.next_seed == 9


def test_checkpoint_rejects_tampering(tmp_path):
    path = tmp_path / "evolution.json"
    engine = make_engine(checkpoint_path=path)
    engine.step()
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["payload"]["run"]["next_seed"] = 999
    path.write_text(json.dumps(envelope), encoding="utf-8")

    with pytest.raises(ValueError, match="integrity"):
        ContinuousEvolutionEngine.from_checkpoint(path, SPECS, degrading_evaluator)


def test_checkpoint_rejects_different_parameter_schema(tmp_path):
    path = tmp_path / "evolution.json"
    engine = make_engine(checkpoint_path=path)
    engine.step()
    different_specs = (
        ParameterSpec(
            "gain", "unitless", 0.1, 3.0, 0.05,
            "engineering_prior", "different parameter interval",
        ),
    )
    with pytest.raises(ValueError, match="parameter schema"):
        ContinuousEvolutionEngine.from_checkpoint(path, different_specs, degrading_evaluator)
