import pytest

from evolution.efficiency_evolution import (
    EvolutionArchive,
    EvolutionCandidate,
    EvolutionConstraints,
    EvolutionMetrics,
)


def candidate(candidate_id, *, cognitive=0.9, fidelity=0.9, stability=0.9,
              latency=10.0, operations=100.0, memory=1024.0, energy=None,
              generation=0, suite="suite-v1", environment="cpu-test"):
    return EvolutionCandidate(
        candidate_id=candidate_id,
        generation=generation,
        evaluation_suite_id=suite,
        environment_fingerprint=environment,
        metrics=EvolutionMetrics(
            cognitive_score=cognitive,
            biological_fidelity=fidelity,
            stability_score=stability,
            latency_ms=latency,
            operation_count=operations,
            peak_memory_bytes=memory,
            energy_joules=energy,
        ),
    )


def test_metrics_reject_invalid_values():
    with pytest.raises(ValueError):
        EvolutionMetrics(1.1, 0.9, 0.9, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        EvolutionMetrics(0.9, 0.9, 0.9, -1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        EvolutionMetrics(0.9, 0.9, 0.9, 1.0, 1.0, 1.0, float("nan"))


def test_quality_floors_reject_efficiency_gain_with_quality_regression():
    archive = EvolutionArchive(EvolutionConstraints(0.8, 0.85, 0.8))
    archive.add(candidate("baseline", latency=10.0))
    archive.add(candidate("fast-but-degraded", cognitive=0.7, latency=2.0))
    assert [item.candidate_id for item in archive.feasible_candidates()] == ["baseline"]
    assert [item.candidate_id for item in archive.pareto_front()] == ["baseline"]


def test_pareto_front_preserves_tradeoffs_and_removes_dominated_candidates():
    archive = EvolutionArchive(EvolutionConstraints(0.8, 0.8, 0.8))
    archive.add(candidate("balanced", latency=8.0, operations=80.0))
    archive.add(candidate("fast", latency=4.0, operations=100.0))
    archive.add(candidate("dominated", latency=10.0, operations=120.0))
    assert {item.candidate_id for item in archive.pareto_front()} == {"balanced", "fast"}


def test_candidates_must_share_protocol_and_environment():
    archive = EvolutionArchive(EvolutionConstraints())
    archive.add(candidate("first"))
    with pytest.raises(ValueError, match="evaluation_suite_id"):
        archive.add(candidate("other-suite", suite="suite-v2"))
    with pytest.raises(ValueError, match="environment_fingerprint"):
        archive.add(candidate("other-device", environment="mps"))


def test_energy_availability_must_match():
    archive = EvolutionArchive(EvolutionConstraints())
    archive.add(candidate("with-energy", energy=1.0))
    with pytest.raises(ValueError, match="energy_joules"):
        archive.add(candidate("without-energy"))


def test_duplicate_ids_and_deterministic_elite_selection():
    archive = EvolutionArchive(EvolutionConstraints())
    archive.add(candidate("b", latency=5.0))
    archive.add(candidate("a", latency=5.0))
    with pytest.raises(ValueError, match="duplicate"):
        archive.add(candidate("a", latency=4.0))
    assert [item.candidate_id for item in archive.select_elites(1)] == ["a"]
    assert archive.select_elites(0) == ()


def test_candidate_lineage_validation():
    with pytest.raises(ValueError):
        candidate("")
    with pytest.raises(ValueError):
        EvolutionCandidate(
            candidate_id="self",
            generation=0,
            evaluation_suite_id="suite",
            environment_fingerprint="env",
            metrics=EvolutionMetrics(0.9, 0.9, 0.9, 1.0, 1.0, 1.0),
            parent_ids=("self",),
        )
