import copy

import pytest
import torch
from torch import nn

from evolution.efficiency_evolution import EvolutionMetrics
from evolution.module_evolution import ModuleParameterEvolutionSession, ModuleParameterTarget
from evolution.parameter_evolution import ParameterSpec


class TinyEvolvingModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.linear = nn.Linear(2, 1)


SPECS = (
    ParameterSpec(
        "gain", "unitless", 0.1, 2.0, 0.2,
        "engineering_prior", "test-only scalar model parameter",
    ),
)


def metrics(score):
    normalized = min(1.0, max(0.0, float(score)))
    return EvolutionMetrics(
        cognitive_score=normalized,
        biological_fidelity=normalized,
        stability_score=normalized,
        latency_ms=1.0,
        operation_count=10.0,
        peak_memory_bytes=1024.0,
    )


def test_module_session_applies_genome_to_candidate_model_and_advances_parent():
    original = TinyEvolvingModule()
    original_gain = original.gain.detach().clone()
    seen = []

    def evaluator(candidate):
        seen.append(candidate)
        return metrics(float(candidate.gain.detach().item()))

    session = ModuleParameterEvolutionSession(
        original, SPECS, evaluator,
        evaluation_suite_id="module-smoke",
        environment_fingerprint="cpu",
        run_id="module-run",
        seed=4,
        mutation_rate=1.0,
    )
    result = session.step()

    assert session.generation == 1
    assert result.genome.values["gain"] == pytest.approx(
        float(session.model.gain.detach().item())
    )
    assert len(seen) == 1
    assert seen[0] is session.model
    assert torch.equal(original.gain.detach(), original_gain)
    assert session.model is not original
    assert not torch.equal(session.model.gain.detach(), original_gain)


def test_module_session_keeps_regressed_candidate_as_next_parent():
    calls = {"count": 0}

    def evaluator(candidate):
        calls["count"] += 1
        return metrics(1.0 if calls["count"] == 1 else 0.0)

    session = ModuleParameterEvolutionSession(
        TinyEvolvingModule(), SPECS, evaluator,
        evaluation_suite_id="regression-allowed",
        environment_fingerprint="cpu",
        run_id="regression-run",
        seed=12,
        mutation_rate=1.0,
    )
    first = session.step()
    second = session.step()

    assert first.candidate.metrics.cognitive_score == 1.0
    assert second.candidate.metrics.cognitive_score == 0.0
    assert second.candidate.parent_ids == (first.candidate.candidate_id,)
    assert session.generation == 2


def test_module_session_does_not_advance_when_evaluation_fails():
    def evaluator(_candidate):
        raise RuntimeError("evaluation failed")

    session = ModuleParameterEvolutionSession(
        TinyEvolvingModule(), SPECS, evaluator,
        evaluation_suite_id="failure",
        environment_fingerprint="cpu",
        run_id="failure-run",
        seed=2,
        mutation_rate=1.0,
    )
    before = copy.deepcopy(session.model.state_dict())

    with pytest.raises(RuntimeError, match="evaluation failed"):
        session.step()

    assert session.generation == 0
    for key, value in before.items():
        assert torch.equal(session.model.state_dict()[key], value)


def test_module_session_checkpoint_resume_requires_matching_restored_model(tmp_path):
    path = tmp_path / "evolution.json"

    def evaluator(candidate):
        return metrics(float(candidate.gain.detach().item()))

    session = ModuleParameterEvolutionSession(
        TinyEvolvingModule(), SPECS, evaluator,
        evaluation_suite_id="resume",
        environment_fingerprint="cpu",
        run_id="resume-run",
        seed=6,
        mutation_rate=1.0,
        checkpoint_path=str(path),
    )
    session.step()
    session.step()

    restored = ModuleParameterEvolutionSession.from_checkpoint(
        copy.deepcopy(session.model), SPECS, evaluator, str(path)
    )
    assert restored.generation == 2
    expected_next = session.step()
    actual_next = restored.step()
    assert actual_next.mutation_seed == expected_next.mutation_seed
    assert dict(actual_next.genome.values) == dict(expected_next.genome.values)


def test_module_session_rejects_missing_or_non_scalar_parameter():
    model = TinyEvolvingModule()
    with pytest.raises(ValueError, match="no named parameter"):
        ModuleParameterEvolutionSession.genome_from_model(
            model,
            (ParameterSpec(
                "missing", "unitless", 0.1, 2.0, 0.1,
                "engineering_prior", "test",
            ),),
        )
    with pytest.raises(ValueError, match="explicit element index"):
        ModuleParameterEvolutionSession.genome_from_model(
            model,
            (ParameterSpec(
                "linear.weight", "unitless", 0.1, 2.0, 0.1,
                "engineering_prior", "test",
            ),),
        )



def test_module_session_evolves_an_indexed_element_of_a_real_weight_tensor():
    model = TinyEvolvingModule()
    original_weight = model.linear.weight.detach().clone()
    spec = ParameterSpec(
        "selected_weight", "unitless", -2.0, 2.0, 0.5,
        "engineering_prior", "test-only selected weight element",
    )
    target = ModuleParameterTarget(
        gene_name="selected_weight",
        parameter_name="linear.weight",
        index=(0, 0),
    )

    session = ModuleParameterEvolutionSession(
        model,
        (spec,),
        lambda candidate: metrics(float(candidate.linear.weight[0, 0].detach().item())),
        evaluation_suite_id="indexed-weight",
        environment_fingerprint="cpu",
        run_id="indexed-weight-run",
        seed=5,
        mutation_rate=1.0,
        targets=(target,),
    )
    result = session.step()

    assert result.genome.values["selected_weight"] == pytest.approx(
        float(session.model.linear.weight[0, 0].detach().item())
    )
    assert not torch.equal(session.model.linear.weight[0, 0], original_weight[0, 0])
    assert torch.equal(session.model.linear.weight[0, 1:], original_weight[0, 1:])
    assert torch.equal(session.model.linear.bias, model.linear.bias)


def test_module_checkpoint_resume_rejects_different_parameter_element_binding(tmp_path):
    path = tmp_path / "evolution.json"
    model = TinyEvolvingModule()
    spec = ParameterSpec(
        "selected_weight", "unitless", -2.0, 2.0, 0.5,
        "engineering_prior", "test-only selected weight element",
    )
    target = ModuleParameterTarget("selected_weight", "linear.weight", (0, 0))
    evaluator = lambda candidate: metrics(float(candidate.linear.weight[0, 0].detach().item()))
    session = ModuleParameterEvolutionSession(
        model, (spec,), evaluator,
        evaluation_suite_id="indexed-resume",
        environment_fingerprint="cpu",
        run_id="indexed-resume-run",
        seed=5,
        mutation_rate=1.0,
        checkpoint_path=str(path),
        targets=(target,),
    )
    session.step()

    wrong_target = ModuleParameterTarget("selected_weight", "linear.weight", (0, 1))
    with pytest.raises(ValueError, match="schema"):
        ModuleParameterEvolutionSession.from_checkpoint(
            copy.deepcopy(session.model),
            (spec,),
            evaluator,
            str(path),
            targets=(wrong_target,),
        )
