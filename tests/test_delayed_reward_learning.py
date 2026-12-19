import pytest

from evaluation.delayed_reward_learning import (
    DelayedRewardConfig,
    LEARNERS,
    run_benchmark,
    run_trial,
)


def test_config_rejects_invalid_delay_and_episode_count():
    with pytest.raises(ValueError):
        DelayedRewardConfig(episodes=0)
    with pytest.raises(ValueError):
        DelayedRewardConfig(delay_ms=-1.0)


@pytest.mark.parametrize("learner", LEARNERS)
def test_each_learner_returns_finite_metrics(learner):
    result = run_trial(
        learner,
        DelayedRewardConfig(episodes=40, delay_ms=20.0, seed=3),
    )
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["last_100_accuracy"] <= 1.0
    assert len(result["final_weights"]) == 2
    assert all(len(row) == 2 for row in result["final_weights"])


def test_trial_is_reproducible_for_same_seed():
    config = DelayedRewardConfig(episodes=50, delay_ms=30.0, seed=11)
    first = run_trial("three_factor", config)
    second = run_trial("three_factor", config)
    assert first["accuracy"] == second["accuracy"]
    assert first["final_weights"] == second["final_weights"]


def test_benchmark_contains_all_delay_and_learner_combinations():
    result = run_benchmark(
        episodes=5, delays_ms=(0.0, 20.0), seeds=(1,),
        reward_conditions=("aligned",), distractor_probabilities=(0.0,),
    )
    assert len(result["trials"]) == 2 * len(LEARNERS)
    assert len(result["summary"]) == 2 * len(LEARNERS)



@pytest.mark.parametrize("condition", ["aligned", "shuffled", "omitted"])
def test_reward_assignment_controls_are_reported(condition):
    result = run_trial(
        "three_factor",
        DelayedRewardConfig(
            episodes=30,
            delay_ms=20.0,
            reward_condition=condition,
            distractor_probability=1.0,
            seed=5,
        ),
    )
    assert result["reward_condition"] == condition
    assert result["distractor_probability"] == 1.0
    assert result["accuracy"] >= 0.0


def test_omitted_reward_does_not_change_three_factor_weights():
    result = run_trial(
        "three_factor",
        DelayedRewardConfig(
            episodes=40,
            delay_ms=20.0,
            reward_condition="omitted",
            seed=13,
        ),
    )
    assert result["final_weights"] == [[0.5, 0.5], [0.5, 0.5]]


def test_shuffled_reward_condition_is_seed_reproducible():
    config = DelayedRewardConfig(
        episodes=80, delay_ms=30.0, reward_condition="shuffled", seed=19
    )
    first = run_trial("three_factor", config)
    second = run_trial("three_factor", config)
    assert first["final_weights"] == second["final_weights"]


def test_benchmark_sweeps_reward_and_distractor_controls():
    result = run_benchmark(
        episodes=3,
        delays_ms=(0.0,),
        seeds=(1,),
        reward_conditions=("aligned", "omitted"),
        distractor_probabilities=(0.0, 1.0),
    )
    assert len(result["trials"]) == 2 * 2 * len(LEARNERS)
    assert len(result["summary"]) == 2 * 2 * len(LEARNERS)
