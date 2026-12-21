import pytest

from evaluation.concurrent_delayed_reward import (
    ConcurrentRewardConfig,
    run_concurrent_benchmark,
    run_concurrent_trial,
)


def test_concurrent_aligned_trial_rewards_are_all_applied():
    result = run_concurrent_trial(ConcurrentRewardConfig(
        episodes=30, delay_steps=5, reward_condition="aligned", seed=3
    ))
    assert result["scheduled_reward_events"] == 30
    assert result["applied_updates"] == 30
    assert result["pending_at_end"] == 0
    assert 0 <= result["accuracy"] <= 1


def test_permuted_reward_mapping_is_deterministic_and_updates_all_trials():
    config = ConcurrentRewardConfig(episodes=20, delay_steps=3, reward_condition="permuted", seed=11)
    first = run_concurrent_trial(config)
    second = run_concurrent_trial(config)
    assert first["final_weights"] == second["final_weights"]
    assert first["applied_updates"] == 20
    assert first["pending_at_end"] == 0
    assert first["trial_id_mapping"] == "seeded_derangement_cycle"


def test_omitted_rewards_do_not_change_weights_or_grow_queue():
    result = run_concurrent_trial(ConcurrentRewardConfig(
        episodes=25, delay_steps=5, reward_condition="omitted", seed=7
    ))
    assert result["final_weights"] == [[0.5, 0.5], [0.5, 0.5]]
    assert result["applied_updates"] == 0
    assert result["pending_at_end"] == 0


def test_overlapping_trials_are_reflected_in_pending_queue_peak():
    result = run_concurrent_trial(ConcurrentRewardConfig(
        episodes=30, delay_steps=8, inter_episode_steps=1, seed=5
    ))
    assert result["peak_pending"] > 1
    assert result["pending_at_end"] == 0


def test_concurrent_benchmark_sweeps_all_dimensions():
    result = run_concurrent_benchmark(
        episodes=5,
        delays_steps=(0, 2),
        seeds=(1,),
        reward_conditions=("aligned", "omitted"),
        distractor_probabilities=(0.0, 1.0),
    )
    assert len(result["trials"]) == 2 * 2 * 2
    assert len(result["summary"]) == 2 * 2 * 2


def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        ConcurrentRewardConfig(episodes=0)
    with pytest.raises(ValueError):
        ConcurrentRewardConfig(delay_steps=-1)
    with pytest.raises(ValueError):
        ConcurrentRewardConfig(reward_condition="shuffled")
