import torch

from evaluation.delayed_reward_associative_learning import (
    BLOCK_STEPS, CONDITIONS, REWARD_TICKS, training_protocol, run,
)


def test_matched_stimuli_and_counterbalanced_reward_controls():
    drive, reward, episodes = training_protocol(4)
    assert drive.shape[1] == len(CONDITIONS)
    assert torch.equal(drive, drive[:, :1].expand_as(drive))
    assert torch.equal(drive[:, :, 0].sum(0), drive[:, :, 1].sum(0))
    assert reward[:, 0].count_nonzero() == 0
    assert (reward[:, 1:] != 0).sum(0).tolist() == [8,8,8,8]
    assert reward.sum(0).tolist() == [0.,0.,0.,0.,0.]
    assert torch.equal(reward[:, 1], -reward[:, 4])
    assert [episode["cue"] for episode in episodes] == [0,1,1,0,0,1,1,0]
    for i, episode in enumerate(episodes):
        for col, tick in enumerate(REWARD_TICKS, start=1):
            assert reward[i*BLOCK_STEPS + tick,col] == (1. if episode["cue"] == 0 else -1.)
            assert drive[i*BLOCK_STEPS + tick].count_nonzero() == 0


def test_quick_report_is_non_accepting_and_frozen():
    result = run(quick=True)
    assert result["acceptance"] == "not_evaluated_quick"
    assert result["results"]["zero_reward"]["weights_nS"] == [.5,.5]
    assert set(result["results"]) == set(CONDITIONS)
    assert not result["protocol"]["test_teacher"]
    assert not result["protocol"]["test_reward"]
    assert not result["protocol"]["test_plasticity"]


def test_full_heldout_delay_and_reversal_controls():
    report = run()
    assert report["acceptance"] == "passed"
    assert report["accuracy_gain_vs_zero_reward"] >= .25
    assert report["reversed_control_prefers_b"]
    assert report["long_delay_control"]
    assert report["delay_order"]
    for result in report["results"].values():
        assert sum(result[k] for k in ("tp","tn","fp","fn")) == 32
