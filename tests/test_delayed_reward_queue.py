import pytest
import torch

from core.delayed_reward_queue import DelayedRewardQueue


def make_queue(**kwargs):
    return DelayedRewardQueue(torch.full((1, 2), 0.5), learning_rate=0.1, **kwargs)


def test_reward_and_eligibility_join_by_trial_id_and_update_shared_weights():
    queue = make_queue()
    eligibility = torch.tensor([[0.5, 0.0]])
    queue.record_eligibility("trial-a", eligibility, current_step=0)
    queue.record_eligibility("trial-b", eligibility, current_step=0)
    first = queue.deliver_reward("trial-a", 1.0, current_step=2)
    second = queue.deliver_reward("trial-b", 1.0, current_step=2)
    assert first.applied and second.applied
    expected = 0.5 + 2 * 0.1 * 0.5 * torch.exp(torch.tensor(-2.0 / 500.0)).item()
    assert queue.weights[0, 0].item() == pytest.approx(expected)
    assert queue.pending_count == 0


def test_reward_arriving_before_eligibility_is_buffered():
    queue = make_queue()
    waiting = queue.deliver_reward("trial-a", 1.0, current_step=3)
    assert not waiting.applied
    assert waiting.status == "awaiting_eligibility"
    applied = queue.record_eligibility("trial-a", torch.tensor([[0.5, 0.0]]), current_step=5)
    assert applied.applied
    assert applied.elapsed_steps == 0
    assert queue.weights[0, 0].item() == pytest.approx(0.55)
    assert queue.pending_count == 0


def test_eligibility_decays_until_reward_delivery():
    queue = make_queue(tau_eligibility_ms=100.0, dt_ms=10.0)
    queue.record_eligibility("trial-a", torch.tensor([[1.0, 0.0]]), current_step=0)
    result = queue.deliver_reward("trial-a", 1.0, current_step=10)
    expected = 0.5 + 0.1 * torch.exp(torch.tensor(-1.0)).item()
    assert queue.weights[0, 0].item() == pytest.approx(expected)
    assert result.elapsed_steps == 10


def test_delayed_updates_never_overwrite_newer_shared_weight_updates():
    queue = make_queue()
    eligibility = torch.tensor([[0.5, 0.0]])
    queue.record_eligibility("older", eligibility, current_step=0)
    queue.record_eligibility("newer", eligibility, current_step=0)
    queue.deliver_reward("older", 1.0, current_step=1)
    after_first = queue.weights.clone()
    queue.deliver_reward("newer", 1.0, current_step=1)
    assert queue.weights[0, 0].item() > after_first[0, 0].item()
    expected = 0.5 + 2 * 0.1 * 0.5 * torch.exp(torch.tensor(-1.0 / 500.0)).item()
    assert queue.weights[0, 0].item() == pytest.approx(expected)


def test_duplicate_or_completed_trial_events_are_rejected():
    queue = make_queue()
    queue.record_eligibility("trial", torch.ones((1, 2)), current_step=0)
    queue.deliver_reward("trial", 1.0, current_step=1)
    with pytest.raises(ValueError):
        queue.deliver_reward("trial", 1.0, current_step=2)
    with pytest.raises(ValueError):
        queue.record_eligibility("trial", torch.ones((1, 2)), current_step=2)


def test_invalid_shapes_and_non_finite_modulators_are_rejected():
    queue = make_queue()
    with pytest.raises(ValueError):
        queue.record_eligibility("trial", torch.ones((2, 2)), current_step=0)
    with pytest.raises(ValueError):
        queue.deliver_reward("trial", float("nan"), current_step=0)


def test_pending_queue_limit_is_enforced():
    queue = make_queue(max_pending=1)
    queue.record_eligibility("first", torch.ones((1, 2)), current_step=0)
    with pytest.raises(RuntimeError):
        queue.record_eligibility("second", torch.ones((1, 2)), current_step=0)
