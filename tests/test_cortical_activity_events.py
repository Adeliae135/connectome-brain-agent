import pytest
import torch

from core.connectome_moe import H01MicroExpert
from core.cortical_activity_events import ThresholdActivitySpikeEncoder


def make_expert():
    torch.manual_seed(11)
    mask = torch.ones(4, 4)
    mask[0, 3] = 0
    return H01MicroExpert(4, mask, use_ternary=False)


def test_forward_with_activity_preserves_normal_forward_output():
    expert = make_expert().eval()
    x = torch.tensor([[0.2, -0.4, 0.0, 0.8]])

    expected = expert(x)
    output, pre_activity, post_activity = expert.forward_with_activity(x)

    assert torch.equal(output, expected)
    assert torch.equal(pre_activity, x)
    assert output.shape == x.shape
    assert post_activity.shape == x.shape


def test_activity_encoder_emits_deterministic_magnitude_events():
    encoder = ThresholdActivitySpikeEncoder(threshold=0.25)
    pre = torch.tensor([[0.1, -0.3, 0.25, 0.0]])
    post = torch.tensor([[-0.5, 0.2, 0.0, 0.25]])

    events = encoder.encode(pre, post)

    assert torch.equal(
        events.pre_spikes,
        torch.tensor([[False, True, True, False]]),
    )
    assert torch.equal(
        events.post_spikes,
        torch.tensor([[True, False, False, True]]),
    )
    assert events.pre_spikes.dtype == torch.bool
    assert events.post_spikes.dtype == torch.bool


def test_activity_encoder_rejects_nonfinite_and_mismatched_inputs():
    encoder = ThresholdActivitySpikeEncoder()
    valid = torch.zeros((1, 4))

    with pytest.raises(ValueError, match="finite"):
        encoder.encode(valid, torch.tensor([[0.0, 0.0, float("nan"), 0.0]]))
    with pytest.raises(ValueError, match="shapes"):
        encoder.encode(valid, torch.zeros((2, 4)))


def test_activity_encoder_validates_threshold():
    with pytest.raises(ValueError, match="non-negative"):
        ThresholdActivitySpikeEncoder(threshold=-0.1)
