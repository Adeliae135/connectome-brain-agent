import pytest
import torch

from evaluation.sensory_embedding_activity_profile import (
    _load_checkpoint,
    summarize_embedding_activity,
)


def test_activity_profile_reports_exact_and_near_zero_sparsity():
    embeddings = torch.tensor(
        [
            [0.0, 1e-9, -1.0, 0.1],
            [0.0, 0.5, 1e-5, -1e-5],
        ],
        dtype=torch.float32,
    )

    report = summarize_embedding_activity(
        embeddings, thresholds=(0.0, 1e-4)
    )

    assert report["sample_count"] == 2
    assert report["feature_count"] == 4
    assert report["element_count"] == 8
    assert report["activity_by_threshold"][0]["active_fraction"] == pytest.approx(0.75)
    assert report["activity_by_threshold"][0]["mean_active_features_per_sample"] == pytest.approx(3.0)
    assert report["activity_by_threshold"][1]["active_fraction"] == pytest.approx(0.375)
    assert report["activity_by_threshold"][1]["mean_active_features_per_sample"] == pytest.approx(1.5)


@pytest.mark.parametrize(
    "embeddings, error",
    [
        (torch.ones(4), TypeError),
        (torch.ones(2, 3, dtype=torch.int64), TypeError),
        (torch.empty(0, 3), ValueError),
        (torch.tensor([[float("nan")]]), ValueError),
    ],
)
def test_activity_profile_rejects_invalid_embeddings(embeddings, error):
    with pytest.raises(error):
        summarize_embedding_activity(embeddings)


@pytest.mark.parametrize("thresholds", [(), (-1.0,), (float("inf"),), (float("nan"),)])
def test_activity_profile_rejects_invalid_thresholds(thresholds):
    with pytest.raises(ValueError, match="thresholds"):
        summarize_embedding_activity(torch.ones(2, 3), thresholds=thresholds)


def test_checkpoint_loader_accepts_weights_only_training_checkpoint(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "schema_version": 1,
            "model": {"weight": torch.ones(2, 3)},
            "model_config": {"embedding_dim": 3},
            "training": {"epochs": 1},
        },
        path,
    )

    loaded = _load_checkpoint(path)

    assert loaded["schema_version"] == 1
    assert torch.equal(loaded["model"]["weight"], torch.ones(2, 3))


def test_checkpoint_loader_rejects_unknown_schema(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {"schema_version": 2, "model": {}, "model_config": {}},
        path,
    )

    with pytest.raises(ValueError, match="schema_version=1"):
        _load_checkpoint(path)
