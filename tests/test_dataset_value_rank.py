from data.empirical.public_datasets.value_rank import rank_datasets, score_dataset


def record(**overrides):
    value = {
        "dataset_id": "mouse-test",
        "display_name": "Mouse physiology",
        "species": ["mouse"],
        "brain_regions": ["VISp"],
        "spatial_scale": "micro",
        "modalities": ["electrophysiology", "patch clamp"],
        "data_types": ["intracellular voltage traces", "stimulus protocols", "spike trains"],
        "simulator_roles": ["neuron model parameter fitting", "electrophysiology validation"],
        "temporal_resolution": {"available": True, "description": "measured"},
        "priority": "high",
        "license": {"status": "verify_per_release"},
        "integration_status": "metadata_registered",
        "limitations": ["single region sample"],
    }
    value.update(overrides)
    return value


def test_dynamics_score_uses_explicit_metadata_and_explains_evidence():
    result = score_dataset(record(), "neuron_dynamics")
    assert result["score"] > 70
    assert result["matched_evidence"]["modalities"]
    assert result["license_review_required"] is True
    assert "not a measure" in result["score_interpretation"]


def test_unrelated_dataset_scores_lower_than_dynamics_dataset():
    unrelated = record(
        modalities=["postmortem gene expression"],
        data_types=["gene expression measurements"],
        simulator_roles=["molecular priors"],
        temporal_resolution={"available": False, "description": "static"},
    )
    assert score_dataset(record(), "neuron_dynamics")["score"] > score_dataset(
        unrelated, "neuron_dynamics"
    )["score"]


def test_rank_filters_species_and_spatial_scale_without_merging():
    records = [
        record(),
        record(dataset_id="human-test", species=["human"]),
        record(dataset_id="macro-test", spatial_scale="macro"),
    ]
    report = rank_datasets(records, target="neuron_dynamics", species="mouse", spatial_scale="micro")
    assert report["ranking_count"] == 1
    assert report["ranking"][0]["dataset_id"] == "mouse-test"


def test_size_efficiency_is_not_fabricated_when_size_is_missing():
    result = score_dataset(record(), "neuron_dynamics")
    assert result["size_bytes"] is None
    assert result["value_per_gb"] is None
    assert result["size_unknown"] is True


def test_size_efficiency_uses_decimal_gb_only_when_known():
    result = score_dataset(record(size=2_000_000_000), "neuron_dynamics")
    assert result["value_per_gb"] is not None
    assert result["size_bytes"] == 2_000_000_000


def test_unknown_target_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        score_dataset(record(), "consciousness")

def test_value_per_gb_ranking_puts_known_size_before_unknown_size():
    small = record(dataset_id="small", size=1_000_000_000)
    unknown = record(dataset_id="unknown")
    report = rank_datasets(
        [unknown, small],
        target="neuron_dynamics",
        rank_by="value_per_gb",
    )
    assert report["rank_by"] == "value_per_gb"
    assert report["ranking"][0]["dataset_id"] == "small"
    assert report["ranking"][1]["dataset_id"] == "unknown"


def test_invalid_ranking_mode_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        rank_datasets([record()], target="neuron_dynamics", rank_by="downloaded_gb")
