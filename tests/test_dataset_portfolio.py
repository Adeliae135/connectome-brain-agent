from data.empirical.public_datasets.portfolio import select_complementary_portfolio


def rec(dataset_id, *, species=("mouse",), modalities=None, data_types=None,
        roles=None, size=1_000_000_000, scale="micro", temporal=True):
    return {
        "dataset_id": dataset_id,
        "display_name": dataset_id,
        "species": list(species),
        "brain_regions": ["VISp"],
        "spatial_scale": scale,
        "modalities": modalities or ["electrophysiology", "patch clamp"],
        "data_types": data_types or ["intracellular voltage traces", "spike trains"],
        "simulator_roles": roles or ["neuron model parameter fitting"],
        "temporal_resolution": {"available": temporal},
        "size_bytes": size,
        "license": {"status": "verify_per_release"},
        "integration_status": "metadata_registered",
        "limitations": [],
    }


def test_portfolio_prefers_complementary_evidence_over_duplicate_records():
    records = [
        rec("a", modalities=["electrophysiology"], data_types=["intracellular voltage traces"]),
        rec("b", modalities=["patch clamp"], data_types=["spike trains"]),
        rec("c", modalities=["electrophysiology"], data_types=["intracellular voltage traces"]),
    ]
    report = select_complementary_portfolio(
        records, target="neuron_dynamics", species="mouse", max_datasets=2
    )
    assert report["selected_count"] == 2
    assert {item["dataset_id"] for item in report["selection_order"]} == {"a", "b"}
    assert report["portfolio_coverage_score"] >= 50


def test_mixed_species_records_are_not_pooled_into_single_species_portfolio():
    records = [
        rec("mouse", species=("mouse",)),
        rec("mixed", species=("mouse", "human")),
        rec("human", species=("human",)),
    ]
    report = select_complementary_portfolio(
        records, target="neuron_dynamics", species="mouse"
    )
    assert [item["dataset_id"] for item in report["selection_order"]] == ["mouse"]
    assert report["rejected_counts"]["species_mismatch_or_mixed"] == 2


def test_hard_budget_rejects_unknown_sizes_and_excess_files():
    records = [
        rec("unknown", size=None),
        rec("too-large", size=3_000_000_000),
        rec("fits", size=1_000_000_000),
    ]
    report = select_complementary_portfolio(
        records, target="neuron_dynamics", species="mouse",
        max_total_bytes=2_000_000_000,
    )
    assert [item["dataset_id"] for item in report["selection_order"]] == ["fits"]
    assert report["rejected_counts"]["unknown_size_under_budget"] == 1
    assert report["selected_total_bytes"] == 1_000_000_000


def test_unknown_size_without_hard_budget_is_explicitly_reported():
    report = select_complementary_portfolio(
        [rec("unknown", size=None)],
        target="neuron_dynamics", species="mouse",
    )
    assert report["selected_count"] == 1
    assert report["selected_total_bytes"] is None


def test_species_is_mandatory_and_invalid_budget_rejected():
    import pytest
    records = [rec("a")]
    with pytest.raises(ValueError):
        select_complementary_portfolio(records, target="neuron_dynamics", species="")
    with pytest.raises(ValueError):
        select_complementary_portfolio(
            records, target="neuron_dynamics", species="mouse", max_total_bytes=-1
        )


def test_spatial_scale_filter_is_applied_before_complementarity_selection():
    records = [rec("micro"), rec("macro", scale="macro")]
    report = select_complementary_portfolio(
        records, target="neuron_dynamics", species="mouse", spatial_scale="micro"
    )
    assert [item["dataset_id"] for item in report["selection_order"]] == ["micro"]
    assert report["rejected_counts"]["spatial_scale_mismatch"] == 1

def test_verified_size_overrides_are_validated_and_applied():
    import pytest
    from data.empirical.public_datasets.portfolio import apply_size_overrides

    records = [rec("a"), rec("b")]
    updated = apply_size_overrides(records, {"a": 1234})
    assert updated[0]["size_bytes"] == 1234
    assert updated[1]["size_bytes"] == 1_000_000_000
    with pytest.raises(ValueError):
        apply_size_overrides(records, {"missing": 100})
    with pytest.raises(ValueError):
        apply_size_overrides(records, {"a": True})
