import json

import pytest

from data.brain_data_registry import (
    filter_datasets,
    load_registry,
    summarize_registry,
    validate_registry,
)


def test_bundled_registry_is_valid_and_has_unique_ids():
    registry = load_registry()
    assert validate_registry(registry) == []
    ids = [item["dataset_id"] for item in registry["datasets"]]
    assert len(ids) == len(set(ids))


def test_registry_keeps_species_separate():
    registry = load_registry()
    human = filter_datasets(registry, species="human")
    mouse = filter_datasets(registry, species="mouse")
    assert human
    assert mouse
    assert all("human" in item["species"] for item in human)
    assert all("mouse" in item["species"] for item in mouse)


def test_modality_and_priority_filters_are_case_insensitive_for_modality():
    registry = load_registry()
    records = filter_datasets(registry, modality="ELECTROPHYSIOLOGY", priority="critical")
    assert records
    assert all("electrophysiology" in [m.lower() for m in item["modalities"]] for item in records)
    assert all(item["priority"] == "critical" for item in records)


def test_summary_exposes_temporal_and_license_gaps():
    summary = summarize_registry(load_registry())
    assert summary["dataset_records"] >= 7
    assert summary["time_resolved_records"] >= 3
    registry = load_registry()
    verified = sum(
        item["license"]["status"] == "verified_for_release"
        for item in registry["datasets"]
    )
    assert summary["records_requiring_license_review"] == summary["dataset_records"] - verified
    assert 0 < summary["records_requiring_license_review"] <= summary["dataset_records"]


def test_validation_rejects_duplicate_ids_and_invalid_scale():
    registry = load_registry()
    duplicate = json.loads(json.dumps(registry))
    duplicate["datasets"].append(dict(duplicate["datasets"][0]))
    duplicate["datasets"][-1]["spatial_scale"] = "whole-brain-synapse"
    errors = validate_registry(duplicate)
    assert any("duplicate dataset_id" in error for error in errors)
    assert any("spatial_scale is invalid" in error for error in errors)


def test_load_registry_rejects_malformed_json(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_registry(path)


def test_filter_can_find_unselected_dandi_catalog():
    registry = load_registry()
    records = filter_datasets(
        registry,
        integration_status="catalog_registered_no_dataset_selected",
    )
    assert [item["dataset_id"] for item in records] == ["dandi-archive-catalog"]


def test_verified_human_pilot_not_claimed_as_integrated():
    records=filter_datasets(load_registry(),integration_status="acquired_verified_not_integrated")
    assert {x["dataset_id"] for x in records}=={"dandi-000288-human-patchseq", "dandi-000337-human-neocortical-patchseq", "allen-brain-cell-atlas-human-whole-brain", "neuromorpho-human-allen-cng-pilot", "allen-human-l1-processed-patchseq-multimodal", "dandi-000630-human-l1-patchseq-raw", "dandi-001625-human-patchseq", "dandi-000142-human-patchseq", "dandi-000469-human-sternberg-working-memory", "allen-synphys-human-mouse", "flywire-shiu-v783-author-model", "osf-yw5vf-human-aal-probabilistic-tractography", "fish1-static-ten-hmi-analysis", "hemibrain-v12-traced-adjacencies"}
    flywire=next(x for x in records if x["dataset_id"]=="flywire-shiu-v783-author-model")
    assert flywire["species"]==["Drosophila melanogaster"]
    records=[x for x in records if x["dataset_id"]=="dandi-000288-human-patchseq"]
    assert records[0]["species"]==["human"]
    assert records[0]["pilot_acquisition"]["candidate_one_second_pulses"]==116
    assert records[0]["source_release"]=="0.260825.1705"


def test_independent_human_acquisition_record_keeps_failed_transfer_visible():
    records=filter_datasets(load_registry(),integration_status="acquired_verified_not_integrated")
    record=next(x for x in records if x["dataset_id"]=="dandi-000288-human-patchseq")
    independent=record["independent_acquisition"]
    assert independent["selected_assets"]==3
    assert independent["current_clamp_pairs"]+independent["voltage_clamp_pairs"]==142
    assert independent["independent_criteria_passed"]==0

def test_additional_human_release_preserves_rejections():
    records=filter_datasets(load_registry(),integration_status="acquired_verified_not_integrated")
    record=next(x for x in records if x["dataset_id"]=="dandi-000337-human-neocortical-patchseq")
    pilot=record["pilot_acquisition"]
    assert record["source_release"]=="0.260917.2218"
    assert pilot["current_clamp_pairs"]+pilot["voltage_clamp_pairs"]+pilot["rejected_pairs"]==pilot["clamp_pair_inventory"]==393
    assert pilot["candidate_one_second_pulses"]==107

def test_human_taxonomy_scope_is_bounded():
    record=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="allen-brain-cell-atlas-human-whole-brain")
    assert record["license"]["label"]=="CC-BY-NC-4.0"
    assert record["integration_status"]=="acquired_verified_not_integrated"
    taxonomy=record["taxonomy_acquisition"]
    assert taxonomy["membership_rows"]==4*taxonomy["subclusters"]
    assert taxonomy["term_rows"]==sum(taxonomy[x] for x in ("superclusters","clusters","subclusters","neurotransmitter_terms"))
    assert taxonomy["source_assigned_nuclei"]==3369219

def test_morphology_pilot_keeps_archive_and_geometry_separate():
    registry=load_registry()
    records={x["dataset_id"]:x for x in registry["datasets"]}
    assert records["neuromorpho-archive"]["integration_status"]=="metadata_registered"
    r=records["neuromorpho-human-allen-cng-pilot"]
    assert r["species"]==["human"] and r["integration_status"]=="acquired_verified_not_integrated"
    pilot=r["morphology_acquisition"]
    assert pilot["nodes"]-pilot["files_verified"]==pilot["edges"]==47096

def test_human_multimodal_linkage_counts_are_not_integration_claims():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="allen-human-l1-processed-patchseq-multimodal")
    assert r["integration_status"]=="acquired_verified_not_integrated"
    m=r["multimodal_acquisition"]
    assert m["exact_sample_and_specimen_matches"]+m["strict_unmatched"]==m["strict_rows"]
    assert m["exact_sample_and_specimen_matches"]+m["expression_not_in_strict"]==m["expression_samples"]
    assert m["gene_features"]*m["exact_sample_and_specimen_matches"]==m["matched_expression_values"]
    assert m["matched_qc_ephys_and_morphology"]==46

def test_additional_human_passive_calibration_keeps_negative_results():
    record=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000337-human-neocortical-patchseq")
    cal=record["exploratory_passive_calibration"]
    assert record["integration_status"]=="acquired_verified_not_integrated"
    assert cal["cells_passing"]+cal["cells_failing"]+cal["cells_insufficient"]==4
    assert cal["negative_candidates"]-cal["negative_quality_rejections"]==cal["eligible_negative_sweeps"]==22
    assert cal["train_sweeps"]+cal["heldout_sweeps"]==22
    assert cal["heldout_levels_passing"]==4 < cal["heldout_levels_observed"]==6 < cal["heldout_levels_predeclared"]==7

def test_additional_human_active_preflight_does_not_claim_fitting():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000337-human-neocortical-patchseq")
    a=r["exploratory_active_preflight"]
    assert a["optimizer_executed"] is False
    assert a["status"]=="insufficient_quality_after_locked_split"
    assert a["positive_candidates"]==a["out_of_range"]+a["quality_rejected"]+a["accepted_train_levels"]+a["accepted_heldout_levels"]
    assert r["integration_status"]=="acquired_verified_not_integrated"

def test_human_l1_raw_pilot_distinguishes_active_eligibility_from_fit():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000630-human-l1-patchseq-raw")
    a=r["pilot_acquisition"];c=r["exploratory_calibration"]
    assert a["current_clamp_pairs"]+a["voltage_clamp_pairs"]+a["rejected_pairs"]==295
    assert c["passive_cells_passing"]==4 and c["passive_cells_insufficient"]==2
    assert c["active_preflight_eligible_cells"]==4 and c["active_fit_executed"] is True
    f=r["exploratory_active_calibration"]
    assert f["active_cells_fitted"]==c["active_preflight_eligible_cells"]==4
    assert f["active_cells_passing"]==0 and f["active_cells_failing"]==4
    assert f["passive_ineligible_cells"]==2
    assert f["train_positive_sweeps"]+f["heldout_positive_sweeps"]==27
    assert f["cells_with_count_gain_vs_both_baselines"]==3
    assert f["heldout_sweeps_passing_all_criteria"]==0 and f["model_promotion"] is False
    assert r["integration_status"]=="acquired_verified_not_integrated"


def test_disjoint_l1_voltage_comparison_keeps_failures_visible():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000630-human-l1-patchseq-raw")
    v=r["disjoint_voltage_comparison"]
    assert v["current_clamp_pairs"]+v["voltage_clamp_pairs"]+v["rejected_pairs"]==v["clamp_pair_inventory"]==292
    assert v["passive_cells_passing"]+v["passive_cells_insufficient"]==v["selected_assets"]==6
    assert v["active_cells_compared"]+v["active_splits_insufficient"]==v["passive_cells_passing"]==4
    assert v["cells_with_lower_voltage_rmse_vs_count_only"]==3
    assert v["count_only_cells_passing"]==v["voltage_aware_cells_passing"]==0
    assert v["model_promotion"] is False
    assert r["integration_status"]=="acquired_verified_not_integrated"


def test_prospective_acquisition_and_metadata_only_scope():
    records = {r["dataset_id"]: r for r in load_registry()["datasets"]}
    r = records["dandi-001625-human-patchseq"]
    a, c = r["pilot_acquisition"], r["prospective_calibration"]
    assert r["source_release"] == "0.251020.1639"
    assert a["current_clamp_pairs"] + a["voltage_clamp_pairs"] + a["rejected_pairs"] == a["clamp_pair_inventory"] == 530
    assert a["negative_candidates"] + a["positive_candidates"] == a["candidate_one_second_pulses"] == 20
    assert c["cells_passive_insufficient"] == a["verified_assets"] == 6
    assert c["cells_active_compared"] == 0 and c["optimizer_executed"] is False
    assert c["model_promotion"] is False
    next_source = records["dandi-000636-human-acute-interneuron-patchseq"]
    assert next_source["integration_status"] == "metadata_registered"
    assert "pilot_acquisition" not in next_source


def test_prospective_l1_inward_results_include_failures():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000630-human-l1-patchseq-raw")
    a=r["prospective_inward_comparison"]
    assert a["current_clamp_pairs"]+a["voltage_clamp_pairs"]+a["rejected_pairs"]==a["clamp_pair_inventory"]==391
    assert a["selected_assets"]==a["verified_assets"]==5
    assert a["passive_cells_passing"]+a["passive_cells_insufficient"]==5
    assert a["active_cells_compared"]==4 and a["heldout_positive_sweeps"]==11
    assert a["voltage_adex_cells_passing"]==a["persistent_inward_cells_passing"]==0
    assert a["spiking_heldout_sweeps"]==8 and a["spiking_heldout_sweeps_passing_event_f1"]==0
    assert a["persistent_inward_cell_mean_rmse_mV"]<a["voltage_adex_cell_mean_rmse_mV"]
    assert a["persistent_inward_cell_mean_event_f1"]<a["voltage_adex_cell_mean_event_f1"]
    assert a["model_promotion"] is False and r["integration_status"]=="acquired_verified_not_integrated"


def test_dual_adaptation_actual_negative_result():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000630-human-l1-patchseq-raw")
    a=r["dual_adaptation_comparison"]
    assert a["current_clamp_pairs"]+a["voltage_clamp_pairs"]+a["rejected_pairs"]==a["clamp_pair_inventory"]==411
    assert a["verified_assets"]==a["selected_assets"]==5
    assert a["passive_cells_passing"]+a["passive_cells_insufficient"]==5
    assert a["active_cells_compared"]+a["active_splits_insufficient"]==a["passive_cells_passing"]==4
    assert a["voltage_adex_cells_passing"]==a["dual_adaptation_cells_passing"]==0
    assert a["dual_adaptation_cell_mean_rmse_mV"]>a["voltage_adex_cell_mean_rmse_mV"]
    assert a["dual_adaptation_cell_mean_count_error"]>a["voltage_adex_cell_mean_count_error"]
    assert a["model_promotion"] is False and r["integration_status"]=="acquired_verified_not_integrated"


def test_count_distribution_comparison_preserves_small_sample_limits():
    r=next(x for x in load_registry()["datasets"] if x["dataset_id"]=="dandi-000630-human-l1-patchseq-raw")
    a=r["count_distribution_comparison"]
    assert a["current_clamp_pairs"]+a["voltage_clamp_pairs"]+a["rejected_pairs"]==a["clamp_pair_inventory"]==588
    assert a["verified_assets"]==a["selected_assets"]==6
    assert a["passive_cells_passing"]+a["passive_cells_failing"]+a["passive_cells_insufficient"]==6
    assert a["active_cells_compared"]+a["active_splits_insufficient"]==a["passive_cells_passing"]==3
    assert a["active_cells_compared"]==a["repeated_heldout_levels"]==1
    assert a["training_residual_any_spike_brier"]<a["deterministic_any_spike_brier"]
    assert a["training_residual_count_crps"]>a["deterministic_count_crps"]
    assert a["model_promotion"] is False


def test_new_human_patchseq_000142_raw_evidence():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000142-human-patchseq")
    a = r["pilot_acquisition"]
    assert r["source_release"] == "0.211007.1926"
    assert r["integration_status"] == "acquired_verified_not_integrated"
    assert a["selected_assets"] == a["verified_assets"] == 5
    assert a["current_clamp_pairs"] + a["voltage_clamp_pairs"] + a["rejected_pairs"] == a["clamp_pair_inventory"] == 360
    assert a["negative_candidates"] + a["positive_candidates"] == a["candidate_one_second_pulses"] == 102
    assert a["paired_samples"] == 80511016 and a["bytes"] == 228202999


def test_human_000142_calibration_preserves_negative_results():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000142-human-patchseq")
    a = r["prospective_calibration"]
    assert a["cells_passive_passing"] + a["cells_passive_insufficient"] == 5
    assert a["cells_active_compared"] == 2 and a["deterministic_active_passing"] == 0
    assert a["heldout_positive_sweeps"] == 3 and a["spiking_heldout_sweeps"] == 2
    assert a["spiking_heldout_sweeps_passing_event_f1"] == 0 and a["model_promotion"] is False


def test_human_functional_sources_metadata_and_raw_distinct():
    records = {r["dataset_id"]: r for r in load_registry()["datasets"]}
    a = records["human-intracranial-ajile12-dandi-000055"]
    b = records["dandi-000469-human-sternberg-working-memory"]
    assert a["integration_status"] == "metadata_registered"
    assert a["metadata_verification"]["raw_bytes_downloaded"] == 0
    assert b["integration_status"] == "acquired_verified_not_integrated"
    p = b["pilot_acquisition"]
    assert p["verified_assets"] == 2 and p["bytes"] == 86922496
    assert p["valid_units"] == 27 and p["valid_spike_timestamps"] == 39869 and p["valid_trials"] == 243
    assert p["model_promotion"] is False


def test_ajile_partial_acquisition_does_not_claim_full_file():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "human-intracranial-ajile12-dandi-000055")
    p = r["partial_acquisition"]
    assert r["integration_status"] == "metadata_registered"
    assert p["source_assets_partially_read"] == 2 and p["transferred_range_bytes"] == 38229970
    assert p["windows"] * p["samples_per_window"] * p["sampled_channels"] == p["sample_positions"] == 24000
    assert p["finite_sample_positions"] + p["missing_sample_positions"] == p["sample_positions"]
    assert p["finite_sample_positions"] == 20000 and p["missing_sample_positions"] == 4000
    assert p["whole_file_sha256_verified"] is p["model_promotion"] is False


def test_sternberg_heldout_baseline_actual_control():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000469-human-sternberg-working-memory")
    a = r["heldout_count_baseline"]
    assert a["compared_sessions"] == a["pooled_poisson_winning_sessions"] == 2
    assert a["load_conditioned_winning_sessions"] == 0
    assert a["heldout_trials"] == 81 and a["heldout_unit_trial_pairs"] == 1017 and a["heldout_spikes"] == 1417
    assert a["model_promotion"] is False and r["integration_status"] == "acquired_verified_not_integrated"

def test_sternberg_local_history_actual_evidence():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000469-human-sternberg-working-memory")
    a = r["local_history_comparison"]
    assert a["compared_sessions"] == a["history_winning_sessions_all_metrics"] == 2
    assert a["heldout_trials"] == 81 and a["heldout_unit_trial_pairs"] == 1017 and a["heldout_spikes"] == 1417
    assert a["weighted_pooled"].keys() == a["weighted_local_history"].keys()
    assert all(a["weighted_local_history"][k] < v for k, v in a["weighted_pooled"].items())
    assert a["model_promotion"] is False and r["integration_status"] == "acquired_verified_not_integrated"

def test_sternberg_independent_replication_preserves_negative_result():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000469-human-sternberg-working-memory")
    q, a = r["independent_acquisition"], r["independent_local_history_replication"]
    assert q["verified_assets"] == 2 and q["bytes"] == 127423640
    assert q["valid_units"] == 24 and q["valid_spike_timestamps"] == 59582 and q["valid_trials"] == 243
    assert a["compared_sessions"] == 2 and a["criterion_meeting_sessions"] == 1
    assert a["replication_status"] == "not_supported" and a["heldout_unit_trial_pairs"] == 981
    assert a["heldout_trials"] == 81 and a["heldout_spikes"] == 2593
    assert a["model_promotion"] is q["model_promotion"] is False
    assert r["integration_status"] == "acquired_verified_not_integrated"

def test_rat_replay_metadata_and_unverified_source_separate():
    records = {r["dataset_id"]: r for r in load_registry()["datasets"]}
    a = records["dandi-000115-rat-hippocampal-replay"]
    b = records["dandi-000629-rat-hippocampal-replay-neurofeedback"]
    assert a["metadata_verification"]["status"] == "release_identity_license_or_access_unverified"
    assert a["metadata_verification"]["selected_assets"] == a["metadata_verification"]["raw_bytes_downloaded"] == 0
    assert b["species"] == ["rat"] and b["integration_status"] == "metadata_registered"
    assert b["license"]["status"] == "verified_for_release"
    p = b["metadata_verification"]
    assert p["source_files"] == 114 and p["source_subjects_reported"] == 4
    assert p["range_only_candidates"] == 2 and p["bounded_full_file_candidates"] == p["raw_bytes_downloaded"] == 0

def test_rat_replay_partial_schema_is_not_signal_acquisition():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000629-rat-hippocampal-replay-neurofeedback")
    p = r["partial_schema_verification"]
    assert p["source_shape"] == [178063048, 128] and p["explicit_timestamps"]
    assert p["source_assets_partially_read"] == 1 and p["transferred_range_bytes"] == 1310720
    assert p["signal_samples_decoded"] == 0 and p["whole_file_sha256_verified"] is False
    assert r["integration_status"] == "metadata_registered" and p["model_promotion"] is False

def test_rat_replay_partial_signal_keeps_scope():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000629-rat-hippocampal-replay-neurofeedback")
    p = r["partial_signal_verification"]
    assert p["transferred_range_bytes"] == 6815744 and p["http_range_requests"] == 26
    assert p["signal_sample_positions"] == p["finite_sample_positions"] == 11984
    assert p["channels"] == 4 and p["local_timestamp_points"] == 10001
    assert 29000 < p["local_rate_hz"] < 31000
    assert p["whole_file_sha256_verified"] is p["model_promotion"] is False
    assert r["integration_status"] == "metadata_registered"

def test_rat_replay_partial_projection_is_not_event_detection():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000629-rat-hippocampal-replay-neurofeedback")
    p = r["partial_ripple_projection"]
    assert p["transferred_range_bytes"] == 7340032 and p["signal_sample_positions"] == 11984
    assert p["analyzed_channels"] == 4 and p["shuffle_count"] == 32
    assert p["lower_flank_explained_variance_fraction"] > p["ripple_band_explained_variance_fraction"] > p["ripple_band_shuffled_mean_fraction"]
    assert p["whole_file_sha256_verified"] is p["model_promotion"] is False
    assert r["integration_status"] == "metadata_registered"

def test_second_rat_partial_source_independent_scope():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "dandi-000629-rat-hippocampal-replay-neurofeedback")
    p = r["independent_partial_signal_projection"]
    assert p["range_transfer_bytes"] == 20399213 and p["http_range_requests"] == 78
    assert p["source_shape"] == [293261117, 128] and p["signal_sample_positions"] == p["finite_sample_positions"] == 11984
    assert p["analyzed_channels"] == 4 and p["source_assets_partially_read"] == 1
    assert p["lower_flank_fraction"] > p["ripple_explained_variance_fraction"] > p["ripple_shuffle_mean_fraction"]
    assert p["whole_file_sha256_verified"] is p["model_promotion"] is False and r["integration_status"] == "metadata_registered"

def test_allen_synphys_metadata_research_only():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "allen-synphys-human-mouse")
    assert r["species"] == ["human","mouse"] and r["integration_status"] == "acquired_verified_not_integrated"
    assert "noncommercial" in r["license"]["label"]
    p = r["metadata_verification"]
    assert p["schema_version"] == "22" and p["selected_database_bytes"] == 176771072
    assert p["database_bytes_downloaded"] == 0


def test_allen_synphys_actual_aggregate():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "allen-synphys-human-mouse")
    q = r["aggregate_verification"]
    assert q["ordered_pair_records"] == 123506 and q["human_confirmed_synapse_records"] == 487
    assert q["mouse_confirmed_synapse_records"] == 2810 and q["model_promotion"] is False

def test_bounded_actual_source_pilots_remain_distinct_and_not_integrated():
    records = {r["dataset_id"]: r for r in load_registry()["datasets"]}
    assert records["fish1-zebrafish-connectome"]["integration_status"] == "metadata_registered"
    osf = records["osf-yw5vf-human-aal-probabilistic-tractography"]
    fish = records["fish1-static-ten-hmi-analysis"]
    assert osf["species"] == ["human"] and osf["spatial_scale"] == "macro"
    assert fish["species"] == ["Danio rerio"] and fish["spatial_scale"] == "micro"
    assert all(r["integration_status"] == "acquired_verified_not_integrated" for r in (osf, fish))
    a, b = osf["pilot_acquisition"], fish["pilot_acquisition"]
    assert a["files_verified"] == 11 and a["bytes"] == 721570
    assert a["normalized_matrices"] == a["raw_count_matrices"] == 5 < a["source_cohort_matrix_pairs"] == 88
    assert a["source_integrity_pass"] and a["normalized_descriptive_qc_pass"]
    assert a["raw_count_semantic_qc_pass"] is False
    assert a["raw_count_positions"] == 5 * 90 * 90
    assert 0 < a["fractional_raw_count_positions"] < a["raw_count_positions"]
    assert b["files_verified"] == 2 and b["bytes"] == 4955002
    assert b["source_integrity_pass"] and b["bounded_descriptive_qc_completed"]
    assert b["ten_valid_mapping_pairs"] == 182070 and b["ten_invalid_mapping_rows"] == 4982
    assert b["hmi_unique_workbook_ids"] == 999
    assert b["hmi_direction_pair_overlap"] == 2
    assert all(not r["biological_validation_established"] and not r["model_promotion"] for r in (a, b))


def test_hemibrain_static_connectome_is_not_biological_validation():
    r = next(x for x in load_registry()["datasets"] if x["dataset_id"] == "hemibrain-v12-traced-adjacencies")
    p, s = r["pilot_acquisition"], r["structural_transport"]
    assert r["integration_status"] == "acquired_verified_not_integrated"
    assert p["source_integrity_pass"] and p["structural_qc_pass"]
    assert p["total_synapses"] == p["primary_roi_synapses"] == 14329229
    assert p["duplicate_nodes_edges_roi"] == 0
    assert s["kc_count"] * s["mbon_count"] == s["possible_each_direction"]
    assert s["selected_nodes"] == 80 and s["topology_comparisons"] == 52480
    assert not s["biological_validation_established"] and not s["model_promotion"]
