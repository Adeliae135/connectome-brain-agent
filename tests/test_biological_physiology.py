import pytest

from evaluation.biological_physiology import (
    EvidenceProvenance,
    MetricReference,
    PopulationActivity,
    PhysiologyReference,
    StimulusProtocol,
    evaluate_population_physiology,
    summarize_population_activity,
)


def _activity():
    protocol = StimulusProtocol(
        duration_ms=1000.0,
        baseline_ms=(0.0, 200.0),
        early_ms=(200.0, 500.0),
        late_ms=(500.0, 1000.0),
    )
    return PopulationActivity(
        population_id="v1-l23-exc",
        polarity="excitatory",
        spikes_by_neuron_ms=(
            (50.0, 100.0, 250.0, 300.0, 550.0, 650.0),
            (150.0, 260.0, 360.0, 560.0, 760.0),
        ),
        protocol=protocol,
    )


def test_activity_summary_computes_rates_and_response_metrics():
    metrics = summarize_population_activity(_activity())
    assert metrics["baseline_firing_rate_hz"] == pytest.approx(7.5)
    assert metrics["early_firing_rate_hz"] == pytest.approx(20.0 / 3.0)
    assert metrics["late_firing_rate_hz"] == pytest.approx(4.0)
    assert metrics["evoked_gain_hz"] == pytest.approx(-5.0 / 6.0)
    assert metrics["adaptation_index"] == pytest.approx(-0.4)
    assert metrics["isi_cv"] is not None


def test_evaluator_keeps_provenance_and_does_not_emit_global_score():
    activity = _activity()
    reference = PhysiologyReference(
        population_id="v1-l23-exc",
        cell_class="L2/3 excitatory",
        provenance=EvidenceProvenance(
            evidence_class="measured",
            description="held-out current-clamp population summary",
            species="mouse",
            dataset_id="example-dataset",
            dataset_version="1.0",
            record_id="specimen-001",
            protocol="current clamp",
        ),
        metrics={
            "baseline_firing_rate_hz": MetricReference(7.5, 1.0, "Hz"),
            "evoked_gain_hz": MetricReference(-5.0 / 6.0, 1.0, "Hz"),
            "isi_cv": MetricReference(0.8, 0.3, "ratio"),
        },
    )
    report = evaluate_population_physiology(activity, reference)
    assert report["evidence"]["eligible_as_empirical_validation"] is True
    assert report["coverage"]["available_metric_count"] == 3
    assert report["interpretation"]["biological_fidelity_score"] is None
    assert report["comparisons"]["baseline_firing_rate_hz"]["within_tolerance"] is True


def test_population_prior_is_not_empirical_validation():
    reference = PhysiologyReference(
        population_id="p1",
        cell_class="unknown",
        provenance=EvidenceProvenance(
            evidence_class="population_prior",
            description="population-level prior",
            species="mouse",
        ),
        metrics={"baseline_firing_rate_hz": MetricReference(4.0, 2.0, "Hz")},
    )
    activity = PopulationActivity(
        population_id="p1",
        polarity="unknown",
        spikes_by_neuron_ms=((100.0, 300.0),),
        protocol=StimulusProtocol(1000.0, (0.0, 200.0), (200.0, 500.0), (500.0, 1000.0)),
    )
    report = evaluate_population_physiology(activity, reference)
    assert report["evidence"]["eligible_as_empirical_validation"] is False


def test_empirical_and_derived_provenance_require_dataset_identity():
    with pytest.raises(ValueError, match="dataset_id"):
        EvidenceProvenance("measured", "recorded", "mouse")
    with pytest.raises(ValueError, match="transformation"):
        EvidenceProvenance(
            "derived", "derived summary", "mouse",
            dataset_id="d", dataset_version="1", record_id="r",
        )


def test_protocol_rejects_overlapping_or_out_of_range_windows():
    with pytest.raises(ValueError, match="overlap"):
        StimulusProtocol(1000.0, (0.0, 300.0), (200.0, 500.0), (500.0, 900.0))
    with pytest.raises(ValueError, match="within"):
        StimulusProtocol(1000.0, (0.0, 200.0), (200.0, 500.0), (900.0, 1100.0))


def test_activity_rejects_unsorted_and_out_of_range_spikes():
    protocol = StimulusProtocol(1000.0, (0.0, 200.0), (200.0, 500.0), (500.0, 1000.0))
    with pytest.raises(ValueError, match="sorted"):
        PopulationActivity("p", "excitatory", ((100.0, 50.0),), protocol)
    with pytest.raises(ValueError, match="outside"):
        PopulationActivity("p", "excitatory", ((1100.0,),), protocol)


def test_undefined_isi_cv_is_reported_as_unavailable():
    activity = PopulationActivity(
        population_id="p",
        polarity="inhibitory",
        spikes_by_neuron_ms=((100.0, 200.0),),
        protocol=StimulusProtocol(1000.0, (0.0, 200.0), (200.0, 500.0), (500.0, 1000.0)),
    )
    report = summarize_population_activity(activity)
    assert report["isi_cv"] is None
