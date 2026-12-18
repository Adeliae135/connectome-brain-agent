import csv
import json

from data.microconnectome.h01_spatial_density import analyze_h01_spatial_density


def _write_annotations(path):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "synapse_key", "pre_id", "post_id", "location_x", "location_y", "location_z"
        ])
        writer.writeheader()
        writer.writerows([
            {"synapse_key": "a", "pre_id": "1", "post_id": "2", "location_x": 0, "location_y": 0, "location_z": 0},
            {"synapse_key": "b", "pre_id": "1", "post_id": "2", "location_x": 2, "location_y": 0, "location_z": 0},
            {"synapse_key": "c", "pre_id": "2", "post_id": "3", "location_x": 10, "location_y": 0, "location_z": 0},
            {"synapse_key": "d", "pre_id": "", "post_id": "3", "location_x": 12, "location_y": 0, "location_z": 0},
            {"synapse_key": "e", "pre_id": "4", "post_id": "5", "location_x": "", "location_y": 0, "location_z": 0},
        ])


def test_spatial_density_grid_and_report(tmp_path):
    _write_annotations(tmp_path / "synapse_annotations.csv")
    output = tmp_path / "density"
    report = analyze_h01_spatial_density(
        tmp_path, output, bins=(2, 1, 1), sample_size=2, seed=7
    )

    assert report["counts"] == {
        "annotation_records": 5,
        "graph_eligible_records_with_both_neuron_ids": 4,
        "graph_eligible_records_with_valid_xyz": 3,
        "grid_cells_total": 2,
        "grid_cells_occupied": 2,
        "sample_points": 2,
    }
    assert report["grid"]["maximum_synapses_in_occupied_cell"] == 2
    assert report["grid"]["coordinate_min"] == [0.0, 0.0, 0.0]
    assert report["grid"]["coordinate_max"] == [10.0, 0.0, 0.0]

    with (output / "spatial_density_bins.csv").open(encoding="utf-8") as handle:
        bins = list(csv.DictReader(handle))
    assert [(int(row["bin_x"]), int(row["synapse_count"])) for row in bins] == [(0, 2), (1, 1)]

    with (output / "spatial_point_sample.csv").open(encoding="utf-8") as handle:
        sample = list(csv.DictReader(handle))
    assert len(sample) == 2
    saved = json.loads((output / "spatial_density_report.json").read_text(encoding="utf-8"))
    assert "not a whole-brain connectome" in saved["limitations"][0]


def test_spatial_density_empty_graph_is_supported(tmp_path):
    (tmp_path / "synapse_annotations.csv").write_text(
        "pre_id,post_id,location_x,location_y,location_z\n"
        ",2,1,2,3\n",
        encoding="utf-8",
    )
    report = analyze_h01_spatial_density(tmp_path, bins=(1, 1, 1))
    assert report["counts"]["graph_eligible_records_with_valid_xyz"] == 0
    assert report["counts"]["grid_cells_occupied"] == 0
    assert report["grid"]["coordinate_min"] == [None, None, None]


def test_spatial_density_rejects_invalid_grid_and_sample_size(tmp_path):
    (tmp_path / "synapse_annotations.csv").write_text(
        "pre_id,post_id,location_x,location_y,location_z\n",
        encoding="utf-8",
    )
    try:
        analyze_h01_spatial_density(tmp_path, bins=(1, 0, 1))
    except ValueError as exc:
        assert "positive integers" in str(exc)
    else:
        raise AssertionError("Expected invalid grid ValueError")

    try:
        analyze_h01_spatial_density(tmp_path, sample_size=-1)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("Expected invalid sample size ValueError")
