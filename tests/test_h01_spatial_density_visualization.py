import csv
import json

import pytest

from data.microconnectome.h01_spatial_density_visualization import (
    build_h01_spatial_density_visualization,
)


def test_builds_html_dashboard_from_density_outputs(tmp_path):
    pytest.importorskip("plotly")
    with (tmp_path / "spatial_density_bins.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin_x", "bin_y", "bin_z", "synapse_count"])
        writer.writerows([[0, 0, 0, 4], [1, 0, 1, 9]])
    (tmp_path / "spatial_point_sample.csv").write_text(
        "source_record_ordinal,x,y,z\n1,1,2,3\n2,4,5,6\n", encoding="utf-8"
    )
    (tmp_path / "spatial_density_report.json").write_text(json.dumps({
        "dataset_id": "h01-c3-human-cortex",
        "counts": {"graph_eligible_records_with_valid_xyz": 2},
        "grid": {"bins": [2, 1, 2], "coordinate_min": [0, 0, 0],
                 "coordinate_max": [10, 5, 8]},
    }), encoding="utf-8")
    output = tmp_path / "dashboard.html"
    report = build_h01_spatial_density_visualization(tmp_path, output, max_sample_points=1)
    assert output.is_file()
    assert "plotly" in output.read_text(encoding="utf-8").lower()
    assert report["occupied_grid_cells_rendered"] == 2
    assert report["sample_points_rendered"] == 1


def test_rejects_out_of_range_grid_bin(tmp_path):
    (tmp_path / "spatial_density_bins.csv").write_text(
        "bin_x,bin_y,bin_z,synapse_count\n2,0,0,1\n", encoding="utf-8"
    )
    (tmp_path / "spatial_density_report.json").write_text(json.dumps({
        "grid": {"bins": [2, 1, 1], "coordinate_min": [0, 0, 0],
                 "coordinate_max": [1, 1, 1]},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="outside report grid"):
        build_h01_spatial_density_visualization(tmp_path)


def test_rejects_negative_sample_limit(tmp_path):
    with pytest.raises(ValueError, match="non-negative"):
        build_h01_spatial_density_visualization(tmp_path, max_sample_points=-1)
