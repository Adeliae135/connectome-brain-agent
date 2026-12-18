import csv
import json

from data.microconnectome.h01_spatial import analyze_h01_spatial_network


def test_spatial_network_centroids_and_directed_connections(tmp_path):
    with (tmp_path / "synapse_annotations.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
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

    output = tmp_path / "result"
    report = analyze_h01_spatial_network(tmp_path, output, max_plot_edges=1)

    assert report["counts"]["annotation_records"] == 5
    assert report["counts"]["graph_eligible_records_with_both_neuron_ids"] == 4
    assert report["counts"]["neurons_with_synapse_location_centroids"] == 3
    assert report["counts"]["directed_neuron_pairs_with_both_centroids"] == 2
    assert report["counts"]["plot_edges_rendered"] == 1

    with (output / "neuron_spatial_centroids.csv").open(encoding="utf-8") as f:
        neurons = {r["neuron_id"]: r for r in csv.DictReader(f)}
    assert float(neurons["1"]["centroid_x"]) == 1.0
    assert float(neurons["2"]["centroid_x"]) == 4.0
    assert int(neurons["3"]["synapse_location_count"]) == 2

    with (output / "neuron_spatial_connections.csv").open(encoding="utf-8") as f:
        edges = list(csv.DictReader(f))
    assert [(e["pre_id"], e["post_id"], int(e["synapse_count"])) for e in edges] == [
        ("1", "2", 2), ("2", "3", 1)
    ]
    assert float(edges[0]["centroid_distance_source_units"]) == 3.0
    saved = json.loads((output / "spatial_network_report.json").read_text(encoding="utf-8"))
    assert "not a soma position" in saved["coordinate_semantics"]


def test_spatial_network_rejects_negative_plot_edge_limit(tmp_path):
    with (tmp_path / "synapse_annotations.csv").open("w", encoding="utf-8") as f:
        f.write("pre_id,post_id,location_x,location_y,location_z\n")
    try:
        analyze_h01_spatial_network(tmp_path, max_plot_edges=-1)
    except ValueError as exc:
        assert "non-negative" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
