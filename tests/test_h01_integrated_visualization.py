import csv, json
import pytest
from data.microconnectome.h01_integrated_visualization import build_h01_integrated_visualization

def test_builds_integrated_dashboard(tmp_path):
    pytest.importorskip("plotly")
    d,n=tmp_path/"density",tmp_path/"network"; d.mkdir(); n.mkdir()
    with (d/"spatial_density_bins.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["bin_x","bin_y","bin_z","synapse_count"]); w.writerow([0,0,0,5])
    (d/"spatial_density_report.json").write_text(json.dumps({"grid":{"bins":[1,1,1],"coordinate_min":[0,0,0],"coordinate_max":[10,10,10]}}),encoding="utf-8")
    (n/"neuron_spatial_centroids.csv").write_text("neuron_id,centroid_x,centroid_y,centroid_z,synapse_location_count\nn1,1,2,3,2\n",encoding="utf-8")
    (n/"neuron_spatial_connections.csv").write_text("pre_id,post_id,synapse_count,pre_centroid_x,pre_centroid_y,pre_centroid_z,post_centroid_x,post_centroid_y,post_centroid_z,centroid_distance_source_units\nn1,n2,2,1,2,3,4,5,6,5.196\n",encoding="utf-8")
    out=tmp_path/"integrated.html"; r=build_h01_integrated_visualization(d,n,out)
    assert out.is_file()
    assert r["rendered"]=={"density_cells":1,"neuron_centroid_proxies":1,"directed_connection_segments":1,"sampled_synapse_points":0}
    assert (tmp_path/"integrated_report.json").is_file()

def test_rejects_negative_limit(tmp_path):
    with pytest.raises(ValueError,match="non-negative"):
        build_h01_integrated_visualization(tmp_path,tmp_path,tmp_path/"x.html",max_edges=-1)

def test_rejects_bin_outside_grid(tmp_path):
    d,n=tmp_path/"density",tmp_path/"network"; d.mkdir(); n.mkdir()
    (d/"spatial_density_bins.csv").write_text("bin_x,bin_y,bin_z,synapse_count\n2,0,0,1\n",encoding="utf-8")
    (d/"spatial_density_report.json").write_text(json.dumps({"grid":{"bins":[2,1,1],"coordinate_min":[0,0,0],"coordinate_max":[1,1,1]}}),encoding="utf-8")
    with pytest.raises(ValueError,match="outside declared grid"):
        build_h01_integrated_visualization(d,n,tmp_path/"x.html")
