"""Check bounded actual HMI evidence invariants without opening raw files."""
import json
from pathlib import Path

def test_actual_output_graph_preserves_observed_scope_and_boundary():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "data/empirical/fish1_static/hmi_output_topology_actual.json").read_text(encoding="utf-8"))
    assert report["status"] == "bounded_observed_structural_transport_checked"
    assert report["prior_output_only_qc_counters_exact"] is True
    assert report["outputs_only"] and report["inputs_not_summed_or_joined"]
    assert report["unknown_or_malformed_entries_never_edges"] is True
    assert report["ten_hmi_cross_join"] is False
    assert report["biological_validation"] == "not_established"
    assert report["functional_integration_ready"] is False
    full, induced = report["full_observed_graph"], report["induced_observed_graph"]
    assert full["observed_id_vertices"] == 841
    assert full["observed_directed_pairs"] == 1212
    assert full["observed_identified_contact_multiplicity"] == 1509
    assert induced["observed_id_vertices"] == report["selection"]["cap"] == 64
    assert induced["observed_directed_pairs"] == 65
    assert induced["observed_identified_contact_multiplicity"] == 77
    boundary = report["graph_boundary_accounting"]
    for key in ("observed_directed_pairs", "observed_identified_contact_multiplicity"):
        assert sum(x[key] for x in boundary.values()) == full[key]
        assert boundary["inside"][key] == induced[key]
    transport = report["transport"]
    assert transport["dense_sparse_exact"] and transport["disconnection_control_passed"]
    assert transport["observed_counts_unmodified"] and transport["not_neuronal_activity"]
    assert transport["nonvacuous_distinct_downstream"]
    assert all(x["active_vertices"] == 0 for x in transport["no_edges"])
