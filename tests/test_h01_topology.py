import csv
import json
import sqlite3

import pytest

from data.microconnectome.h01_topology import analyze_h01_topology


def make_graph(root):
    db = sqlite3.connect(root / "connectome.sqlite")
    db.execute("CREATE TABLE nodes(node_id TEXT PRIMARY KEY)")
    db.executemany("INSERT INTO nodes VALUES (?)", [(x,) for x in "ABCDE"])
    db.execute("""CREATE TABLE edges(
        pre_id TEXT NOT NULL, post_id TEXT NOT NULL, polarity TEXT NOT NULL,
        weight_sum REAL NOT NULL, synapse_count INTEGER NOT NULL,
        PRIMARY KEY(pre_id,post_id,polarity))""")
    db.executemany("INSERT INTO edges VALUES (?,?,?,?,?)", [
        ("A", "B", "unknown", 3.0, 3),
        ("B", "A", "unknown", 1.0, 1),
        ("A", "C", "unknown", 2.0, 2),
        ("C", "B", "unknown", 1.0, 1),
        ("D", "D", "unknown", 1.0, 1),
    ])
    db.commit()
    db.close()


def test_topology_reports_pair_and_synapse_degrees(tmp_path):
    make_graph(tmp_path)
    report = analyze_h01_topology(
        tmp_path, pagerank_iterations=20, community_iterations=5, top_k=5
    )
    assert report["counts"]["neurons"] == 5
    assert report["counts"]["unique_directed_neuron_pairs"] == 5
    assert report["counts"]["synapse_records"] == 8
    assert report["counts"]["isolated_neurons"] == 1
    assert report["counts"]["self_loop_directed_pairs"] == 1
    assert report["reciprocity"]["directed_pairs_with_reverse_pair"] == 2
    assert report["hubs"]["top_out_degree_synapses"][0]["neuron_id"] == "A"
    assert report["hubs"]["top_out_degree_synapses"][0]["value"] == 5
    assert report["pagerank"]["iterations"] == 20
    assert report["community_detection"]["community_count"] >= 1
    with (tmp_path / "topology" / "neuron_topology_metrics.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    a = next(row for row in rows if row["neuron_id"] == "A")
    assert a["out_degree_pairs"] == "2"
    assert a["out_degree_synapses"] == "5"
    assert float(a["pagerank"]) > 0
    assert (tmp_path / "topology" / "community_summary.csv").is_file()
    saved = json.loads((tmp_path / "topology" / "topology_report.json").read_text())
    assert saved["dataset_id"] == "h01-c3-human-cortex"


def test_topology_rejects_invalid_parameters(tmp_path):
    make_graph(tmp_path)
    with pytest.raises(ValueError):
        analyze_h01_topology(tmp_path, pagerank_damping=1.0)
    with pytest.raises(ValueError):
        analyze_h01_topology(tmp_path, community_iterations=-1)


def test_topology_requires_canonical_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_h01_topology(tmp_path)
