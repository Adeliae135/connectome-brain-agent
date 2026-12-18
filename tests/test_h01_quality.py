import csv, sqlite3, pytest
from data.microconnectome.h01_quality import audit_h01_connectome

def make_fixture(root):
    db=sqlite3.connect(root/"connectome.sqlite")
    db.execute("CREATE TABLE nodes(node_id TEXT PRIMARY KEY)")
    db.execute("CREATE TABLE edges(pre_id TEXT,post_id TEXT,polarity TEXT,weight_sum REAL,synapse_count INTEGER,PRIMARY KEY(pre_id,post_id,polarity))")
    db.executemany("INSERT INTO nodes VALUES (?)",[("1",),("2",),("3",)])
    db.executemany("INSERT INTO edges VALUES (?,?,?,?,?)",[("1","2","unknown",2.,2),("2","2","unknown",1.,1),("2","3","unknown",1.,1)])
    db.commit(); db.close()
    with (root/"synapse_annotations.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["synapse_key","pre_id","post_id","source_synapse_type","source_confidence","location_x","location_y","location_z"]); w.writeheader()
        w.writerows([
          dict(synapse_key="s:1",pre_id="1",post_id="2",source_synapse_type="2",source_confidence=".95",location_x="10",location_y="20",location_z="30"),
          dict(synapse_key="s:2",pre_id="2",post_id="2",source_synapse_type="2",source_confidence=".5",location_x="11",location_y="21",location_z="31"),
          dict(synapse_key="s:3",pre_id="2",post_id="3",source_synapse_type="3",source_confidence="",location_x="12",location_y="",location_z="32"),
          dict(synapse_key="s:4",pre_id="1",post_id="2",source_synapse_type="2",source_confidence="1.2",location_x="13",location_y="23",location_z="33")])

def test_quality_audit_reports_metrics_without_inventing_polarity(tmp_path):
    make_fixture(tmp_path); r=audit_h01_connectome(tmp_path)
    assert r["counts"]["synapse_annotation_records"]==4
    assert r["counts"]["graph_nodes"]==3
    assert r["counts"]["unique_directed_neuron_pairs"]==3
    assert r["integrity"]["self_loop_annotation_records"]==1
    assert r["integrity"]["annotation_graph_count_delta"]==0
    assert r["confidence"]["valid_count"]==2 and r["confidence"]["invalid_or_missing_count"]==2
    assert r["coordinates"]["missing_or_partial_records"]==1
    assert r["source_synapse_type_counts"]=={"2":3,"3":1}
    assert "polarity" not in r["source_synapse_type_counts"]
    assert (tmp_path/"quality_report.json").is_file()

def test_quality_audit_rejects_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError): audit_h01_connectome(tmp_path)

def test_quality_audit_rejects_missing_annotation_columns(tmp_path):
    db=sqlite3.connect(tmp_path/"connectome.sqlite")
    db.execute("CREATE TABLE nodes(node_id TEXT)"); db.execute("CREATE TABLE edges(pre_id TEXT,post_id TEXT,polarity TEXT,weight_sum REAL,synapse_count INTEGER)"); db.commit(); db.close()
    (tmp_path/"synapse_annotations.csv").write_text("pre_id,post_id\n1,2\n",encoding="utf-8")
    with pytest.raises(ValueError,match="must include columns"): audit_h01_connectome(tmp_path)
