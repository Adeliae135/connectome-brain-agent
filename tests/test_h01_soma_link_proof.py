import csv,hashlib,json
from pathlib import Path
import numpy as np
from data.microconnectome.h01_soma_link_proof import FIELDS,load_somas,link

def test_unique_agreement_and_ambiguous_refusal(tmp_path):
    p=tmp_path/"s.csv"
    def row(soma,s,m,t):
        d={k:"0" for k in FIELDS}
        d.update(soma_id=str(soma),c3_rep_strict=str(s),c3_rep_manual=str(m),celltype=t,layer="Layer 2")
        return d
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        w.writerows([row(1,10,10,"PYRAMIDAL"),row(2,20,20,"INTERNEURON"),
          row(3,30,31,"PYRAMIDAL"),row(4,40,40,"ASTROCYTE"),row(5,50,50,"C_SHAPED"),
          row(6,60,60,"INTERNEURON"),row(7,60,60,"INTERNEURON")])
    m,stats=load_somas(p,require_pin=False)
    assert set(m)=={10,20,40,50}
    r=link(np.array([10,20,20,40,50]),np.array([20,10,40,10,10]),m,stats)
    assert r["soma_graph"]["directed_pairs"]==5
    assert r["source_neuron_type_graph"]["directed_pairs"]==2
    assert r["named_pyramidal_interneuron_graph"]["synapse_multiplicity"]==2

def test_pinned_soma_link_evidence():
    p=Path(__file__).resolve().parents[1]/"data/empirical/h01/h01_soma_summary.json";b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()=="e7db298d81c3ac4884da7ccdd7ea78b50755efe1f81b62bd59adb4c7e0bb2e66"
    r=json.loads(b);assert r["soma_table"]["rows"]==49379
    assert r["soma_table"]["equal_unique_representatives"]==45079
    a=r["soma_graph"];assert a["linked_vertices"]==19355 and a["directed_pairs"]==2775
    n=r["source_neuron_type_graph"];assert n["linked_vertices"]==13693 and n["connected_vertices"]==1230 and n["directed_pairs"]==680
    e=r["named_pyramidal_interneuron_graph"];assert e["linked_vertices"]==11785 and e["connected_vertices"]==1005
    assert e["directed_pairs"]==549 and e["synapse_multiplicity"]==557
    for row in (a,n,e):
        assert sum(row["source_type_pair_counts"].values())==row["directed_pairs"]
        assert sum(row["source_type_pair_multiplicity"].values())==row["synapse_multiplicity"]
