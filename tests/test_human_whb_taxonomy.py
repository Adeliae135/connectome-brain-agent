import copy
import hashlib
import pytest

from data.empirical.human_taxonomy import verify_whb as v

def fixture():
    counts={"supercluster":1,"cluster":1,"subcluster":2,"neurotransmitter":1}
    sets=[{"label":l+"-set","name":l,"order":str(i)} for i,l in enumerate(v.LEVELS)]
    def term(key,level,count,parent="",pset=""):
        return {"label":key,"name":key,"cluster_annotation_term_set_name":level,
                "cluster_annotation_term_set_label":level+"-set","term_set_order":str(v.LEVELS.index(level)),
                "number_of_cells":str(count),"parent_term_label":parent,"parent_term_set_label":pset}
    terms=[term("S","supercluster",5),term("C","cluster",5,"S","supercluster-set"),
           term("a","subcluster",2,"C","cluster-set"),term("b","subcluster",3,"C","cluster-set"),
           term("N","neurotransmitter",5)]
    clusters=[{"cluster_alias":"0","label":"a","number_of_cells":"2"},
              {"cluster_alias":"1","label":"b","number_of_cells":"3"}]
    members=[]
    for alias,leaf in [("0","a"),("1","b")]:
        for t in terms:
            if t["cluster_annotation_term_set_name"]=="subcluster" and t["label"]!=leaf:
                continue
            members.append({"cluster_alias":alias,"cluster_annotation_term_label":t["label"],
                            "cluster_annotation_term_name":t["name"],
                            "cluster_annotation_term_set_name":t["cluster_annotation_term_set_name"],
                            "cluster_annotation_term_set_label":t["cluster_annotation_term_set_label"],
                            "number_of_cells":t["number_of_cells"]})
    return {"cluster":clusters,"cluster_annotation_term":terms,
            "cluster_annotation_term_set":sets,"cluster_to_cluster_annotation_membership":members},counts

def test_rollup_uses_leaf_counts_not_repeated_term_counts():
    tables,counts=fixture()
    r=v.validate_tables(tables,counts)
    assert r["leaf_cell_count"]==5
    assert r["level_population_totals"]==dict.fromkeys(v.LEVELS,5)
    assert r["validated_hierarchy_edges"]==3
    assert r["membership_rows"]==8

@pytest.mark.parametrize("mutation",["duplicate","missing","foreign","wrong_parent","wrong_count","wrong_leaf","wrong_metadata"])
def test_corruption_fails(mutation):
    tables,counts=fixture()
    members=tables["cluster_to_cluster_annotation_membership"]
    if mutation=="duplicate":
        members.append(copy.deepcopy(members[0]))
    elif mutation=="missing":
        members.pop()
    elif mutation=="foreign":
        members[0]["cluster_alias"]="2"
    elif mutation=="wrong_parent":
        tables["cluster_annotation_term"][2]["parent_term_label"]="S"
    elif mutation=="wrong_count":
        tables["cluster"][0]["number_of_cells"]="3"
    elif mutation=="wrong_leaf":
        tables["cluster"][0]["label"]="another"
    else:
        members[0]["number_of_cells"]="6"
    with pytest.raises(ValueError):
        v.validate_tables(tables,counts)

def test_noncommercial_scope_required_before_any_network(monkeypatch):
    monkeypatch.setattr(v,"fetch",lambda *_:pytest.fail("network outside scope"))
    with pytest.raises(ValueError,match="noncommercial"):
        v.run()

def test_pinned_hash_requires_both_hashes():
    b=b"example"
    pin={"size":len(b),"md5":hashlib.md5(b,usedforsecurity=False).hexdigest(),
         "sha256":hashlib.sha256(b).hexdigest()}
    v.verify_bytes(b,pin)
    with pytest.raises(ValueError,match="SHA-256"):
        v.verify_bytes(b,{**pin,"sha256":"0"*64})

def test_wrong_source_is_rejected_before_network():
    with pytest.raises(ValueError,match="unsupported"):
        v.fetch("metadata/other.csv",1)

def test_missing_or_duplicate_csv_columns():
    with pytest.raises(ValueError):
        v.parse_csv(b"x,x\n1,2\n")
    with pytest.raises(ValueError):
        v.parse_csv(b"x,y\n1\n")
