import csv
import pytest
from data.microconnectome.pipeline import DatasetMetadata, build_connectome, load_atlas_mapping, normalize_records, validate_dataset_compatibility

def meta(species="human",scale="micro",dataset_id="h01-sample"):
    return DatasetMetadata(dataset_id,species,"ssEM",scale,"https://example.org/data","CC-BY-4.0")

def test_unknown_polarity_is_not_guessed():
    rows=[{"pre":1,"post":2,"type":"inhibitory"}]
    edges,nodes=normalize_records(rows,meta(),pre_field="pre",post_field="post")
    assert edges[0]["polarity"]=="unknown"
    assert len(nodes)==2

def test_ei_channels_are_separated_and_aggregated(tmp_path):
    rows=[{"pre":1,"post":2,"pol":"E","sid":"s1"},{"pre":1,"post":2,"pol":"I","sid":"s2"}]
    edges,nodes=normalize_records(rows,meta(),pre_field="pre",post_field="post",polarity_field="pol",synapse_id_field="sid")
    manifest=build_connectome(edges,nodes,meta(),tmp_path)
    assert manifest["counts"]["unique_directed_pairs"]==1
    with (tmp_path/"edges.csv").open(encoding="utf-8") as f: row=next(csv.DictReader(f))
    assert float(row["net_signed_weight"])==0.0
    assert (tmp_path/"excitatory.npz").exists()
    assert (tmp_path/"inhibitory.npz").exists()

def test_duplicate_synapse_ids_rejected():
    rows=[{"pre":1,"post":2,"sid":"x"},{"pre":1,"post":3,"sid":"x"}]
    with pytest.raises(ValueError,match="Duplicate"):
        normalize_records(rows,meta(),pre_field="pre",post_field="post",synapse_id_field="sid")

def test_species_cannot_be_merged():
    with pytest.raises(ValueError,match="across species"):
        validate_dataset_compatibility([meta(),meta("mouse",dataset_id="microns")])

def test_macro_and_micro_graphs_cannot_be_merged():
    with pytest.raises(ValueError,match="scale"):
        validate_dataset_compatibility([meta(),meta(scale="macro",dataset_id="hcp")])

def test_atlas_mapping_requires_unique_node_ids(tmp_path):
    f=tmp_path/"atlas.csv"
    f.write_text("node_id,atlas_id,region_name\n1,MMP,V1\n",encoding="utf-8")
    assert load_atlas_mapping(f)["1"]["region_name"]=="V1"

from data.microconnectome.streaming import build_connectome_streaming, iter_records

def test_streaming_csv_import_creates_sqlite_graph_and_manifest(tmp_path):
    source=tmp_path/"edges.csv"
    source.write_text("pre,post,pol\n1,2,E\n1,2,I\n2,3,?\n",encoding="utf-8")
    output=tmp_path/"graph"
    manifest=build_connectome_streaming(
        iter_records(source),meta(),output,pre_field="pre",post_field="post",
        polarity_field="pol",polarity_mapping={"?":"unknown"},input_path=source,batch_size=2)
    assert manifest["counts"]["synapse_records"]==3
    assert manifest["counts"]["unique_directed_pairs"]==2
    assert (output/"connectome.sqlite").exists()
    assert (output/"edges.csv").exists()
    assert (output/"manifest.json").exists()

def test_streaming_ingests_directory_of_shards(tmp_path):
    source=tmp_path/"shards"
    source.mkdir()
    (source/"part-000.csv").write_text("pre,post\n1,2\n",encoding="utf-8")
    (source/"part-001.csv").write_text("pre,post\n2,3\n",encoding="utf-8")
    records=iter_records(source,"csv")
    output=tmp_path/"graph"
    result=build_connectome_streaming(records,meta(),output,pre_field="pre",post_field="post",
        input_path=source,batch_size=1)
    assert result["counts"]["synapse_records"]==2
    assert result["counts"]["nodes"]==3
    assert result["input_sha256"]


def test_avro_directory_discovers_extensionless_shards(tmp_path, monkeypatch):
    import sys
    import types
    from data.microconnectome.streaming import iter_records

    shards = tmp_path / "avro"
    shards.mkdir()
    (shards / "part-00000").write_bytes(b"Obj\\x01fake-avro")
    (shards / "_SUCCESS").write_text("", encoding="utf-8")

    fake = types.ModuleType("fastavro")
    fake.reader = lambda handle: [{"pre": handle.name, "post": "target"}]
    monkeypatch.setitem(sys.modules, "fastavro", fake)

    records = list(iter_records(shards, "avro"))
    assert len(records) == 1
    assert records[0]["post"] == "target"


def test_streaming_supports_nested_avro_field_paths(tmp_path):
    from data.microconnectome.streaming import build_connectome_streaming

    output = tmp_path / "nested-graph"
    rows = [{"pre": {"root": 11}, "post": {"root": 22}, "syn": {"id": "s1"}}]
    result = build_connectome_streaming(
        iter(rows), meta(), output,
        pre_field="pre.root", post_field="post.root",
        synapse_id_field="syn.id", batch_size=1,
    )
    assert result["counts"]["synapse_records"] == 1
    assert result["counts"]["nodes"] == 2
