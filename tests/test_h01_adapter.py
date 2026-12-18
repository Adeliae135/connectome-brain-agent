import csv
import sys
import types

import pytest

from data.microconnectome.h01 import build_h01_connectome, iter_h01_records
from data.microconnectome.h01_quality import audit_h01_connectome


def _source(pre=101, post=202):
    return {
        "pre_synaptic_site": {
            "neuron_id": pre, "id": 11, "class_label": "AXON",
            "base_neuron_id": "pre-base",
        },
        "post_synaptic_partner": {
            "neuron_id": post, "id": 22, "class_label": "DENDRITE",
            "base_neuron_id": "post-base",
        },
        "location": {"x": 1000, "y": 2000, "z": 3000},
        "type": 2,
        "contact_area": None,
        "confidence": 0.95,
        "bounding_box": None,
    }


def _fake_fastavro(monkeypatch, rows):
    fake = types.ModuleType("fastavro")
    fake.reader = lambda handle: iter(rows)
    monkeypatch.setitem(sys.modules, "fastavro", fake)


def test_h01_adapter_reads_observed_nested_ids_and_preserves_type(tmp_path, monkeypatch):
    shard = tmp_path / "part-00000"
    (source / "part-00000").write_bytes(bytes((79, 98, 106, 1)) + b"test")
    _fake_fastavro(monkeypatch, [_source()])
    record = next(iter_h01_records(shard))
    assert record["pre_id"] == "101"
    assert record["post_id"] == "202"
    assert record["source_synapse_type"] == 2
    assert record["location_z"] == 3000
    assert record["_h01_synapse_key"] == "part-00000:1"


def test_h01_build_writes_graph_and_annotation_sidecar(tmp_path, monkeypatch):
    source = tmp_path / "shards"
    source.mkdir()
    (source / "part-00000").write_bytes(bytes((79, 98, 106, 1)) + b"test")
    _fake_fastavro(monkeypatch, [_source(), _source(101, 303)])
    output = tmp_path / "out"

    manifest = build_h01_connectome(source, output, batch_size=1)

    assert manifest["counts"]["synapse_records"] == 2
    assert manifest["counts"]["unknown_polarity_records"] == 2
    assert manifest["source_adapter"] == "h01_c3_avro_v1"
    assert (output / "connectome.sqlite").exists()
    with (output / "synapse_annotations.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["source_synapse_type"] == "2"
    assert rows[0]["pre_class_label"] == "AXON"
    assert rows[0]["location_x"] == "1000"


def test_h01_build_preserves_incomplete_annotations_and_excludes_them_from_graph(
    tmp_path, monkeypatch
):
    source = tmp_path / "shards"
    source.mkdir()
    (source / "part-00000").write_bytes(b"Obj\\x01test")
    incomplete = _source()
    incomplete["pre_synaptic_site"]["neuron_id"] = None
    _fake_fastavro(monkeypatch, [_source(), incomplete])
    output = tmp_path / "out"

    manifest = build_h01_connectome(source, output, batch_size=1)
    report = audit_h01_connectome(output)

    assert manifest["counts"]["synapse_records"] == 1
    assert report["counts"]["synapse_annotation_records"] == 2
    assert report["counts"]["graph_synapse_count"] == 1
    assert report["integrity"]["missing_pre_ids"] == 1
    with (output / "synapse_annotations.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[1]["pre_id"] == ""
