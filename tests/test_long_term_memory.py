import pytest
import torch

from memory.long_term_memory import LongTermMemory


def test_store_and_reload_tensor_with_provenance(tmp_path):
    store = LongTermMemory(tmp_path)
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    record = store.store_tensor(
        source, memory_type="episodic", provenance="screen:frame:12",
        metadata={"task": "coding", "confidence": 0.8},
    )
    source.zero_()
    restored = store.load_tensor(record.memory_id)
    assert torch.equal(restored, torch.arange(12, dtype=torch.float32).reshape(3, 4))
    loaded_record = store.get_record(record.memory_id)
    assert loaded_record.provenance == "screen:frame:12"
    assert loaded_record.metadata["task"] == "coding"


def test_store_grows_without_a_fixed_record_capacity(tmp_path):
    store = LongTermMemory(tmp_path)
    records = [
        store.store_tensor(torch.full((2, 2), float(index)), provenance=str(index))
        for index in range(20)
    ]
    assert store.stats().record_count == 20
    assert len(tuple(store.iter_records())) == 20
    assert store.load_tensor(records[0].memory_id)[0, 0].item() == 0.0


def test_filter_records_by_memory_type_and_limit(tmp_path):
    store = LongTermMemory(tmp_path)
    store.store_tensor(torch.ones(2), memory_type="episodic")
    store.store_tensor(torch.ones(2), memory_type="semantic")
    store.store_tensor(torch.ones(2), memory_type="episodic")
    assert len(tuple(store.iter_records(memory_type="episodic"))) == 2
    assert len(tuple(store.iter_records(memory_type="semantic", limit=1))) == 1


def test_payload_integrity_is_verified(tmp_path):
    store = LongTermMemory(tmp_path)
    record = store.store_tensor(torch.ones(3))
    (store.payload_dir / f"{record.memory_id}.pt").write_bytes(b"corrupted")
    with pytest.raises(IOError, match="integrity"):
        store.load_tensor(record.memory_id)


def test_nonfinite_tensor_is_rejected(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        store.store_tensor(torch.tensor([float("nan")]))


def test_invalid_metadata_and_memory_type_are_rejected(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="memory_type"):
        store.store_tensor(torch.ones(1), memory_type="working")
    with pytest.raises(ValueError, match="JSON-compatible"):
        store.store_tensor(torch.ones(1), metadata={"invalid": object()})


def test_delete_is_explicit_and_idempotent(tmp_path):
    store = LongTermMemory(tmp_path)
    record = store.store_tensor(torch.ones(2))
    assert store.delete(record.memory_id)
    assert not store.delete(record.memory_id)
    assert store.get_record(record.memory_id) is None
    with pytest.raises(KeyError):
        store.load_tensor(record.memory_id)


def test_orphan_reconciliation_removes_unreferenced_files(tmp_path):
    store = LongTermMemory(tmp_path)
    orphan = store.payload_dir / "orphan.pt"
    orphan.write_bytes(b"orphan")
    temporary = store.payload_dir / "unfinished.tmp"
    temporary.write_bytes(b"partial")
    assert store.reconcile_orphan_payloads() == ("orphan.pt", "unfinished.tmp")
    assert not orphan.exists()
    assert not temporary.exists()


def test_storage_stats_report_filesystem_capacity(tmp_path):
    store = LongTermMemory(tmp_path)
    store.store_tensor(torch.ones(128))
    stats = store.stats()
    assert stats.record_count == 1
    assert stats.payload_bytes > 0
    assert stats.database_bytes >= 0
    assert stats.available_bytes > 0
