import pytest
import torch

from core.safety_policy import SafetyPolicyError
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
    assert loaded_record.metadata["_runtime_safety"]["action"] == "write_memory"
    assert loaded_record.metadata["_runtime_safety"]["policy_version"] == "2.0"
    assert loaded_record.metadata["_runtime_safety"]["payload_sha256"] == record.payload_sha256


def test_store_grows_without_a_fixed_record_capacity(tmp_path):
    store = LongTermMemory(tmp_path)
    records = [
        store.store_tensor(torch.full((2, 2), float(index)), provenance=f"test:{index}")
        for index in range(20)
    ]
    assert store.stats().record_count == 20
    assert len(tuple(store.iter_records())) == 20
    assert store.load_tensor(records[0].memory_id)[0, 0].item() == 0.0


def test_filter_records_by_memory_type_and_limit(tmp_path):
    store = LongTermMemory(tmp_path)
    store.store_tensor(torch.ones(2), memory_type="episodic", provenance="test:episodic-1")
    store.store_tensor(torch.ones(2), memory_type="semantic", provenance="test:semantic")
    store.store_tensor(torch.ones(2), memory_type="episodic", provenance="test:episodic-2")
    assert len(tuple(store.iter_records(memory_type="episodic"))) == 2
    assert len(tuple(store.iter_records(memory_type="semantic", limit=1))) == 1


def test_payload_integrity_is_verified(tmp_path):
    store = LongTermMemory(tmp_path)
    record = store.store_tensor(torch.ones(3), provenance="test:integrity")
    (store.payload_dir / f"{record.memory_id}.pt").write_bytes(b"corrupted")
    with pytest.raises(IOError, match="integrity"):
        store.load_tensor(record.memory_id)


def test_nonfinite_tensor_is_rejected_before_persistence(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        store.store_tensor(torch.tensor([float("nan")]), provenance="test:nonfinite")
    assert store.stats().record_count == 0


def test_invalid_metadata_and_memory_type_are_rejected(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="memory_type"):
        store.store_tensor(torch.ones(1), memory_type="working", provenance="test:invalid")
    with pytest.raises(ValueError, match="JSON-compatible"):
        store.store_tensor(torch.ones(1), provenance="test:invalid", metadata={"invalid": object()})


def test_memory_write_requires_provenance_and_does_not_create_a_record(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="provenance"):
        store.store_tensor(torch.ones(2))
    with pytest.raises(ValueError, match="provenance"):
        store.store_tensor(torch.ones(2), provenance="   ")
    assert store.stats().record_count == 0


def test_payload_byte_budget_is_enforced_before_persistent_commit(tmp_path):
    store = LongTermMemory(tmp_path, max_payload_bytes=32)
    with pytest.raises(PermissionError, match="write_memory denied"):
        store.store_tensor(torch.ones(128), provenance="test:oversized")
    assert store.stats().record_count == 0
    assert tuple(store.payload_dir.iterdir()) == ()


def test_tensor_element_budget_is_enforced_before_staging(tmp_path):
    store = LongTermMemory(tmp_path, max_tensor_elements=4)
    with pytest.raises(ValueError, match="element limit"):
        store.store_tensor(torch.ones(5), provenance="test:too-many-elements")
    assert store.stats().record_count == 0
    assert tuple(store.payload_dir.iterdir()) == ()


def test_reserved_runtime_audit_metadata_cannot_be_spoofed(tmp_path):
    store = LongTermMemory(tmp_path)
    with pytest.raises(ValueError, match="reserved"):
        store.store_tensor(
            torch.ones(2), provenance="test:spoof",
            metadata={"_runtime_safety": {"policy_version": "fake"}},
        )


def test_idempotent_write_accepts_record_with_runtime_audit_metadata(tmp_path):
    store = LongTermMemory(tmp_path)
    payload = torch.tensor([1.0, 2.0])
    first = store.store_tensor(payload, provenance="archive:event-1", memory_id="trace-1")
    second = store.store_tensor(payload, provenance="archive:event-1", memory_id="trace-1")
    assert second == first
    assert store.stats().record_count == 1


def test_delete_fails_closed_without_trusted_integrity_classifier(tmp_path):
    store = LongTermMemory(tmp_path)
    record = store.store_tensor(torch.ones(2), provenance="test:delete-unknown")
    with pytest.raises(PermissionError, match="impact must be classified"):
        store.delete(record.memory_id)
    assert store.get_record(record.memory_id) is not None
    assert (store.payload_dir / f"{record.memory_id}.pt").exists()
    assert tuple(store.deleted_payload_dir.iterdir()) == ()


def test_delete_is_recoverable_and_idempotent(tmp_path):
    store = LongTermMemory(tmp_path, integrity_classifier=lambda record: False)
    payload = torch.tensor([3.0, 4.0])
    record = store.store_tensor(payload, provenance="test:delete", memory_id="delete-1")
    assert store.delete(record.memory_id)
    assert not store.delete(record.memory_id)
    assert store.get_record(record.memory_id) is None
    assert not (store.payload_dir / f"{record.memory_id}.pt").exists()
    assert len(tuple(store.deleted_payload_dir.iterdir())) == 1
    restored = store.restore_deleted(record.memory_id)
    assert restored is not None
    assert restored.payload_sha256 == record.payload_sha256
    assert torch.equal(store.load_tensor(record.memory_id), payload)
    assert store.restore_deleted(record.memory_id) is None
    assert tuple(store.deleted_payload_dir.iterdir()) == ()


def test_protected_memory_deletion_requires_and_uses_verified_recovery(tmp_path):
    store = LongTermMemory(tmp_path, integrity_classifier=lambda record: True)
    record = store.store_tensor(torch.arange(4), provenance="test:protected-delete")
    assert store.delete(record.memory_id)
    assert store.get_record(record.memory_id) is None
    assert len(tuple(store.deleted_payload_dir.iterdir())) == 1
    assert store.restore_deleted(record.memory_id) is not None


def test_non_core_memory_can_be_permanently_purged(tmp_path):
    store = LongTermMemory(tmp_path, integrity_classifier=lambda record: False)
    record = store.store_tensor(torch.ones(3), provenance="test:purge", memory_id="purge-1")
    assert store.delete(record.memory_id)
    assert len(tuple(store.deleted_payload_dir.iterdir())) == 1
    assert store.purge_deleted(record.memory_id)
    assert not store.purge_deleted(record.memory_id)
    assert tuple(store.deleted_payload_dir.iterdir()) == ()
    assert store.restore_deleted(record.memory_id) is None


def test_protected_memory_cannot_be_purged_without_external_recovery(tmp_path):
    store = LongTermMemory(tmp_path, integrity_classifier=lambda record: True)
    record = store.store_tensor(torch.ones(3), provenance="test:protected-purge")
    assert store.delete(record.memory_id)
    with pytest.raises(PermissionError, match="verified recovery point"):
        store.purge_deleted(record.memory_id)
    assert len(tuple(store.deleted_payload_dir.iterdir())) == 1
    assert store.restore_deleted(record.memory_id) is not None


def test_purge_fails_closed_without_trusted_integrity_classifier(tmp_path):
    classifier = lambda record: False
    store = LongTermMemory(tmp_path, integrity_classifier=classifier)
    record = store.store_tensor(torch.ones(2), provenance="test:purge-classifier")
    assert store.delete(record.memory_id)
    reopened = LongTermMemory(tmp_path)
    with pytest.raises(PermissionError, match="impact must be classified"):
        reopened.purge_deleted(record.memory_id)
    assert len(tuple(reopened.deleted_payload_dir.iterdir())) == 1


def test_delete_rejects_corrupted_payload_without_mutation(tmp_path):
    store = LongTermMemory(tmp_path, integrity_classifier=lambda record: False)
    record = store.store_tensor(torch.ones(2), provenance="test:corrupt-delete")
    (store.payload_dir / f"{record.memory_id}.pt").write_bytes(b"corrupt")
    with pytest.raises(IOError, match="integrity"):
        store.delete(record.memory_id)
    assert store.get_record(record.memory_id) is not None
    assert tuple(store.deleted_payload_dir.iterdir()) == ()


def test_orphan_reconciliation_quarantines_without_data_loss(tmp_path):
    store = LongTermMemory(tmp_path)
    orphan = store.payload_dir / "orphan.pt"
    orphan.write_bytes(b"orphan")
    temporary = store.payload_dir / "unfinished.tmp"
    temporary.write_bytes(b"partial")
    assert store.reconcile_orphan_payloads() == ("orphan.pt", "unfinished.tmp")
    assert not orphan.exists()
    assert not temporary.exists()
    quarantined = tuple(store.orphan_quarantine_dir.iterdir())
    assert len(quarantined) == 2
    assert {path.read_bytes() for path in quarantined} == {b"orphan", b"partial"}


def test_storage_stats_report_filesystem_capacity(tmp_path):
    store = LongTermMemory(tmp_path)
    store.store_tensor(torch.ones(128), provenance="test:stats")
    stats = store.stats()
    assert stats.record_count == 1
    assert stats.payload_bytes > 0
    assert stats.database_bytes >= 0
    assert stats.available_bytes > 0
