import pytest

from perception import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.alignment import TimestampedSensorWindowAssembler


def packet(modality, timestamp, sequence, source=None, status=SensorStatus.VALID):
    return SensorPacket(
        modality=modality,
        timestamp_ns=timestamp,
        sequence=sequence,
        source=source or modality.value,
        status=status,
        payload=b"sample" if status is SensorStatus.VALID else None,
    )


def test_aligns_out_of_order_packets_and_sorts_by_corrected_timestamp():
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        max_lateness_ns=50,
        required_modalities=(SensorModality.SCREEN, SensorModality.MICROPHONE),
    )
    batch = SensorBatch((
        packet(SensorModality.SCREEN, 190, 2),
        packet(SensorModality.MICROPHONE, 150, 1),
        packet(SensorModality.SCREEN, 170, 1),
    ))
    assert assembler.ingest(batch) == 3
    window = assembler.build_window(end_timestamp_ns=200)
    assert [item.aligned_timestamp_ns for item in window.packets_by_modality[SensorModality.SCREEN]] == [170, 190]
    assert window.missing_modalities == ()
    assert assembler.pending_count == 0


def test_applies_source_clock_offsets_before_alignment():
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        clock_offsets_ns={"camera-clock": 20},
        required_modalities=(SensorModality.CAMERA,),
    )
    assembler.ingest(SensorBatch((
        packet(SensorModality.CAMERA, 80, 1, source="camera-clock"),
    )))
    window = assembler.build_window(end_timestamp_ns=100)
    aligned = window.packets_by_modality[SensorModality.CAMERA][0]
    assert aligned.aligned_timestamp_ns == 100
    assert aligned.clock_offset_ns == 20
    assert window.missing_modalities == ()


def test_rejects_duplicates_and_packets_outside_lateness_bound():
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        max_lateness_ns=10,
        required_modalities=(SensorModality.SCREEN,),
    )
    first = packet(SensorModality.SCREEN, 100, 1)
    assert assembler.ingest(SensorBatch((first,))) == 1
    assert assembler.ingest(SensorBatch((first,))) == 0
    assert assembler.ingest(SensorBatch((packet(SensorModality.SCREEN, 80, 2),))) == 0
    assert assembler.duplicate_count == 1
    assert assembler.late_count == 1


def test_preserves_invalid_packets_but_marks_modality_missing():
    assembler = TimestampedSensorWindowAssembler(window_duration_ns=100)
    invalid = packet(
        SensorModality.CAMERA, 90, 1, status=SensorStatus.PERMISSION_DENIED
    )
    assembler.ingest(SensorBatch((invalid,)))
    window = assembler.build_window(end_timestamp_ns=100)
    assert window.packets_by_modality[SensorModality.CAMERA][0].packet is invalid
    assert SensorModality.CAMERA in window.missing_modalities
    assert len(window.valid_packets) == 0


def test_discards_stale_packets_and_keeps_future_packets_buffered():
    assembler = TimestampedSensorWindowAssembler(window_duration_ns=20)
    assembler.ingest(SensorBatch((
        packet(SensorModality.SCREEN, 10, 1),
        packet(SensorModality.SCREEN, 90, 2),
        packet(SensorModality.SCREEN, 120, 3),
    )))
    window = assembler.build_window(end_timestamp_ns=100)
    assert [item.aligned_timestamp_ns for item in window.packets_by_modality[SensorModality.SCREEN]] == [90]
    assert assembler.stale_count == 1
    assert assembler.pending_count == 1
    later = assembler.build_window(end_timestamp_ns=130)
    assert [item.aligned_timestamp_ns for item in later.packets_by_modality[SensorModality.SCREEN]] == [120]


def test_rejects_invalid_configuration_and_window_end():
    with pytest.raises(ValueError):
        TimestampedSensorWindowAssembler(window_duration_ns=0)
    assembler = TimestampedSensorWindowAssembler(window_duration_ns=10)
    with pytest.raises(ValueError):
        assembler.build_window(end_timestamp_ns=-1)


def test_packet_order_within_one_batch_does_not_change_lateness_acceptance():
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        max_lateness_ns=0,
        required_modalities=(SensorModality.SCREEN,),
    )
    assert assembler.ingest(SensorBatch((
        packet(SensorModality.SCREEN, 200, 2),
        packet(SensorModality.SCREEN, 100, 1),
    ))) == 2
    window = assembler.build_window(end_timestamp_ns=200)
    assert [item.aligned_timestamp_ns for item in window.packets_by_modality[SensorModality.SCREEN]] == [100, 200]


def test_duration_and_lateness_require_integer_nanoseconds():
    with pytest.raises(ValueError):
        TimestampedSensorWindowAssembler(window_duration_ns=1.5)
    with pytest.raises(ValueError):
        TimestampedSensorWindowAssembler(window_duration_ns=10, max_lateness_ns=0.5)


def test_duplicate_identity_history_is_bounded_for_long_running_streams():
    assembler = TimestampedSensorWindowAssembler(
        window_duration_ns=100,
        max_lateness_ns=100,
        max_seen_identities=2,
        required_modalities=(SensorModality.SCREEN,),
    )
    packets = (
        packet(SensorModality.SCREEN, 10, 1, source="display"),
        packet(SensorModality.SCREEN, 20, 2, source="display"),
        packet(SensorModality.SCREEN, 30, 3, source="display"),
    )
    assert assembler.ingest(SensorBatch(packets)) == 3
    assert len(assembler._seen) == 2
    assert len(assembler._seen_order) == 2

    # The oldest identity has aged out of the bounded duplicate horizon.
    assert assembler.ingest(SensorBatch((packets[0],))) == 1
    assert len(assembler._seen) <= 2


def test_duplicate_history_capacity_must_be_positive():
    with pytest.raises(ValueError, match="max_seen_identities"):
        TimestampedSensorWindowAssembler(
            window_duration_ns=10, max_seen_identities=0
        )
