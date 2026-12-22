import pytest

from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from dataclasses import dataclass

from perception.contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.sensory_cortex import SensoryCortex
from perception.sensory_stream import SensoryStreamRuntime

@dataclass(frozen=True)
class Decision:
    modality: SensorModality
    timestamp_ns: int
    should_process: bool = True


class Controller:
    def evaluate(self, modality, timestamp_ns, *, prediction_error, novelty, quality):
        return Decision(modality, timestamp_ns)


def packet(sequence, *, status=SensorStatus.VALID):
    values = dict(
        modality=SensorModality.SCREEN,
        timestamp_ns=sequence + 1,
        sequence=sequence,
        source="test-screen",
        status=status,
    )
    if status is SensorStatus.VALID:
        values["payload"] = b"frame"
    return SensorPacket(**values)


class SingleBatchAdapter:
    def __init__(self, packets):
        self.packets = tuple(packets)

    def read_all(self):
        return SensorBatch(self.packets, timestamp_ns=100)


def test_sensory_stream_archives_raw_capture_before_queue_filtering(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    packets = [packet(0), packet(1)]
    runtime = SensoryStreamRuntime(
        SingleBatchAdapter(packets),
        SensoryCortex(),
        Controller(),
        queue_capacity=1,
        sensory_archive=archive,
        archive_episode_id="episode-raw",
    )

    result = runtime.step()

    assert len(result.archived_event_ids) == 2
    assert len(result.archived_events) == 2
    assert tuple(item.event_id for item in result.archived_events) == result.archived_event_ids
    assert [
        (item.episode_id, item.modality, item.source, item.sequence, item.timestamp_ns)
        for item in result.archived_events
    ] == [
        ("episode-raw", SensorModality.SCREEN, "test-screen", 0, 1),
        ("episode-raw", SensorModality.SCREEN, "test-screen", 1, 2),
    ]
    records = tuple(archive.iter_events(episode_id="episode-raw"))
    assert {record.event_id for record in records} == set(result.archived_event_ids)
    assert [archive.load_payload(record.event_id) for record in records] == [b"frame", b"frame"]
    assert all(record.modality == "vision" for record in records)
    assert [record.metadata["sensor_modality"] for record in records] == ["screen", "screen"]
    # The queue may drop a packet, but capture-time archival happens first.
    assert result.dropped_count == 1


def test_sensory_stream_does_not_archive_unavailable_packets(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    unavailable = packet(0, status=SensorStatus.UNAVAILABLE)
    runtime = SensoryStreamRuntime(
        SingleBatchAdapter([unavailable]),
        SensoryCortex(),
        Controller(),
        sensory_archive=archive,
        archive_episode_id="episode-invalid",
    )

    result = runtime.step()

    assert result.archived_event_ids == ()
    assert tuple(archive.iter_events(episode_id="episode-invalid")) == ()


def test_sensory_stream_requires_bytes_or_an_explicit_payload_encoder(tmp_path):
    archive = MultimodalSensoryArchive(tmp_path)
    non_bytes = SensorPacket(
        modality=SensorModality.SCREEN,
        timestamp_ns=1,
        sequence=0,
        source="screen",
        status=SensorStatus.VALID,
        payload={"pixels": [1, 2, 3]},
    )
    runtime = SensoryStreamRuntime(
        SingleBatchAdapter([non_bytes]),
        SensoryCortex(),
        Controller(),
        sensory_archive=archive,
        archive_episode_id="episode-encoded",
    )

    with pytest.raises(TypeError, match="archive_payload_encoder"):
        runtime.step()

    encoded_runtime = SensoryStreamRuntime(
        SingleBatchAdapter([non_bytes]),
        SensoryCortex(),
        Controller(),
        sensory_archive=archive,
        archive_episode_id=lambda item: f"episode-{item.source}",
        archive_payload_encoder=lambda item: bytes(item.payload["pixels"]),
    )
    result = encoded_runtime.step()
    assert len(result.archived_event_ids) == 1
    assert archive.load_payload(result.archived_event_ids[0]) == bytes([1, 2, 3])


def test_archive_options_are_rejected_without_an_archive():
    with pytest.raises(ValueError, match="require sensory_archive"):
        SensoryStreamRuntime(
            SingleBatchAdapter([packet(0)]),
            SensoryCortex(),
            Controller(),
            archive_episode_id="episode-without-archive",
        )
