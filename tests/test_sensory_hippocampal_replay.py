import dataclasses

import pytest
import torch

from core.sleep_runtime import HippocampalEpisodicReplayBuffer
from memory.long_term_memory import LongTermMemory
from memory.multimodal_sensory_archive import MultimodalSensoryArchive
from perception.contracts import SensorModality
from perception.sensory_archive_replay import (
    ReplayedSensoryEvent,
    SensoryArchiveReplayAdapter,
    SensoryArchiveReplayResult,
)
from perception.sensory_cortex import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensoryCortex,
)
from perception.sensory_hippocampal_replay import (
    SensoryHippocampalReplayBridge,
    SensoryTracePersistenceError,
)


class _Encoder:
    def __init__(self, version="1"):
        self.descriptor = EncoderDescriptor(
            modality=SensorModality.SCREEN,
            encoder_id="bridge-test",
            version=version,
            output_dim=2,
        )

    def encode(self, packet):
        return EncodedSensorySignal(
            modality=packet.modality,
            source=packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=torch.tensor(packet.payload, dtype=torch.float32),
        )


def _replay(tmp_path, *, count=2, version="1"):
    archive = MultimodalSensoryArchive(tmp_path / "archive")
    for index in range(count):
        archive.store_event(
            bytes([index + 1, index + 2]),
            episode_id="episode-A",
            modality="vision",
            timestamp_ns=100 + index * 10,
            media_type="application/octet-stream",
            event_id=f"event-{index}",
            metadata={
                "sensor_modality": "screen",
                "source": "display-0",
                "sequence": index,
                "status": "valid",
            },
        )
    cortex = SensoryCortex()
    cortex.register_encoder(_Encoder(version))
    adapter = SensoryArchiveReplayAdapter(
        archive,
        cortex,
        payload_decoders={
            SensorModality.SCREEN: lambda raw, metadata: [float(raw[0]), float(raw[1])]
        },
    )
    return adapter.replay(episode_id="episode-A", limit=20)


def _build(replay, *, aggregator_version="1", window_ns=100, created_step=7):
    return SensoryHippocampalReplayBridge().build_candidates(
        replay,
        window_ns=window_ns,
        trace_encoder=lambda signals: torch.stack(
            [signal.representation for signal in signals]
        ).mean(dim=0, keepdim=True),
        aggregator_id="mean-window",
        aggregator_version=aggregator_version,
        hidden_dim=2,
        created_step=created_step,
    )


def test_window_aggregation_preserves_structured_event_and_encoder_provenance(tmp_path):
    replay = _replay(tmp_path, count=2)
    candidates = _build(replay)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.event_ids == ("event-0", "event-1")
    assert candidate.trace.embedding.shape == (1, 2)
    assert candidate.trace.metadata["episode_id"] == "episode-A"
    assert [item["event_id"] for item in candidate.trace.metadata["archive_events"]] == [
        "event-0", "event-1"
    ]
    assert candidate.trace.metadata["archive_events"][0]["encoder_version"] == "1"


def test_commit_persists_before_bounded_buffer_and_is_idempotent(tmp_path):
    replay = _replay(tmp_path)
    candidates = _build(replay)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    bridge = SensoryHippocampalReplayBridge()

    first = bridge.commit(candidates, long_term_memory=memory, replay_buffer=buffer)
    second = bridge.commit(candidates, long_term_memory=memory, replay_buffer=buffer)

    trace = candidates[0].trace
    record = memory.get_record(trace.trace_id)
    assert record is not None
    assert record.metadata["source_event_ids"] == ["event-0", "event-1"]
    assert torch.equal(memory.load_tensor(trace.trace_id), trace.embedding)
    assert first.inserted_trace_ids == (trace.trace_id,)
    assert second.already_present_trace_ids == (trace.trace_id,)
    assert len(buffer) == 1


def test_encoder_version_mismatch_in_one_window_is_rejected(tmp_path):
    replay = _replay(tmp_path, count=2)
    first = replay.events[0]
    second = replay.events[1]
    changed = dataclasses.replace(second.signal, encoder_version="2")
    mixed = SensoryArchiveReplayResult(
        replay.episode_id,
        (first, dataclasses.replace(second, signal=changed)),
        replay.encoded,
    )
    with pytest.raises(ValueError, match="cannot mix encoder versions"):
        _build(mixed)


def test_incompatible_aggregator_versions_cannot_mix_in_buffer(tmp_path):
    replay = _replay(tmp_path)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    bridge = SensoryHippocampalReplayBridge()
    bridge.commit(_build(replay), long_term_memory=memory, replay_buffer=buffer)
    incompatible = _build(replay, aggregator_version="2")

    with pytest.raises(ValueError, match="incompatible aggregator versions"):
        bridge.commit(incompatible, long_term_memory=memory, replay_buffer=buffer)


def test_partial_ltm_failure_leaves_active_buffer_unchanged_and_reports_durable_ids(tmp_path):
    replay = _replay(tmp_path, count=2)
    candidates = _build(replay, window_ns=10)
    assert len(candidates) == 2
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    original = memory.store_tensor
    calls = {"count": 0}

    def fail_second(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("simulated disk failure")
        return original(*args, **kwargs)

    memory.store_tensor = fail_second
    with pytest.raises(SensoryTracePersistenceError) as error:
        SensoryHippocampalReplayBridge().commit(
            candidates, long_term_memory=memory, replay_buffer=buffer
        )
    assert error.value.persisted_memory_ids == (candidates[0].trace.trace_id,)
    assert len(buffer) == 0
    assert memory.get_record(candidates[0].trace.trace_id) is not None


def test_persisted_candidates_can_be_retried_after_buffer_insert_failure(tmp_path):
    replay = _replay(tmp_path)
    candidates = _build(replay)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    original = buffer.add_many

    def fail_once(items):
        buffer.add_many = original
        raise RuntimeError("simulated buffer failure")

    buffer.add_many = fail_once
    bridge = SensoryHippocampalReplayBridge()
    with pytest.raises(RuntimeError, match="simulated buffer failure"):
        bridge.commit(candidates, long_term_memory=memory, replay_buffer=buffer)
    assert len(buffer) == 0
    report = bridge.commit(candidates, long_term_memory=memory, replay_buffer=buffer)
    assert report.inserted_trace_ids == (candidates[0].trace.trace_id,)
    assert len(buffer) == 1


def test_capacity_eviction_is_reported(tmp_path):
    replay = _replay(tmp_path, count=2)
    candidates = _build(replay, window_ns=10)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=1)
    bridge = SensoryHippocampalReplayBridge()

    later_candidate = dataclasses.replace(
        candidates[1],
        trace=dataclasses.replace(candidates[1].trace, created_step=8),
    )
    first = bridge.commit((candidates[0],), long_term_memory=memory, replay_buffer=buffer)
    second = bridge.commit((later_candidate,), long_term_memory=memory, replay_buffer=buffer)

    assert first.evicted_trace_ids == ()
    assert second.evicted_trace_ids == (candidates[0].trace.trace_id,)
    assert tuple(item.trace_id for item in buffer.traces()) == (later_candidate.trace.trace_id,)


def test_encoded_signal_must_match_archived_packet_provenance(tmp_path):
    replay = _replay(tmp_path, count=1)
    event = replay.events[0]
    changed = dataclasses.replace(event.signal, sequence=event.signal.sequence + 10)
    mismatched = SensoryArchiveReplayResult(
        replay.episode_id,
        (dataclasses.replace(event, signal=changed),),
        replay.encoded,
    )
    with pytest.raises(ValueError, match="does not match its archived packet"):
        _build(mismatched)


def test_reimport_after_sleep_replay_preserves_replay_count(tmp_path):
    replay = _replay(tmp_path)
    candidates = _build(replay)
    trace = dataclasses.replace(candidates[0].trace, replay_count=3)
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    buffer.add(trace)
    memory = LongTermMemory(tmp_path / "ltm")

    report = SensoryHippocampalReplayBridge().commit(
        candidates, long_term_memory=memory, replay_buffer=buffer
    )

    assert report.already_present_trace_ids == (trace.trace_id,)
    assert buffer.traces()[0].replay_count == 3


def test_incompatible_sensory_encoder_versions_cannot_mix_across_windows(tmp_path):
    first_replay = _replay(tmp_path / "first", count=1, version="1")
    second_replay = _replay(tmp_path / "second", count=1, version="2")
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    bridge = SensoryHippocampalReplayBridge()
    bridge.commit(_build(first_replay), long_term_memory=memory, replay_buffer=buffer)

    with pytest.raises(ValueError, match="incompatible sensory encoder versions"):
        bridge.commit(_build(second_replay), long_term_memory=memory, replay_buffer=buffer)


def test_durable_record_can_recover_buffer_after_process_restart(tmp_path):
    replay = _replay(tmp_path)
    candidates = _build(replay)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    bridge = SensoryHippocampalReplayBridge()
    original = buffer.add_many

    def fail_once(items):
        buffer.add_many = original
        raise RuntimeError("simulated interruption after persistence")

    buffer.add_many = fail_once
    with pytest.raises(RuntimeError, match="simulated interruption"):
        bridge.commit(candidates, long_term_memory=memory, replay_buffer=buffer)

    recovered = bridge.recover_persisted(
        (candidates[0].trace.trace_id,),
        long_term_memory=memory,
        replay_buffer=buffer,
    )

    assert recovered.inserted_trace_ids == (candidates[0].trace.trace_id,)
    assert buffer.traces()[0].metadata == candidates[0].trace.metadata


def test_candidate_building_enforces_event_and_window_bounds_before_encoding(tmp_path):
    replay = _replay(tmp_path, count=2)
    calls = {"count": 0}

    def encode(signals):
        calls["count"] += 1
        return torch.zeros((1, 2))

    bridge = SensoryHippocampalReplayBridge()
    with pytest.raises(ValueError, match="event bound"):
        bridge.build_candidates(
            replay, window_ns=10, trace_encoder=encode,
            aggregator_id="bounded", aggregator_version="1",
            hidden_dim=2, created_step=1, max_events=1,
        )
    with pytest.raises(ValueError, match="candidate bound"):
        bridge.build_candidates(
            replay, window_ns=10, trace_encoder=encode,
            aggregator_id="bounded", aggregator_version="1",
            hidden_dim=2, created_step=1, max_candidates=1,
        )
    assert calls["count"] == 0


def test_reimport_at_later_lifecycle_step_reuses_durable_trace_metadata(tmp_path):
    replay = _replay(tmp_path)
    memory = LongTermMemory(tmp_path / "ltm")
    buffer = HippocampalEpisodicReplayBuffer(capacity=4)
    bridge = SensoryHippocampalReplayBridge()
    first = _build(replay)
    bridge.commit(first, long_term_memory=memory, replay_buffer=buffer)

    later = _build(replay, created_step=99)
    report = bridge.commit(later, long_term_memory=memory, replay_buffer=buffer)

    assert report.already_present_trace_ids == (first[0].trace.trace_id,)
    assert buffer.traces()[0].created_step == first[0].trace.created_step
    assert len(tuple(memory.iter_records(memory_type="episodic"))) == 1


def test_eval_trace_encoder_runs_without_parameter_or_gradient_mutation(tmp_path):
    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, signals):
            values = torch.stack(
                [signal.representation for signal in signals]
            ).mean(dim=0, keepdim=True)
            return self.linear(values)

    replay = _replay(tmp_path)
    encoder = Projection().eval()
    before = {key: value.detach().clone() for key, value in encoder.state_dict().items()}
    bridge = SensoryHippocampalReplayBridge()

    bridge.build_candidates(
        replay,
        window_ns=100,
        trace_encoder=encoder,
        aggregator_id="projection",
        aggregator_version="1",
        hidden_dim=2,
        created_step=1,
    )

    assert all(torch.equal(before[key], value) for key, value in encoder.state_dict().items())
    assert all(parameter.grad is None for parameter in encoder.parameters())


def test_training_trace_encoder_module_is_rejected(tmp_path):
    class Projection(torch.nn.Module):
        def forward(self, signals):
            return torch.zeros((1, 2))

    with pytest.raises(ValueError, match="eval mode"):
        SensoryHippocampalReplayBridge().build_candidates(
            _replay(tmp_path),
            window_ns=100,
            trace_encoder=Projection().train(),
            aggregator_id="projection",
            aggregator_version="1",
            hidden_dim=2,
            created_step=1,
        )
