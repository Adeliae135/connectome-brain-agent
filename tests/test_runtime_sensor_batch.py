import asyncio

from perception import (
    SensorBatch,
    SensorEmbeddingBatch,
    SensorModality,
    SensorPacket,
    SensorStatus,
)
from runtime import BrainDaemon


class PacketSensors:
    def __init__(self, batch):
        self.batch = batch

    def read_all(self):
        return self.batch


class Agent:
    def __init__(self):
        self.step_calls = []
        self.text_calls = []

    def process_text_sequence(
        self, text, ssm_state, max_new_bytes, cortex_state=None,
        return_cortex_state=False,
    ):
        self.text_calls.append(text)
        result = ("answer", "text-context", "ssm-text")
        return (*result, "cortex-text") if return_cortex_state else result

    def step(
        self, screen, camera, audio, text_context, prev_state, prev_prediction,
        ssm_state, cortex_state=None, return_cortex_state=False,
    ):
        self.step_calls.append((screen, camera, audio, text_context))
        result = ("action", "state", "prediction", "ssm-step", 0.7, "SENSORY_GO")
        return (*result, "cortex-step") if return_cortex_state else result


class Executor:
    def execute(self, action, skills):
        return "executed:" + str(action)


class Encoder:
    def __init__(self):
        self.batches = []

    def encode(self, batch):
        self.batches.append(batch)
        return SensorEmbeddingBatch(
            screen="screen-embedding",
            camera="camera-embedding",
            audio="audio-embedding",
            source_timestamp_ns=batch.timestamp_ns,
            source_sequences=tuple(
                (packet.modality.value, packet.sequence, packet.status.value)
                for packet in batch.packets
            ),
        )


def make_batch():
    valid_screen = SensorPacket(
        modality=SensorModality.SCREEN,
        timestamp_ns=100,
        monotonic_ns=50,
        sequence=3,
        source="display-0",
        status=SensorStatus.VALID,
        payload=b"raw-screen",
    )
    unavailable_camera = SensorPacket.unavailable(
        SensorModality.CAMERA,
        source="camera-0",
        sequence=7,
        status=SensorStatus.PERMISSION_DENIED,
        error="camera permission denied",
    )
    return SensorBatch((valid_screen, unavailable_camera), timestamp_ns=110)


def test_raw_sensor_batch_without_encoder_runs_text_only_and_reports_status():
    async def scenario():
        agent = Agent()
        responses = []
        daemon = BrainDaemon(
            agent=agent,
            sensors=PacketSensors(make_batch()),
            executor=Executor(),
            on_response=responses.append,
            idle_interval=10,
        )
        runner = asyncio.create_task(daemon.run(max_cycles=1))
        await daemon.submit_text("hello")
        await runner

        assert agent.text_calls == ["hello"]
        assert agent.step_calls == []
        assert responses[-1]["mode"] == "TEXT_ONLY_SENSOR_ENCODER_UNAVAILABLE"
        assert responses[-1]["action"].startswith("NOT_EXECUTED")
        assert responses[-1]["sensor_packets"][0]["status"] == "valid"
        assert responses[-1]["sensor_packets"][1]["status"] == "permission_denied"
        assert daemon.session.ssm_state == "ssm-text"

    asyncio.run(scenario())


def test_sensor_batch_encoder_outputs_are_passed_to_agent_without_losing_provenance():
    async def scenario():
        agent = Agent()
        encoder = Encoder()
        responses = []
        batch = make_batch()
        daemon = BrainDaemon(
            agent=agent,
            sensors=PacketSensors(batch),
            sensor_encoder=encoder,
            executor=Executor(),
            on_response=responses.append,
            idle_interval=10,
        )
        runner = asyncio.create_task(daemon.run(max_cycles=1))
        await daemon.submit_text("hello")
        await runner

        assert encoder.batches == [batch]
        assert agent.step_calls == [
            ("screen-embedding", "camera-embedding", "audio-embedding", "text-context")
        ]
        assert responses[0]["mode"] == "SENSORY_GO"
        assert responses[0]["action"] == "executed:action"
        assert responses[0]["sensor_packets"][1]["error"] == "camera permission denied"

    asyncio.run(scenario())


def test_sensor_embedding_batch_preserves_missing_modality_as_none():
    encoded = SensorEmbeddingBatch(
        screen=None,
        camera="camera",
        audio="audio",
        source_timestamp_ns=1,
        source_sequences=(("screen", 0, "unavailable"),),
    )
    assert encoded.screen is None
    assert encoded.camera == "camera"


def test_daemon_without_sensor_source_reports_text_only_reason():
    async def scenario():
        agent = Agent()
        responses = []
        daemon = BrainDaemon(
            agent=agent,
            sensors=None,
            executor=Executor(),
            on_response=responses.append,
            idle_interval=10,
        )
        runner = asyncio.create_task(daemon.run(max_cycles=1))
        await daemon.submit_text("hello")
        await runner

        assert agent.text_calls == ["hello"]
        assert agent.step_calls == []
        assert responses[0]["sensor_input_state"] == "NO_SENSOR_SOURCE"
        assert responses[0]["action"] == "NOT_EXECUTED: no sensor source is configured"

    asyncio.run(scenario())
