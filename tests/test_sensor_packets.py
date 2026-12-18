import pytest
import torch
from datetime import datetime

from perception.sensor_packet import MultimodalObservation, SensorPacket


def test_packet_distinguishes_missing_from_measured_zero():
    measured = SensorPacket.success("screen", torch.zeros(3, 8, 8), source="test")
    missing = SensorPacket.failure("camera", "permission denied", source="test")
    assert measured.valid and torch.count_nonzero(measured.payload) == 0
    assert not missing.valid and missing.payload is None and missing.error == "permission denied"


def test_packet_requires_consistent_payload_and_timezone():
    with pytest.raises(ValueError, match="valid packet"):
        SensorPacket("screen", None, datetime.now().astimezone(), True, "test")
    with pytest.raises(ValueError, match="timezone-aware"):
        SensorPacket("screen", torch.ones(1), datetime.now(), True, "test")


def test_observation_reports_each_modality_independently():
    obs = MultimodalObservation(
        SensorPacket.success("screen", torch.ones(1), source="test"),
        SensorPacket.failure("camera", "off", source="test"),
        SensorPacket.success("microphone", torch.ones(10), source="test"),
        SensorPacket.failure("system_audio", "not configured", source="test"),
    )
    assert obs.validity == {"screen": True, "camera": False, "microphone": True, "system_audio": False}
