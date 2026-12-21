from perception import SensorModality
from perception.alignment import TimestampedSensorWindowAssembler


def test_new_sensory_modalities_do_not_become_implicitly_required():
    assembler = TimestampedSensorWindowAssembler(window_duration_ns=100)
    assert assembler.required_modalities == (
        SensorModality.SCREEN,
        SensorModality.CAMERA,
        SensorModality.MICROPHONE,
        SensorModality.SYSTEM_AUDIO,
    )
