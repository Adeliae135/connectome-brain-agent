import pytest

from perception import (
    EncodedSensorySignal,
    EncoderDescriptor,
    SensorBatch,
    SensorModality,
    SensorPacket,
    SensorStatus,
    SensoryCortex,
    SensoryDomain,
    SensoryQuality,
    SpatialReference,
    default_sensory_domain,
)


class StubEncoder:
    def __init__(self, modality=SensorModality.TEXT, *, wrong_provenance=False):
        self._descriptor = EncoderDescriptor(
            modality=modality,
            encoder_id="stub",
            version="1.0",
            output_dim=3,
            output_kind="vector",
            normalized=True,
        )
        self.wrong_provenance = wrong_provenance

    @property
    def descriptor(self):
        return self._descriptor

    def encode(self, packet):
        return EncodedSensorySignal(
            modality=packet.modality,
            source="wrong-source" if self.wrong_provenance else packet.source,
            sequence=packet.sequence,
            timestamp_ns=packet.timestamp_ns,
            encoder_id=self.descriptor.encoder_id,
            encoder_version=self.descriptor.version,
            representation=(0.1, 0.2, 0.3),
        )


def text_packet(sequence=0):
    return SensorPacket(
        modality=SensorModality.TEXT,
        timestamp_ns=100 + sequence,
        sequence=sequence,
        source="user-text",
        status=SensorStatus.VALID,
        payload="hello sensory cortex",
    )


def test_sensory_cortex_dispatches_to_matching_encoder_and_adds_domain():
    cortex = SensoryCortex()
    cortex.register_encoder(StubEncoder())
    result = cortex.process(SensorBatch((text_packet(),), timestamp_ns=101))

    assert len(result.signals) == 1
    assert result.signals[0].representation == (0.1, 0.2, 0.3)
    assert result.signals[0].domain is SensoryDomain.LINGUISTIC
    assert result.unsupported_packets == ()
    assert result.invalid_packets == ()


def test_unsupported_and_unavailable_inputs_are_explicit_not_zero_filled():
    cortex = SensoryCortex()
    unavailable = SensorPacket.unavailable(
        SensorModality.TOUCH, source="tactile-array", status=SensorStatus.UNAVAILABLE,
    )
    result = cortex.process(SensorBatch((text_packet(), unavailable)))

    assert result.signals == ()
    assert result.unsupported_packets == (text_packet(),)
    assert result.invalid_packets == (unavailable,)


def test_encoder_registration_is_one_per_modality_unless_replaced():
    cortex = SensoryCortex()
    cortex.register_encoder(StubEncoder())
    with pytest.raises(ValueError, match="already registered"):
        cortex.register_encoder(StubEncoder())
    cortex.register_encoder(StubEncoder(), replace=True)
    assert cortex.registered_modalities == (SensorModality.TEXT,)
    assert cortex.unregister_encoder(SensorModality.TEXT) is not None
    assert cortex.registered_modalities == ()


def test_encoder_output_must_preserve_source_provenance():
    cortex = SensoryCortex()
    cortex.register_encoder(StubEncoder(wrong_provenance=True))
    with pytest.raises(ValueError, match="provenance"):
        cortex.process(SensorBatch((text_packet(),)))


def test_spatial_reference_and_quality_validate_units_and_ranges():
    frame = SpatialReference(
        frame_id="robot-base",
        axes=("x", "y", "z"),
        unit="millimeter",
        handedness="right",
    )
    assert frame.unit == "millimeter"
    with pytest.raises(ValueError, match="handedness"):
        SpatialReference("bad", ("x",), "unit", "unknown")
    with pytest.raises(ValueError, match="confidence"):
        SensoryQuality(confidence=1.1)


def test_sensor_modality_includes_future_senses_without_claiming_support():
    expected = {
        SensorModality.TOUCH, SensorModality.SMELL, SensorModality.TASTE,
        SensorModality.PROPRIOCEPTION, SensorModality.INTEROCEPTION,
        SensorModality.SYSTEM_TELEMETRY,
    }
    assert expected.issubset(set(SensorModality))
    assert default_sensory_domain(SensorModality.INTEROCEPTION) is SensoryDomain.INTERNAL
    assert default_sensory_domain(SensorModality.SYSTEM_TELEMETRY) is SensoryDomain.INTERNAL
    assert default_sensory_domain(SensorModality.PROPRIOCEPTION) is SensoryDomain.PROPRIOCEPTIVE


def test_encoder_representation_must_match_declared_output_dimension():
    class WrongDimensionEncoder(StubEncoder):
        def encode(self, packet):
            return EncodedSensorySignal(
                modality=packet.modality,
                source=packet.source,
                sequence=packet.sequence,
                timestamp_ns=packet.timestamp_ns,
                encoder_id=self.descriptor.encoder_id,
                encoder_version=self.descriptor.version,
                representation=(0.1, 0.2),
            )

    cortex = SensoryCortex()
    cortex.register_encoder(WrongDimensionEncoder())
    with pytest.raises(ValueError, match="shape"):
        cortex.process(SensorBatch((text_packet(),)))
