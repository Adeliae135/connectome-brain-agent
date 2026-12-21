"""Bridge timestamped sensory windows into raw and learned long-term memory.

Raw observations are archived before encoding. Encoders are injected by the
caller, keeping model lifecycle/device choices outside the storage layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping
import json

import numpy as np
import torch

from memory.long_term_memory import LongTermMemory, LongTermMemoryRecord
from memory.multimodal_sensory_archive import (
    MultimodalSensoryArchive,
    SensoryAssociation,
    SensoryEventRecord,
)
from perception.alignment import SensorWindow
from perception.audio import AudioSensorEncoder
from perception.contracts import SensorBatch, SensorModality, SensorPacket, SensorStatus
from perception.vision import VisionSensorEncoder


_VISION_MODALITIES = frozenset({SensorModality.SCREEN, SensorModality.CAMERA})
_AUDIO_MODALITIES = frozenset({SensorModality.MICROPHONE, SensorModality.SYSTEM_AUDIO})


@dataclass(frozen=True)
class EncodedSensoryRecord:
    source_event_id: str
    memory_record: LongTermMemoryRecord
    modality: str
    timestamp_ns: int
    encoder_type: str


@dataclass(frozen=True)
class MultimodalIngestionResult:
    episode_id: str
    sensory_events: tuple[SensoryEventRecord, ...]
    encoded_records: tuple[EncodedSensoryRecord, ...]
    associations: tuple[SensoryAssociation, ...]
    skipped_invalid_packets: int


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"metadata value is not JSON-compatible: {type(value).__name__}")


def _serialize_payload(payload: Any) -> tuple[bytes, dict[str, Any]]:
    """Serialize arrays/tensors as raw contiguous bytes with reversible metadata."""
    if isinstance(payload, bytes):
        return payload, {"payload_encoding": "opaque_bytes"}
    if isinstance(payload, bytearray):
        return bytes(payload), {"payload_encoding": "opaque_bytes"}
    if isinstance(payload, torch.Tensor):
        tensor = payload.detach().to(device="cpu").contiguous()
        if tensor.dtype == torch.bfloat16:
            array = tensor.view(torch.uint16).numpy()
            dtype = "bfloat16"
        else:
            array = tensor.numpy()
            dtype = str(tensor.dtype).removeprefix("torch.")
        return array.tobytes(order="C"), {
            "payload_encoding": "raw_tensor",
            "payload_dtype": dtype,
            "payload_shape": list(tensor.shape),
        }
    if isinstance(payload, np.ndarray):
        if payload.dtype.hasobject:
            raise TypeError("object-dtype NumPy arrays cannot be archived as raw bytes")
        array = np.ascontiguousarray(payload)
        return array.tobytes(order="C"), {
            "payload_encoding": "raw_array",
            "payload_dtype": str(array.dtype),
            "payload_shape": list(array.shape),
        }
    raise TypeError(
        "sensory payload must be bytes, bytearray, NumPy array, or torch.Tensor"
    )


class MultimodalMemoryIngestor:
    """Persist and encode all valid packets in one already-aligned sensor window.

    Each original packet is retained independently. Vision/audio encoders are
    called per packet so no frame or audio segment is silently dropped by
    latest-packet selection in the batch-level convenience encoders.
    """

    def __init__(
        self,
        sensory_archive: MultimodalSensoryArchive,
        feature_memory: LongTermMemory,
        *,
        vision_encoder: VisionSensorEncoder | None = None,
        audio_encoder: AudioSensorEncoder | None = None,
        association_window_ns: int = 100_000_000,
        encoder_versions: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(sensory_archive, MultimodalSensoryArchive):
            raise TypeError("sensory_archive must be a MultimodalSensoryArchive")
        if not isinstance(feature_memory, LongTermMemory):
            raise TypeError("feature_memory must be a LongTermMemory")
        if vision_encoder is not None and not isinstance(vision_encoder, VisionSensorEncoder):
            raise TypeError("vision_encoder must be a VisionSensorEncoder")
        if audio_encoder is not None and not isinstance(audio_encoder, AudioSensorEncoder):
            raise TypeError("audio_encoder must be an AudioSensorEncoder")
        if isinstance(association_window_ns, bool) or not isinstance(association_window_ns, int) or association_window_ns < 0:
            raise ValueError("association_window_ns must be a non-negative integer")
        self.sensory_archive = sensory_archive
        self.feature_memory = feature_memory
        self.vision_encoder = vision_encoder
        self.audio_encoder = audio_encoder
        self.association_window_ns = association_window_ns
        self.encoder_versions = dict(encoder_versions or {})

    @staticmethod
    def _normalized_modality(modality: SensorModality) -> str:
        if modality in _VISION_MODALITIES:
            return "vision"
        if modality in _AUDIO_MODALITIES:
            return "audio"
        return "other"

    @staticmethod
    def _media_type(modality: SensorModality, metadata: Mapping[str, Any]) -> str:
        supplied = metadata.get("media_type")
        if isinstance(supplied, str) and supplied.strip():
            return supplied
        if modality in _VISION_MODALITIES:
            return "application/x-raw-image-array"
        if modality in _AUDIO_MODALITIES:
            return "application/x-raw-audio-array"
        return "application/octet-stream"

    def _encode_packet(
        self, packet: SensorPacket, timestamp_ns: int, event_id: str, episode_id: str
    ) -> EncodedSensoryRecord | None:
        batch = SensorBatch((packet,), timestamp_ns=timestamp_ns)
        modality = self._normalized_modality(packet.modality)
        if modality == "vision" and self.vision_encoder is not None:
            output = self.vision_encoder.encode(batch)
            embedding = output.screen if packet.modality is SensorModality.SCREEN else output.camera
            encoder_type = "self_supervised_vision"
            encoder_version = self.encoder_versions.get("vision", "unspecified")
        elif modality == "audio" and self.audio_encoder is not None:
            output = self.audio_encoder.encode(batch)
            embedding = output.audio
            encoder_type = "self_supervised_audio"
            encoder_version = self.encoder_versions.get("audio", "unspecified")
        else:
            return None
        if embedding is None:
            return None
        if not torch.is_tensor(embedding) or embedding.numel() == 0:
            raise TypeError("encoder must return a non-empty torch.Tensor embedding")
        embedding = embedding.detach().to(device="cpu").contiguous()
        if not torch.isfinite(embedding).all().item():
            raise ValueError("encoder produced a non-finite sensory embedding")
        record = self.feature_memory.store_tensor(
            embedding,
            memory_type="episodic",
            provenance=f"{encoder_type}:{encoder_version}",
            metadata={
                "episode_id": episode_id,
                "source_event_id": event_id,
                "source_modality": packet.modality.value,
                "timestamp_ns": timestamp_ns,
                "encoder_type": encoder_type,
                "encoder_version": encoder_version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "embedding_shape": list(embedding.shape),
            },
        )
        return EncodedSensoryRecord(
            event_id, record, modality, timestamp_ns, encoder_type
        )

    def ingest(self, window: SensorWindow, *, episode_id: str) -> MultimodalIngestionResult:
        if not isinstance(window, SensorWindow):
            raise TypeError("window must be a SensorWindow")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")

        events: list[SensoryEventRecord] = []
        encoded: list[EncodedSensoryRecord] = []
        skipped = 0
        event_times: list[tuple[SensoryEventRecord, int, str]] = []

        for aligned in window.valid_packets:
            packet = aligned.packet
            raw_payload, encoding_metadata = _serialize_payload(packet.payload)
            packet_metadata = _json_safe(dict(packet.metadata))
            metadata = {
                **packet_metadata,
                **encoding_metadata,
                "sensor_modality": packet.modality.value,
                "sensor_source": packet.source,
                "sensor_sequence": packet.sequence,
                "clock_offset_ns": aligned.clock_offset_ns,
                "original_timestamp_ns": packet.timestamp_ns,
            }
            event = self.sensory_archive.store_event(
                raw_payload,
                episode_id=episode_id,
                modality=self._normalized_modality(packet.modality),
                timestamp_ns=aligned.aligned_timestamp_ns,
                media_type=self._media_type(packet.modality, packet.metadata),
                metadata=metadata,
            )
            events.append(event)
            event_times.append((event, aligned.aligned_timestamp_ns, event.modality))
            result = self._encode_packet(
                packet, aligned.aligned_timestamp_ns, event.event_id, episode_id
            )
            if result is not None:
                encoded.append(result)

        visual = sorted(
            (item for item in event_times if item[2] == "vision"),
            key=lambda item: item[1],
        )
        auditory = sorted(
            (item for item in event_times if item[2] == "audio"),
            key=lambda item: item[1],
        )
        associations: list[SensoryAssociation] = []
        right_start = 0
        for vision_event, vision_time, _ in visual:
            while right_start < len(auditory) and auditory[right_start][1] < vision_time - self.association_window_ns:
                right_start += 1
            index = right_start
            while index < len(auditory) and auditory[index][1] <= vision_time + self.association_window_ns:
                audio_event, audio_time, _ = auditory[index]
                delta = audio_time - vision_time
                associations.append(
                    self.sensory_archive.associate_events(
                        vision_event.event_id,
                        audio_event.event_id,
                        relation="temporally_coincident",
                        metadata={
                            "alignment_delta_ns": delta,
                            "association_window_ns": self.association_window_ns,
                            "alignment_basis": "corrected_sensor_timestamps",
                        },
                    )
                )
                index += 1

        invalid_count = sum(
            1
            for modality_packets in window.packets_by_modality.values()
            for aligned in modality_packets
            if aligned.packet.status is not SensorStatus.VALID
        )
        return MultimodalIngestionResult(
            episode_id,
            tuple(events),
            tuple(encoded),
            tuple(associations),
            invalid_count,
        )


__all__ = [
    "EncodedSensoryRecord",
    "MultimodalIngestionResult",
    "MultimodalMemoryIngestor",
]
