import platform
import torch
import numpy as np

from perception.sensor_packet import MultimodalObservation, SensorPacket


class MultimodalStreamCapture:
    """Cross-platform sensor capture with an explicit packet API.

    read_packets() is the canonical API. read_all() remains a deprecated
    compatibility adapter and cannot preserve modality validity.
    """

    def __init__(self, hidden_dim: int = 1024, device: str = "cpu"):
        self.hidden_dim = int(hidden_dim)
        self.device = torch.device(device)
        generator = torch.Generator(device="cpu").manual_seed(20261217)
        self.screen_proj = (torch.randn(3 * 64 * 64, hidden_dim, generator=generator) * 0.01).to(self.device)
        self.cam_proj = (torch.randn(3 * 64 * 64, hidden_dim, generator=generator) * 0.01).to(self.device)
        self.audio_proj = (torch.randn(1600, hidden_dim, generator=generator) * 0.01).to(self.device)

    def _screen_packet(self):
        try:
            import mss
            with mss.mss() as capture:
                frame = np.asarray(capture.grab(capture.monitors[1]))[:, :, :3].copy()
            return SensorPacket.success("screen", torch.from_numpy(frame), source="mss:primary-display")
        except Exception as exc:
            return SensorPacket.failure("screen", f"{type(exc).__name__}: {exc}", source="mss")

    def _camera_packet(self):
        cap = None
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            ok, frame = cap.read()
            if not ok or frame is None:
                return SensorPacket.failure("camera", "camera returned no frame", source="opencv:camera-0")
            return SensorPacket.success("camera", torch.from_numpy(frame.copy()), source="opencv:camera-0")
        except Exception as exc:
            return SensorPacket.failure("camera", f"{type(exc).__name__}: {exc}", source="opencv")
        finally:
            if cap is not None:
                cap.release()

    def _microphone_packet(self):
        try:
            import sounddevice as sd
            recording = sd.rec(1600, samplerate=16000, channels=1, dtype="float32", blocking=True)
            return SensorPacket.success("microphone", torch.from_numpy(recording.copy()).reshape(-1),
                                        source="sounddevice:default-input-16000hz")
        except Exception as exc:
            return SensorPacket.failure("microphone", f"{type(exc).__name__}: {exc}", source="sounddevice")

    def read_packets(self):
        """Return timestamped raw packets; failed sensors have valid=False and payload=None."""
        system = platform.system()
        loopback = SensorPacket.failure(
            "system_audio", f"loopback adapter is not configured for {system}",
            source=f"{system}:loopback-unconfigured",
        )
        return MultimodalObservation(
            screen=self._screen_packet(), camera=self._camera_packet(),
            microphone=self._microphone_packet(), system_audio=loopback,
        )

    def _empty(self):
        return torch.zeros(1, self.hidden_dim, device=self.device)

    def _legacy_image_embedding(self, packet, projection):
        if not packet.valid:
            return self._empty()
        import cv2
        resized = cv2.resize(packet.payload.numpy(), (64, 64)).astype(np.float32) / 255.0
        flat = torch.from_numpy(resized).permute(2, 0, 1).reshape(1, -1).to(self.device)
        return flat @ projection

    def read_all(self):
        """Deprecated: use read_packets() so missing modalities are not encoded as zeros."""
        observation = self.read_packets()
        try:
            screen = self._legacy_image_embedding(observation.screen, self.screen_proj)
        except Exception:
            screen = self._empty()
        try:
            camera = self._legacy_image_embedding(observation.camera, self.cam_proj)
        except Exception:
            camera = self._empty()
        try:
            audio = (observation.microphone.payload.reshape(1, -1).to(self.device) @ self.audio_proj
                     if observation.microphone.valid else self._empty())
        except Exception:
            audio = self._empty()
        return screen, camera, audio
