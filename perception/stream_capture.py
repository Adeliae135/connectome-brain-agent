import torch
import numpy as np
import warnings


class MultimodalStreamCapture:
    """Deprecated legacy capture path using deterministic random projections.

    This class is retained temporarily for external compatibility only. It is
    not a trained perception model and is not used by the default daemon or
    main demo. New integrations must use SensorBatch plus an explicit,
    evaluated SensorBatchEncoder. Missing devices still yield zero placeholders
    here, which is another reason this legacy API must not be used for inference.
    """

    def __init__(self, hidden_dim: int = 1024, device: str = "cpu"):
        warnings.warn(
            "MultimodalStreamCapture is deprecated; use timestamped SensorBatch "
            "adapters and an evaluated SensorBatchEncoder instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.hidden_dim = int(hidden_dim)
        self.device = torch.device(device)
        generator = torch.Generator(device="cpu").manual_seed(20261217)
        self.screen_proj = (
            torch.randn(3 * 64 * 64, hidden_dim, generator=generator) * 0.01
        ).to(self.device)
        self.cam_proj = (
            torch.randn(3 * 64 * 64, hidden_dim, generator=generator) * 0.01
        ).to(self.device)
        self.audio_proj = (
            torch.randn(1600, hidden_dim, generator=generator) * 0.01
        ).to(self.device)

    def _empty(self) -> torch.Tensor:
        return torch.zeros(1, self.hidden_dim, device=self.device)

    def _capture_screen_tensor(self) -> torch.Tensor:
        try:
            import mss
            import cv2

            with mss.mss() as capture:
                raw = np.asarray(capture.grab(capture.monitors[1]))[:, :, :3]
            resized = cv2.resize(raw, (64, 64)).astype(np.float32) / 255.0
            flat = (
                torch.from_numpy(resized)
                .permute(2, 0, 1)
                .reshape(1, -1)
                .to(self.device)
            )
            return flat @ self.screen_proj
        except Exception:
            return self._empty()

    def _capture_camera_tensor(self) -> torch.Tensor:
        cap = None
        try:
            import cv2

            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            if not ret or frame is None:
                return self._empty()
            resized = cv2.resize(frame, (64, 64)).astype(np.float32) / 255.0
            flat = (
                torch.from_numpy(resized)
                .permute(2, 0, 1)
                .reshape(1, -1)
                .to(self.device)
            )
            return flat @ self.cam_proj
        except Exception:
            return self._empty()
        finally:
            if cap is not None:
                cap.release()

    def _capture_audio_tensor(self) -> torch.Tensor:
        try:
            import sounddevice as sd

            recording = sd.rec(
                1600, samplerate=16000, channels=1, dtype="float32", blocking=True
            )
            return torch.from_numpy(recording).reshape(1, -1).to(self.device) @ self.audio_proj
        except Exception:
            return self._empty()

    def read_all(self):
        return (
            self._capture_screen_tensor(),
            self._capture_camera_tensor(),
            self._capture_audio_tensor(),
        )
