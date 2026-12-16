import torch
import numpy as np

class MultimodalStreamCapture:
    """실시간 화면, 카메라, 마이크 입력을 뇌 백본 임베딩(1024차원)으로 변환하는 감각 수용기"""
    def __init__(self, hidden_dim: int = 1024, device: str = "cpu"):
        self.hidden_dim = hidden_dim
        self.device = device
        self.screen_proj = torch.randn(3 * 64 * 64, hidden_dim, device=device) * 0.01
        self.cam_proj = torch.randn(3 * 64 * 64, hidden_dim, device=device) * 0.01
        self.audio_proj = torch.randn(1600, hidden_dim, device=device) * 0.01

    def _capture_screen_tensor(self) -> torch.Tensor:
        try:
            import mss
            import cv2
            with mss.mss() as sct:
                raw = np.array(sct.grab(sct.monitors[1]))[:, :, :3]
                resized = cv2.resize(raw, (64, 64)).astype(np.float32) / 255.0
                flat = torch.from_numpy(resized).permute(2, 0, 1).reshape(1, -1).to(self.device)
                return flat @ self.screen_proj
        except Exception:
            return torch.randn(1, self.hidden_dim, device=self.device)

    def _capture_camera_tensor(self) -> torch.Tensor:
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            if ret:
                resized = cv2.resize(frame, (64, 64)).astype(np.float32) / 255.0
                flat = torch.from_numpy(resized).permute(2, 0, 1).reshape(1, -1).to(self.device)
                return flat @ self.cam_proj
        except Exception:
            pass
        return torch.randn(1, self.hidden_dim, device=self.device)

    def _capture_audio_tensor(self) -> torch.Tensor:
        try:
            import sounddevice as sd
            rec = sd.rec(1600, samplerate=16000, channels=1, dtype="float32", blocking=True)
            flat = torch.from_numpy(rec).reshape(1, -1).to(self.device)
            return flat @ self.audio_proj
        except Exception:
            return torch.randn(1, self.hidden_dim, device=self.device)

    def read_all(self):
        return (
            self._capture_screen_tensor(),
            self._capture_camera_tensor(),
            self._capture_audio_tensor()
        )
