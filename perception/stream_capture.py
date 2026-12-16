import torch
import numpy as np

class MultimodalStreamCapture:
    def __init__(self, hidden_dim: int = 1024, device: str = "cpu"):
        self.hidden_dim = hidden_dim
        self.device = device
        # [LOCAL-GPU TODO 1]: 로컬 GPU 구동 시 아래 랜덤 투영 행렬 대신 사전학습된 경량 인코더를 연결하세요.
        #   - 화면/카메라: MobileViT-v2 또는 SigLIP-SO400M 패치 인코더 (고해상도 UI 텍스트 및 객체 인식)
        #   - 음성 입력: Whisper-tiny/base encoder 또는 Silero VAD 실시간 스트리밍 특징 추출기
        self.screen_proj = torch.randn(3 * 64 * 64, hidden_dim, device=device) * 0.01
        self.cam_proj = torch.randn(3 * 64 * 64, hidden_dim, device=device) * 0.01
        self.audio_proj = torch.randn(1600, hidden_dim, device=device) * 0.01

    def _capture_screen_tensor(self) -> torch.Tensor:
        try:
            import mss, cv2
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
            return torch.from_numpy(rec).reshape(1, -1).to(self.device) @ self.audio_proj
        except Exception:
            return torch.randn(1, self.hidden_dim, device=self.device)

    def read_all(self):
        return self._capture_screen_tensor(), self._capture_camera_tensor(), self._capture_audio_tensor()
