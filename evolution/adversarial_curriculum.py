import subprocess
import tempfile
import torch
import torch.nn as nn

class AdversarialSelfPlayEngine:
    """출제자(Proposer)가 경계 난이도 과제를 생성하고 샌드박스 코드 실행 결과로 객관적 보상(RLVR)을 산출"""
    def __init__(self, hidden_dim: int = 1024):
        self.proposer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.skill_library = []

    def generate_frontier_task(self, seed_state: torch.Tensor) -> torch.Tensor:
        return self.proposer(seed_state)

    def verify_code_in_sandbox(self, code_str: str, timeout: int = 3) -> float:
        """격리된 임시 파이썬 프로세스에서 코드를 실행해 통과 시 1.0, 실패 시 0.0 반환"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=True) as tmp:
            tmp.write(code_str)
            tmp.flush()
            try:
                res = subprocess.run(
                    ["python3", tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=timeout
                )
                return 1.0 if res.returncode == 0 else 0.0
            except Exception:
                return 0.0

    def register_verified_skill(self, task_signature: str, verified_code: str):
        self.skill_library.append({"task": task_signature, "code": verified_code})
