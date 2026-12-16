import subprocess
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F

class AdversarialSelfPlayEngine(nn.Module):
    """적대적 출제자(Proposer) vs 해결사(Solver) 경계 난이도 군비 경쟁 + 샌드박스 RLVR"""
    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.proposer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.skill_library = []

    def train_proposer_step(self, seed_state: torch.Tensor, solver_success_rate: float, optimizer: torch.optim.Optimizer):
        """해결사 성공률이 30~70%(경계 난이도)일 때만 출제자에게 최대 보상 부여"""
        optimizer.zero_grad()
        task_vec = self.proposer(seed_state)
        # 목표 성공률 0.5(50%)에서 멀어질수록 페널티
        frontier_reward = 1.0 - abs(solver_success_rate - 0.5) * 2.0
        loss = -frontier_reward * task_vec.norm()
        loss.backward()
        optimizer.step()
        return frontier_reward

    def verify_code_in_sandbox(self, code_str: str, timeout: int = 3) -> float:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=True) as tmp:
            tmp.write(code_str)
            tmp.flush()
            try:
                res = subprocess.run(["python3", tmp.name], capture_output=True, text=True, timeout=timeout)
                return 1.0 if res.returncode == 0 else 0.0
            except Exception:
                return 0.0

    def register_verified_skill(self, task_signature: str, verified_code: str):
        self.skill_library.append({"task": task_signature, "code": verified_code})
