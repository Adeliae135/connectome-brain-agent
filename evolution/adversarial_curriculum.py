import re, subprocess, tempfile, torch
import torch.nn as nn

class AdversarialSelfPlayEngine(nn.Module):
    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.proposer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.skill_library = list()

    def train_proposer_step(self, seed_state: torch.Tensor, solver_success_rate: float, optimizer: torch.optim.Optimizer):
        optimizer.zero_grad()
        task_vec = self.proposer(seed_state)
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
        if not any(s["task"] == task_signature for s in self.skill_library):
            self.skill_library.append({"task": task_signature, "code": verified_code})

    def auto_synthesize_from_reply(self, reply_text: str) -> bool:
        """에이전트 생성 텍스트에 파이썬 함수(def ...)가 포함되면 샌드박스 자동 검증 후 스킬로 등록"""
        match = re.search(r"(def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(.*)", reply_text)
        if not match:
            return False
        code_snippet, fn_name = match.group(1).strip(), match.group(2)
        if self.verify_code_in_sandbox(code_snippet) == 1.0:
            self.register_verified_skill(f"auto_{fn_name}", code_snippet)
            return True
        return False
