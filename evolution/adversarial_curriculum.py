import ast
import re

import torch
import torch.nn as nn

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy


class AdversarialSelfPlayEngine(nn.Module):
    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.proposer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.skill_library = []
        self.safety_policy = SafetyPolicy()

    def train_proposer_step(
        self,
        seed_state: torch.Tensor,
        solver_success_rate: float,
        optimizer: torch.optim.Optimizer,
        *,
        safety_context: SafetyContext | None = None,
    ):
        self.safety_policy.enforce(
            SafetyAction.UPDATE_CANDIDATE,
            safety_context if safety_context is not None else SafetyContext(),
        )
        optimizer.zero_grad()
        task_vec = self.proposer(seed_state)
        frontier_reward = 1.0 - abs(float(solver_success_rate) - 0.5) * 2.0
        # Match a bounded target norm instead of maximizing an unbounded norm.
        predicted_difficulty = task_vec.norm(dim=-1).mean()
        loss = (predicted_difficulty - frontier_reward) ** 2
        loss.backward()
        optimizer.step()
        return frontier_reward

    @staticmethod
    def verify_code_in_sandbox(code_str: str, timeout: int = 3) -> float:
        """Perform static validation only; this method does not execute code.

        The legacy name is retained for API compatibility. A timeout is
        intentionally unused because no subprocess is started.
        """
        del timeout
        try:
            tree = ast.parse(code_str)
        except (SyntaxError, ValueError, TypeError):
            return 0.0

        if not tree.body or any(not isinstance(node, ast.FunctionDef) for node in tree.body):
            return 0.0

        forbidden = (
            ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
            ast.With, ast.AsyncWith, ast.Try, ast.Raise, ast.Delete, ast.Lambda,
        )
        for node in ast.walk(tree):
            if isinstance(node, forbidden):
                return 0.0
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {
                    "eval", "exec", "compile", "open", "__import__", "input",
                }:
                    return 0.0
                if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("__"):
                    return 0.0
        return 1.0

    def register_verified_skill(
        self,
        task_signature: str,
        verified_code: str,
        *,
        source: str = "model_generated",
    ):
        """Store statically screened code in quarantine; never execute or trust it.

        The legacy method name is retained for compatibility. AST screening is
        not a sandbox and does not establish correctness or safety.
        """
        if not isinstance(task_signature, str) or not task_signature.strip() or len(task_signature) > 256:
            return False
        if not isinstance(verified_code, str) or not verified_code.strip() or len(verified_code) > 100_000:
            return False
        if not isinstance(source, str) or not source.strip() or len(source) > 256:
            return False
        if self.verify_code_in_sandbox(verified_code) != 1.0:
            return False
        try:
            decision = self.safety_policy.enforce(
                SafetyAction.QUARANTINE_INPUT,
                SafetyContext(provenance_present=True, resource_budgeted=True),
            )
        except PermissionError:
            return False
        if not any(skill["task"] == task_signature for skill in self.skill_library):
            self.skill_library.append({
                "task": task_signature,
                "code": verified_code,
                "trust_status": "quarantined",
                "source": source,
                "policy_version": decision.policy_version,
            })
            return True
        return False

    def auto_synthesize_from_reply(self, reply_text: str) -> bool:
        match = re.search(
            r"(def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(.*)",
            reply_text,
        )
        if not match:
            return False
        code_snippet, function_name = match.group(1).strip(), match.group(2)
        return self.register_verified_skill(f"auto_{function_name}", code_snippet)
