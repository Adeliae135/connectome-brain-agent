import subprocess
import torch

class MotorActionExecutor:
    """운동 피질 및 소뇌 출력을 실제 OS 제어·터미널 명령·자가 합성 스킬 실행으로 변환"""
    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run  # 안전하게 테스트하려면 True, 실제 OS 제어 시 False

    def execute(self, action_tensor: torch.Tensor, skill_library: list = None) -> str:
        if action_tensor is None:
            return "NO_ACTION"
        action_id = int(torch.argmax(action_tensor, dim=-1).item())

        # 등록된 자가 합성 스킬이 있으면 우선 매칭 실행
        if skill_library and action_id < len(skill_library):
            skill = skill_library[action_id]
            if not self.dry_run:
                subprocess.run(["python3", "-c", skill["code"]], timeout=3)
            return f"EXECUTED_SKILL:{skill['task']}"

        return f"MOTOR_SIGNAL_DISPATCHED(channel={action_id}, dry_run={self.dry_run})"
