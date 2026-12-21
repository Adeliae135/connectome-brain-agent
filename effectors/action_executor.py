import torch


class MotorActionExecutor:
    """Translate model outputs into inert action descriptions.

    Generated Python skills are never executed by this class. Real-world
    integrations must be implemented as explicit, separately permissioned
    handlers rather than passing arbitrary source code to a subprocess.
    """

    def __init__(self, dry_run: bool = True):
        self.dry_run = bool(dry_run)

    def execute(self, action_tensor: torch.Tensor, skill_library: list = None) -> str:
        if action_tensor is None:
            return "NO_ACTION"
        if action_tensor.numel() == 0:
            return "NO_ACTION"

        action_id = int(torch.argmax(action_tensor, dim=-1).item())
        if skill_library and 0 <= action_id < len(skill_library):
            skill = skill_library[action_id]
            if not isinstance(skill, dict):
                return f"MOTOR_SIGNAL_QUEUED(channel={action_id}, dry_run={self.dry_run})"
            task = str(skill.get("task", "unnamed_skill"))
            return f"SKILL_NOT_EXECUTED:{task}"

        return f"MOTOR_SIGNAL_QUEUED(channel={action_id}, dry_run={self.dry_run})"
