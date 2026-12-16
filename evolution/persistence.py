import os, json, torch
import torch.nn as nn

class BrainPersistenceManager:
    def __init__(self, save_dir: str = "checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        self.ckpt_path = os.path.join(save_dir, "brain_state.pt")
        self.skill_path = os.path.join(save_dir, "skills.json")

    def save_all(self, agent: nn.Module, skills: list = None):
        payload = {
            "left_cnt": len(agent.cortex.left_experts),
            "right_cnt": len(agent.cortex.right_experts),
            "state_dict": agent.state_dict()
        }
        torch.save(payload, self.ckpt_path)
        if skills is not None:
            with open(self.skill_path, "w", encoding="utf-8") as f:
                json.dump(skills, f, ensure_ascii=False, indent=2)

    def load_all(self, agent: nn.Module, neuro_mgr=None) -> list:
        skills = []
        if os.path.exists(self.skill_path):
            with open(self.skill_path, "r", encoding="utf-8") as f:
                skills = json.load(f)
        if not os.path.exists(self.ckpt_path):
            return skills
        data = torch.load(self.ckpt_path, map_location=next(agent.parameters()).device, weights_only=True)
        if neuro_mgr is not None:
            while len(agent.cortex.left_experts) < data.get("left_cnt", 8):
                wl = type("W", (), {"experts": agent.cortex.left_experts, "router": agent.cortex.left_router})()
                neuro_mgr.maybe_grow_expert(wl, recent_surprise=1.0)
            while len(agent.cortex.right_experts) < data.get("right_cnt", 8):
                wr = type("W", (), {"experts": agent.cortex.right_experts, "router": agent.cortex.right_router})()
                neuro_mgr.maybe_grow_expert(wr, recent_surprise=1.0)
        agent.load_state_dict(data["state_dict"], strict=False)
        return skills
