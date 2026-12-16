import os, json, torch
import torch.nn as nn

class BrainPersistenceManager:
    def __init__(self, save_dir: str = "checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        self.ckpt_path = os.path.join(save_dir, "brain_state.pt")
        self.skill_path = os.path.join(save_dir, "skills.json")

    def _sync_hemisphere_size(self, experts: nn.ModuleList, router: nn.Module, target_cnt: int, neuro_mgr):
        while len(experts) < target_cnt and neuro_mgr is not None:
            w = type("W", (), {"experts": experts, "router": router})()
            if not neuro_mgr.maybe_grow_expert(w, recent_surprise=1.0):
                break
        if len(experts) > target_cnt:
            keep = list(range(target_cnt))
            del experts[target_cnt:]
            old_p = router.router_proj
            new_p = nn.Linear(old_p.in_features, target_cnt).to(old_p.weight.device)
            with torch.no_grad():
                new_p.weight.copy_(old_p.weight[keep])
                new_p.bias.copy_(old_p.bias[keep])
            router.router_proj = new_p
            idx_t = torch.tensor(keep, device=router.hcp_adj.device)
            router.hcp_adj = router.hcp_adj.index_select(0, idx_t).index_select(1, idx_t)
            router.synaptic_fatigue = router.synaptic_fatigue[idx_t]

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
        skills = list()
        if os.path.exists(self.skill_path):
            with open(self.skill_path, "r", encoding="utf-8") as f:
                skills = json.load(f)
        if not os.path.exists(self.ckpt_path):
            return skills
        dev = next(agent.parameters()).device
        data = torch.load(self.ckpt_path, map_location=dev, weights_only=True)
        sd = data.get("state_dict", data)

        l_cnt = data.get("left_cnt", sd["cortex.left_router.router_proj.bias"].shape[0] if "cortex.left_router.router_proj.bias" in sd else 8)
        r_cnt = data.get("right_cnt", sd["cortex.right_router.router_proj.bias"].shape[0] if "cortex.right_router.router_proj.bias" in sd else 8)
        self._sync_hemisphere_size(agent.cortex.left_experts, agent.cortex.left_router, l_cnt, neuro_mgr)
        self._sync_hemisphere_size(agent.cortex.right_experts, agent.cortex.right_router, r_cnt, neuro_mgr)

        own_sd = agent.state_dict()
        filtered_sd = {k: v for k, v in sd.items() if k in own_sd and own_sd[k].shape == v.shape}
        agent.load_state_dict(filtered_sd, strict=False)
        return skills
