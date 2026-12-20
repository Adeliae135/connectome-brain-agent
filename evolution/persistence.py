import json
import os

import torch
import torch.nn as nn


class BrainPersistenceManager:
    def __init__(self, save_dir: str = "checkpoints"):
        os.makedirs(save_dir, exist_ok=True)
        self.ckpt_path = os.path.join(save_dir, "brain_state.pt")
        self.skill_path = os.path.join(save_dir, "skills.json")

    def _sync_hemisphere_size(
        self,
        experts: nn.ModuleList,
        router: nn.Module,
        target_count: int,
        neuro_mgr,
    ):
        if target_count < 1:
            raise ValueError("Checkpoint must contain at least one expert per hemisphere.")
        if target_count > len(experts) and neuro_mgr is None:
            raise ValueError("A StructuralPlasticityManager is required to restore expanded expert topology.")
        if (
            neuro_mgr is not None
            and neuro_mgr.max_experts is not None
            and target_count > neuro_mgr.max_experts
        ):
            raise ValueError("Checkpoint expert count exceeds configured max_experts.")
        while len(experts) < target_count and neuro_mgr is not None:
            wrapper = type("Hemisphere", (), {"experts": experts, "router": router})()
            if not neuro_mgr.maybe_grow_expert(wrapper, recent_surprise=1.0):
                break
        if len(experts) > target_count:
            keep = list(range(target_count))
            del experts[target_count:]
            old_router = router.router_proj
            new_router = nn.Linear(old_router.in_features, target_count).to(
                device=old_router.weight.device,
                dtype=old_router.weight.dtype,
            )
            with torch.no_grad():
                new_router.weight.copy_(old_router.weight[keep])
                new_router.bias.copy_(old_router.bias[keep])
            router.router_proj = new_router
            indices = torch.tensor(keep, device=router.hcp_adj.device, dtype=torch.long)
            router.hcp_adj = router.hcp_adj.index_select(0, indices).index_select(1, indices)
            router.synaptic_fatigue = router.synaptic_fatigue.index_select(0, indices).clone()

    def save_all(self, agent: nn.Module, skills: list = None, optimizer=None):
        payload = {
            "left_cnt": len(agent.cortex.left_experts),
            "right_cnt": len(agent.cortex.right_experts),
            "state_dict": agent.state_dict(),
        }
        if optimizer is not None:
            name_by_id = {id(parameter): name for name, parameter in agent.named_parameters()}
            state_by_name = {}
            for parameter, state in optimizer.state.items():
                name = name_by_id.get(id(parameter))
                if name is None:
                    continue
                state_by_name[name] = {
                    key: value.detach().cpu() if torch.is_tensor(value) else value
                    for key, value in state.items()
                }
            payload["optimizer_state_by_name"] = state_by_name

        temporary_path = self.ckpt_path + ".tmp"
        torch.save(payload, temporary_path)
        os.replace(temporary_path, self.ckpt_path)

        if skills is not None:
            temporary_skill_path = self.skill_path + ".tmp"
            with open(temporary_skill_path, "w", encoding="utf-8") as file:
                json.dump(skills, file, ensure_ascii=False, indent=2)
            os.replace(temporary_skill_path, self.skill_path)

    def load_all(self, agent: nn.Module, neuro_mgr=None) -> list:
        skills = []
        if os.path.exists(self.skill_path):
            try:
                with open(self.skill_path, "r", encoding="utf-8") as file:
                    loaded = json.load(file)
            except (OSError, ValueError):
                loaded = []
            if isinstance(loaded, list):
                skills = [
                    item for item in loaded
                    if isinstance(item, dict)
                    and isinstance(item.get("task"), str)
                    and isinstance(item.get("code"), str)
                    and len(item.get("task", "")) <= 256
                    and len(item.get("code", "")) <= 100_000
                ]

        if not os.path.exists(self.ckpt_path):
            return skills

        device = next(agent.parameters()).device
        data = torch.load(self.ckpt_path, map_location=device, weights_only=True)
        state_dict = data.get("state_dict", data)

        left_key = "cortex.left_router.router_proj.bias"
        right_key = "cortex.right_router.router_proj.bias"
        left_count = data.get("left_cnt", state_dict[left_key].shape[0] if left_key in state_dict else 8)
        right_count = data.get("right_cnt", state_dict[right_key].shape[0] if right_key in state_dict else 8)
        self._sync_hemisphere_size(
            agent.cortex.left_experts, agent.cortex.left_router, int(left_count), neuro_mgr
        )
        self._sync_hemisphere_size(
            agent.cortex.right_experts, agent.cortex.right_router, int(right_count), neuro_mgr
        )

        own_state = agent.state_dict()
        compatible = {
            key: value
            for key, value in state_dict.items()
            if key in own_state
            and torch.is_tensor(value)
            and own_state[key].shape == value.shape
        }
        agent.load_state_dict(compatible, strict=False)
        return skills

    def load_optimizer_state(self, agent: nn.Module, optimizer) -> int:
        """Restore optimizer moments by parameter name after model topology is rebuilt."""
        if not os.path.exists(self.ckpt_path):
            return 0
        payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        saved = payload.get("optimizer_state_by_name", {})
        if not isinstance(saved, dict):
            return 0

        restored = 0
        for name, parameter in agent.named_parameters():
            state = saved.get(name)
            if not isinstance(state, dict):
                continue
            exp_avg = state.get("exp_avg")
            exp_avg_sq = state.get("exp_avg_sq")
            if (
                torch.is_tensor(exp_avg)
                and exp_avg.shape != parameter.shape
            ) or (
                torch.is_tensor(exp_avg_sq)
                and exp_avg_sq.shape != parameter.shape
            ):
                continue

            new_state = {}
            for key, value in state.items():
                if torch.is_tensor(value):
                    if key == "step" and value.ndim == 0:
                        new_state[key] = value.clone()
                    else:
                        new_state[key] = value.to(device=parameter.device)
                else:
                    new_state[key] = value
            optimizer.state[parameter] = new_state
            restored += 1
        return restored
