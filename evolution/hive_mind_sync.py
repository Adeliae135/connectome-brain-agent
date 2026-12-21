import json
import os

import torch
import torch.nn as nn


class CollectiveHiveMindSync:
    """Conservatively merge shared model parameters and compatible skill metadata.

    Expert weights and connectome buffers are intentionally excluded: the
    project has no stable neuron/expert identity mapping across peer instances.
    """

    @staticmethod
    def merge_checkpoints(
        target_agent: nn.Module,
        peer_ckpt_paths: list,
        alpha: float = 0.3,
    ) -> int:
        alpha = min(1.0, max(0.0, float(alpha)))
        device = next(target_agent.parameters()).device
        peer_states = []

        for path in peer_ckpt_paths:
            if not os.path.isfile(path):
                continue
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True)
                state = payload.get("state_dict", payload)
                if isinstance(state, dict):
                    peer_states.append(state)
            except (OSError, RuntimeError, ValueError, TypeError):
                continue

        if not peer_states:
            return 0

        with torch.no_grad():
            for name, parameter in target_agent.named_parameters():
                if name.startswith("cortex."):
                    continue
                compatible = []
                for state in peer_states:
                    candidate = state.get(name)
                    if (
                        torch.is_tensor(candidate)
                        and candidate.shape == parameter.shape
                        and candidate.is_floating_point()
                    ):
                        compatible.append(candidate.to(device=device, dtype=parameter.dtype))
                if compatible:
                    mean_peer = torch.stack(compatible, dim=0).mean(dim=0)
                    parameter.lerp_(mean_peer, alpha)
        return len(peer_states)

    @staticmethod
    def merge_skill_libraries(own_skills: list, peer_skill_paths: list) -> list:
        known = {}
        for skill in own_skills:
            if (
                isinstance(skill, dict)
                and isinstance(skill.get("task"), str)
                and isinstance(skill.get("code"), str)
            ):
                known[skill["task"]] = skill

        for path in peer_skill_paths:
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as file:
                    peer_skills = json.load(file)
            except (OSError, ValueError, TypeError):
                continue
            if not isinstance(peer_skills, list):
                continue
            for skill in peer_skills:
                if (
                    isinstance(skill, dict)
                    and isinstance(skill.get("task"), str)
                    and isinstance(skill.get("code"), str)
                    and len(skill["task"]) <= 256
                    and len(skill["code"]) <= 100_000
                    and skill["task"] not in known
                ):
                    known[skill["task"]] = skill
        return list(known.values())
