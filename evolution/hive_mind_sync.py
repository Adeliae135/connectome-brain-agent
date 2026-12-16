import os, json, torch
import torch.nn as nn

class CollectiveHiveMindSync:
    """여러 에이전트 인스턴스가 각자 학습한 체크포인트(가중치)와 검증된 스킬 라이브러리를 병합"""
    @staticmethod
    def merge_checkpoints(target_agent: nn.Module, peer_ckpt_paths: list, alpha: float = 0.3):
        valid_states = []
        dev = next(target_agent.parameters()).device
        for path in peer_ckpt_paths:
            if os.path.exists(path):
                data = torch.load(path, map_location=dev, weights_only=True)
                valid_states.append(data.get("state_dict", data))
        if not valid_states:
            return 0

        own_sd = target_agent.state_dict()
        with torch.no_grad():
            for key, param in own_sd.items():
                peer_tensors = [sd[key] for sd in valid_states if key in sd and sd[key].shape == param.shape]
                if peer_tensors and param.is_floating_point():
                    peer_mean = torch.stack(peer_tensors, dim=0).mean(dim=0)
                    param.copy_((1.0 - alpha) * param + alpha * peer_mean)
        return len(valid_states)

    @staticmethod
    def merge_skill_libraries(own_skills: list, peer_skill_paths: list) -> list:
        known = {s["task"]: s for s in own_skills}
        for path in peer_skill_paths:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        if item["task"] not in known:
                            known[item["task"]] = item
        return list(known.values())
