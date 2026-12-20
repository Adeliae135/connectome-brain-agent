import copy

import torch
import torch.nn as nn


class StructuralPlasticityManager:
    def __init__(
        self,
        error_threshold: float = 0.65,
        max_experts: int | None = None,
        min_experts: int = 1,
    ):
        self.error_threshold = float(error_threshold)
        self.max_experts = None if max_experts is None else int(max_experts)
        self.min_experts = int(min_experts)
        if self.min_experts < 1:
            raise ValueError("min_experts must be at least one to preserve a valid router")
        if self.max_experts is not None and not 1 <= self.min_experts <= self.max_experts:
            raise ValueError("expert limits must satisfy 1 <= min_experts <= max_experts when max_experts is set")

    @staticmethod
    def _replace_optimizer_parameters(
        optimizer: torch.optim.Optimizer,
        old_parameters,
        new_parameters,
    ) -> None:
        old_ids = {id(p) for p in old_parameters}
        for group in optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in old_ids]
        for parameter in old_parameters:
            optimizer.state.pop(parameter, None)

        existing_ids = {
            id(p)
            for group in optimizer.param_groups
            for p in group["params"]
        }
        additions = [p for p in new_parameters if p.requires_grad and id(p) not in existing_ids]
        if additions:
            optimizer.add_param_group({"params": additions})

    def maybe_grow_expert(self, wrapper, recent_surprise: float, optimizer=None) -> bool:
        count = len(wrapper.experts)
        if not torch.isfinite(torch.tensor(float(recent_surprise))) or recent_surprise < self.error_threshold:
            return False
        if self.max_experts is not None and count >= self.max_experts:
            return False
        if count == 0:
            raise RuntimeError("Cannot grow a hemisphere without a seed expert.")

        new_expert = copy.deepcopy(wrapper.experts[0])
        with torch.no_grad():
            for parameter in new_expert.parameters():
                parameter.add_(torch.randn_like(parameter) * 0.01)
        wrapper.experts.append(new_expert)

        old_router = wrapper.router.router_proj
        old_parameters = list(old_router.parameters())
        new_router = nn.Linear(old_router.in_features, count + 1).to(
            device=old_router.weight.device,
            dtype=old_router.weight.dtype,
        )
        with torch.no_grad():
            new_router.weight[:count].copy_(old_router.weight)
            new_router.bias[:count].copy_(old_router.bias)
            new_router.weight[count].copy_(old_router.weight.mean(dim=0))
            new_router.bias[count].copy_(old_router.bias.mean())
        wrapper.router.router_proj = new_router

        old_adj = wrapper.router.hcp_adj
        new_adj = old_adj.new_zeros((count + 1, count + 1))
        new_adj[:count, :count].copy_(old_adj)
        new_adj[count, count] = 0.5
        wrapper.router.hcp_adj = new_adj
        wrapper.router.num_experts = count + 1

        if optimizer is not None:
            self._replace_optimizer_parameters(
                optimizer,
                old_parameters,
                list(new_expert.parameters()) + list(new_router.parameters()),
            )
        return True

    def maybe_prune_expert(self, wrapper, optimizer=None, fatigue_state=None) -> bool:
        """Prune only when the caller supplies explicit single-stream fatigue.

        Module-global fatigue no longer exists. A topology change invalidates
        the supplied stream state; callers must reinitialize it afterwards.
        """
        count = len(wrapper.experts)
        if count <= self.min_experts or fatigue_state is None:
            return False
        if fatigue_state.ndim == 2:
            if fatigue_state.shape[0] != 1:
                raise ValueError("pruning requires an explicitly selected single stream")
            fatigue = fatigue_state[0]
        else:
            fatigue = fatigue_state
        if fatigue.ndim != 1 or fatigue.shape[0] != count:
            raise ValueError("fatigue_state must match the current expert count")
        # Highest fatigue means least recently/least frequently used because
        # selected experts are depressed and idle experts recover toward 1.
        idle_idx = int(torch.argmax(fatigue).item())
        if float(fatigue[idle_idx].item()) < 0.995:
            return False

        keep = [i for i in range(count) if i != idle_idx]
        removed_parameters = list(wrapper.experts[idle_idx].parameters())
        # Mutate the existing ModuleList so callers holding a reference to the
        # hemisphere collection (e.g. the agent module) observe the pruning.
        del wrapper.experts[idle_idx]

        old_router = wrapper.router.router_proj
        old_router_parameters = list(old_router.parameters())
        new_router = nn.Linear(old_router.in_features, count - 1).to(
            device=old_router.weight.device,
            dtype=old_router.weight.dtype,
        )
        with torch.no_grad():
            new_router.weight.copy_(old_router.weight[keep])
            new_router.bias.copy_(old_router.bias[keep])
        wrapper.router.router_proj = new_router

        indices = torch.tensor(keep, device=fatigue.device, dtype=torch.long)
        wrapper.router.hcp_adj = (
            wrapper.router.hcp_adj.index_select(0, indices).index_select(1, indices)
        )
        wrapper.router.num_experts = count - 1

        if optimizer is not None:
            self._replace_optimizer_parameters(
                optimizer,
                removed_parameters + old_router_parameters,
                list(new_router.parameters()),
            )
        return True
