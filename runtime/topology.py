"""Topology descriptors and safe reconstruction for dynamic cortical experts."""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import torch
import torch.nn as nn


TOPOLOGY_ADAPTER = "hemispheric_dual_cortex"
TOPOLOGY_VERSION = 1


def _cortex_of(model: nn.Module):
    cortex = getattr(model, "cortex", None)
    required = ("left_experts", "right_experts", "left_router", "right_router", "hidden_dim")
    if cortex is None or any(not hasattr(cortex, name) for name in required):
        return None
    return cortex


def describe_topology(model: nn.Module) -> dict[str, Any]:
    """Return a JSON-safe structural description; never infer biological identity."""
    cortex = _cortex_of(model)
    if cortex is None:
        return {
            "adapter": "static_state_dict",
            "version": 1,
            "state_shapes": {
                name: list(value.shape)
                for name, value in sorted(model.state_dict().items())
                if torch.is_tensor(value)
            },
        }
    return {
        "adapter": TOPOLOGY_ADAPTER,
        "version": TOPOLOGY_VERSION,
        "hidden_dim": int(cortex.hidden_dim),
        "hemispheres": {
            "left": _hemisphere_spec(cortex.left_experts, cortex.left_router),
            "right": _hemisphere_spec(cortex.right_experts, cortex.right_router),
        },
    }


def _hemisphere_spec(experts, router) -> dict[str, int]:
    return {
        "experts": len(experts),
        "router_outputs": int(router.router_proj.out_features),
        "top_k": int(router.top_k),
        "hidden_dim": int(router.router_proj.in_features),
    }


def topology_fingerprint(spec: dict[str, Any]) -> str:
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def restore_topology(model: nn.Module, spec: dict[str, Any]) -> None:
    """Rebuild supported dynamic expert containers before loading tensor weights."""
    if not isinstance(spec, dict):
        raise ValueError("checkpoint topology must be an object")
    adapter = spec.get("adapter")
    if adapter == "static_state_dict":
        current = describe_topology(model)
        if current != spec:
            raise ValueError("static checkpoint topology does not match the constructed model")
        return
    if adapter != TOPOLOGY_ADAPTER or spec.get("version") != TOPOLOGY_VERSION:
        raise ValueError(f"unsupported checkpoint topology adapter/version: {adapter!r}")
    cortex = _cortex_of(model)
    if cortex is None:
        raise ValueError("model does not support hemispheric expert topology restoration")
    if int(spec.get("hidden_dim", -1)) != int(cortex.hidden_dim):
        raise ValueError("checkpoint hidden_dim does not match the constructed model")

    hemispheres = spec.get("hemispheres")
    if not isinstance(hemispheres, dict) or set(hemispheres) != {"left", "right"}:
        raise ValueError("checkpoint must describe left and right hemispheres")
    for side in ("left", "right"):
        details = hemispheres[side]
        if not isinstance(details, dict):
            raise ValueError(f"invalid {side} hemisphere topology")
        count = details.get("experts")
        router_outputs = details.get("router_outputs")
        top_k = details.get("top_k")
        hidden_dim = details.get("hidden_dim")
        if (not isinstance(count, int) or count < 1 or count > 4096
                or router_outputs != count or hidden_dim != cortex.hidden_dim
                or not isinstance(top_k, int) or top_k < 1 or top_k > count):
            raise ValueError(f"invalid {side} hemisphere dimensions in checkpoint topology")
        experts = getattr(cortex, f"{side}_experts")
        router = getattr(cortex, f"{side}_router")
        if _hemisphere_spec(experts, router) == details:
            continue
        if len(experts) == 0:
            raise ValueError(f"cannot reconstruct {side} hemisphere without an expert template")
        reference = experts[0]
        rebuilt = nn.ModuleList([copy.deepcopy(reference) for _ in range(count)])
        parameter = next(reference.parameters())
        rebuilt.to(device=parameter.device, dtype=parameter.dtype)
        setattr(cortex, f"{side}_experts", rebuilt)

        old_projection = router.router_proj
        new_projection = nn.Linear(
            old_projection.in_features, count,
            bias=old_projection.bias is not None,
            device=old_projection.weight.device,
            dtype=old_projection.weight.dtype,
        )
        router.router_proj = new_projection
        router.num_experts = count
        router.top_k = top_k
        router.hcp_adj = old_projection.weight.new_zeros((count, count))


def validate_state_dict_compatibility(model: nn.Module, state: dict[str, Any]) -> None:
    """Validate every key and tensor shape before load_state_dict can mutate weights."""
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    unexpected = sorted(set(state) - set(current))
    mismatched = [
        name for name in sorted(set(current) & set(state))
        if torch.is_tensor(current[name]) and (
            not torch.is_tensor(state[name]) or current[name].shape != state[name].shape
        )
    ]
    if missing or unexpected or mismatched:
        raise ValueError(
            "checkpoint state_dict is incompatible with model topology "
            f"(missing={missing[:8]}, unexpected={unexpected[:8]}, shape_mismatch={mismatched[:8]})"
        )
