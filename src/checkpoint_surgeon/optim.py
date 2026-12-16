"""Helpers for reading optimizer state dicts (``torch.optim.Optimizer.state_dict()``)."""

from __future__ import annotations

from typing import Any

import torch


def param_ids(optimizer: dict[str, Any]) -> list[Any]:
    ids: list[Any] = []
    for group in optimizer.get("param_groups", []):
        ids.extend(group.get("params", []))
    return ids


def step_values(optimizer: dict[str, Any]) -> list[int]:
    """Per-parameter ``step`` counters (Adam, AdamW, RMSprop store one each)."""
    steps: list[int] = []
    for state in optimizer.get("state", {}).values():
        if isinstance(state, dict) and "step" in state:
            value = state["step"]
            steps.append(int(value.item()) if isinstance(value, torch.Tensor) else int(value))
    return steps


def group_lrs(optimizer: dict[str, Any]) -> list[float | None]:
    return [_as_float(g.get("lr")) for g in optimizer.get("param_groups", [])]


def has_initial_lr(optimizer: dict[str, Any]) -> bool:
    """LR schedulers write ``initial_lr`` into every param group when attached."""
    return any("initial_lr" in g for g in optimizer.get("param_groups", []))


def state_tensors(optimizer: dict[str, Any]):
    """Yield ``(param_id, state_name, tensor)`` for every tensor in the optimizer state."""
    for pid, state in optimizer.get("state", {}).items():
        if not isinstance(state, dict):
            continue
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                yield pid, name, value


def optimizer_summary(optimizer: dict[str, Any]) -> dict[str, Any]:
    steps = step_values(optimizer)
    state_names = sorted({name for _, name, _ in state_tensors(optimizer)})
    return {
        "num_param_groups": len(optimizer.get("param_groups", [])),
        "num_params": len(param_ids(optimizer)),
        "num_params_with_state": len(optimizer.get("state", {})),
        "lrs": group_lrs(optimizer),
        "has_initial_lr": has_initial_lr(optimizer),
        "state_names": state_names,
        "step_min": min(steps) if steps else None,
        "step_max": max(steps) if steps else None,
    }


def _as_float(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        return float(value.item())
    if isinstance(value, (int, float)):
        return float(value)
    return None
