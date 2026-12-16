"""`inspect`: tensor listing and top-level structure summary."""

from __future__ import annotations

from typing import Any

import torch

from checkpoint_surgeon.optim import optimizer_summary
from checkpoint_surgeon.structure import Checkpoint, describe_value


def dtype_name(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "")


def tensor_rows(tensors: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    return [
        {"name": name, "shape": list(t.shape), "dtype": dtype_name(t), "numel": t.numel()}
        for name, t in tensors.items()
    ]


def inspect_checkpoint(ckpt: Checkpoint) -> dict[str, Any]:
    """Return a JSON-serialisable description of ``ckpt``."""
    rows = tensor_rows(ckpt.model)
    total = sum(r["numel"] for r in rows)
    float_params = sum(t.numel() for t in ckpt.model.values() if t.is_floating_point())
    tensor_bytes = sum(t.numel() * t.element_size() for t in ckpt.model.values())
    dtype_counts: dict[str, int] = {}
    for t in ckpt.model.values():
        dtype_counts[dtype_name(t)] = dtype_counts.get(dtype_name(t), 0) + t.numel()

    top_level: dict[str, str] = {}
    if not ckpt.is_raw_state_dict and isinstance(ckpt.raw, dict):
        top_level = {str(k): describe_value(v) for k, v in ckpt.raw.items()}

    report: dict[str, Any] = {
        "path": str(ckpt.path) if ckpt.path else None,
        "file_bytes": ckpt.file_bytes,
        "loaded_with_weights_only": ckpt.weights_only,
        "load_note": ckpt.load_note,
        "structure": ckpt.kind,
        "top_level_keys": top_level,
        "parts": {
            "model": ckpt.model_key or ("<root>" if ckpt.is_raw_state_dict else None),
            "optimizer": ckpt.optimizer_key,
            "scheduler": ckpt.scheduler_key,
            "ema": ckpt.ema_key,
            "epoch": ckpt.epoch_key,
            "step": ckpt.step_key,
            "rng": ckpt.rng_keys,
            "config": ckpt.config_key,
        },
        "epoch": ckpt.epoch,
        "step": ckpt.step,
        "num_tensors": len(rows),
        "total_params": total,
        "float_params": float_params,
        "tensor_bytes": tensor_bytes,
        "dtypes": dtype_counts,
        "tensors": rows,
        "non_tensor_model_entries": ckpt.non_tensor_model_entries,
    }
    if ckpt.optimizer is not None:
        report["optimizer"] = optimizer_summary(ckpt.optimizer)
    if ckpt.scheduler is not None:
        report["scheduler"] = {
            "last_epoch": ckpt.scheduler.get("last_epoch"),
            "last_lr": ckpt.scheduler.get("_last_lr"),
        }
    if ckpt.ema is not None:
        report["ema"] = {
            "num_tensors": len(ckpt.ema),
            "total_params": sum(t.numel() for t in ckpt.ema.values()),
        }
    return report
