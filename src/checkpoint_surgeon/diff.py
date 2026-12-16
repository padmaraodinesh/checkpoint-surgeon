"""`diff`: compare two checkpoints tensor by tensor and part by part."""

from __future__ import annotations

from typing import Any

import torch

from checkpoint_surgeon.inspection import dtype_name
from checkpoint_surgeon.optim import group_lrs, optimizer_summary
from checkpoint_surgeon.structure import Checkpoint

KNOWN_WRAPPER_PREFIXES = ("module.", "_orig_mod.", "model.", "ema.", "net.")


def tensor_change(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Max absolute difference and relative L2 change ``||b - a|| / ||a||``.

    Statistics use only positions finite in both tensors; positions where
    finiteness differs (e.g. a NaN appeared) are counted separately.
    """
    wide = torch.complex128 if (a.is_complex() or b.is_complex()) else torch.float64
    a64, b64 = a.detach().to(wide), b.detach().to(wide)
    fin_a, fin_b = torch.isfinite(a64), torch.isfinite(b64)
    both = fin_a & fin_b
    nonfinite_mismatches = int((fin_a != fin_b).sum())
    delta = (b64 - a64)[both]
    max_abs = float(delta.abs().max()) if delta.numel() else 0.0
    norm_a = float(a64[both].norm()) if delta.numel() else 0.0
    norm_d = float(delta.norm()) if delta.numel() else 0.0
    if norm_a > 0:
        rel = norm_d / norm_a
    else:
        rel = 0.0 if norm_d == 0 else float("inf")
    return {
        "max_abs_diff": max_abs,
        "rel_change": rel,
        "nonfinite_mismatches": nonfinite_mismatches,
        "identical": max_abs == 0.0 and nonfinite_mismatches == 0,
    }


def compare_tensors(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], align_prefixes: bool = True
) -> dict[str, Any]:
    """Compare two state dicts.

    If the key sets differ only by a wrapper prefix (``module.``,
    ``_orig_mod.``, ...), values are still compared through that mapping so a
    renamed checkpoint can be checked for numerical changes too.
    """
    keys_a, keys_b = set(a), set(b)
    missing = sorted(keys_a - keys_b)
    unexpected = sorted(keys_b - keys_a)
    shape_mismatches: list[dict[str, Any]] = []
    dtype_changes: list[dict[str, Any]] = []
    changes: list[dict[str, Any]] = []
    identical = 0

    hint, mapping = find_prefix_mapping(missing, unexpected)
    pairs = [(k, k) for k in a if k in keys_b]
    if align_prefixes and mapping:
        pairs += [(k, mapping[k]) for k in a if k in mapping]

    for key_a, key_b in pairs:
        ta, tb = a[key_a], b[key_b]
        label = key_a if key_a == key_b else f"{key_a} ~ {key_b}"
        if ta.shape != tb.shape:
            shape_mismatches.append({"key": label, "a": list(ta.shape), "b": list(tb.shape)})
            continue
        if ta.dtype != tb.dtype:
            dtype_changes.append({"key": label, "a": dtype_name(ta), "b": dtype_name(tb)})
        change = tensor_change(ta, tb)
        if change["identical"]:
            identical += 1
        changes.append({"key": label, **change})

    changes.sort(key=lambda c: (c["nonfinite_mismatches"], c["rel_change"]), reverse=True)
    return {
        "num_a": len(a),
        "num_b": len(b),
        "missing_in_b": missing,
        "unexpected_in_b": unexpected,
        "shape_mismatches": shape_mismatches,
        "dtype_changes": dtype_changes,
        "num_compared": len(changes),
        "num_identical": identical,
        "changes": changes,
        "prefix_hint": hint,
        "aligned_by_prefix": bool(align_prefixes and mapping),
    }


def find_prefix_mapping(
    missing: list[str], unexpected: list[str]
) -> tuple[str | None, dict[str, str]]:
    """Detect key sets that differ only by a wrapper prefix such as ``module.``.

    Returns a human hint and a mapping from A keys to B keys (empty if none).
    """
    if not missing or len(missing) != len(unexpected):
        return None, {}
    target = set(unexpected)
    for prefix in KNOWN_WRAPPER_PREFIXES:
        added = {k: prefix + k for k in missing}
        if set(added.values()) == target:
            return f"B keys look like A keys with prefix '{prefix}' added", added
        if all(k.startswith(prefix) for k in missing):
            removed = {k: k[len(prefix):] for k in missing}
            if set(removed.values()) == target:
                return f"B keys look like A keys with prefix '{prefix}' removed", removed
    for prefix in KNOWN_WRAPPER_PREFIXES:
        stripped_a = {k.replace(prefix, ""): k for k in missing}
        stripped_b = {k.replace(prefix, ""): k for k in unexpected}
        if len(stripped_a) == len(missing) and stripped_a.keys() == stripped_b.keys():
            mapping = {stripped_a[s]: stripped_b[s] for s in stripped_a}
            return f"key sets match after removing '{prefix}' everywhere", mapping
    return None, {}


def diff_optimizers(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
    if a is None or b is None:
        return {"present_a": a is not None, "present_b": b is not None}
    sa, sb = optimizer_summary(a), optimizer_summary(b)
    lrs_a, lrs_b = group_lrs(a), group_lrs(b)
    lr_changes = [
        {"group": i, "a": la, "b": lb}
        for i, (la, lb) in enumerate(zip(lrs_a, lrs_b))
        if la != lb
    ]
    return {
        "present_a": True,
        "present_b": True,
        "param_groups": {"a": sa["num_param_groups"], "b": sb["num_param_groups"]},
        "num_params": {"a": sa["num_params"], "b": sb["num_params"]},
        "lr_changes": lr_changes,
        "step": {"a": sa["step_max"], "b": sb["step_max"]},
        "state_names": {"a": sa["state_names"], "b": sb["state_names"]},
    }


def diff_checkpoints(a: Checkpoint, b: Checkpoint) -> dict[str, Any]:
    report: dict[str, Any] = {
        "a": str(a.path) if a.path else None,
        "b": str(b.path) if b.path else None,
        "structure": {"a": a.kind, "b": b.kind},
        "model": compare_tensors(a.model, b.model),
        "optimizer": diff_optimizers(a.optimizer, b.optimizer),
        "scheduler": {
            "present_a": a.scheduler is not None,
            "present_b": b.scheduler is not None,
            "last_epoch_a": a.scheduler.get("last_epoch") if a.scheduler else None,
            "last_epoch_b": b.scheduler.get("last_epoch") if b.scheduler else None,
        },
        "ema": {"present_a": a.ema is not None, "present_b": b.ema is not None},
        "epoch": {"a": a.epoch, "b": b.epoch},
        "step": {"a": a.step, "b": b.step},
        "rng": {"a": a.rng_keys, "b": b.rng_keys},
    }
    if a.ema is not None and b.ema is not None:
        ema = compare_tensors(a.ema, b.ema)
        report["ema"].update(
            {
                "missing_in_b": ema["missing_in_b"],
                "unexpected_in_b": ema["unexpected_in_b"],
                "num_identical": ema["num_identical"],
                "num_compared": ema["num_compared"],
            }
        )
    return report


def has_breaking_differences(report: dict[str, Any]) -> bool:
    """Key, shape or dtype differences, or values that became (or stopped being) NaN/Inf."""
    model = report["model"]
    return bool(
        model["missing_in_b"]
        or model["unexpected_in_b"]
        or model["shape_mismatches"]
        or model["dtype_changes"]
        or any(c["nonfinite_mismatches"] for c in model["changes"])
    )
