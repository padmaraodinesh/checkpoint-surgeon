"""`repair`: rename, drop and cast state_dict entries, then verify the written file."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from checkpoint_surgeon.loader import load_checkpoint
from checkpoint_surgeon.structure import Checkpoint, is_tensor_dict, parse_checkpoint

STRIP_DDP = (r"^module\.", "")
STRIP_COMPILE = (r"_orig_mod\.", "")

DTYPES: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float64": torch.float64,
    "fp64": torch.float64,
}


class RepairError(ValueError):
    """Raised when a repair would produce an invalid checkpoint."""


@dataclass
class RepairSpec:
    renames: list[tuple[str, str]] = field(default_factory=list)
    drops: list[str] = field(default_factory=list)
    cast: torch.dtype | None = None
    include_ema: bool = True

    def __post_init__(self) -> None:
        for pattern, _ in self.renames:
            _compile(pattern)
        for pattern in self.drops:
            _compile(pattern)

    @property
    def is_empty(self) -> bool:
        return not self.renames and not self.drops and self.cast is None


def parse_dtype(name: str) -> torch.dtype:
    try:
        return DTYPES[name.lower()]
    except KeyError:
        raise RepairError(f"unknown dtype '{name}'; choose from {', '.join(sorted(DTYPES))}") from None


def transform_state_dict(
    state: Mapping[str, Any], spec: RepairSpec
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply drops, then renames, then the dtype cast to the tensors in ``state``.

    Non-tensor entries are kept untouched. Raises ``RepairError`` if two keys
    would collide after renaming.
    """
    drops = [_compile(p) for p in spec.drops]
    renames = [(_compile(p), r) for p, r in spec.renames]
    out: dict[str, Any] = {}
    origin: dict[str, str] = {}
    renamed: list[dict[str, str]] = []
    dropped: list[str] = []
    cast_count = 0
    bytes_before = bytes_after = 0

    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        if any(p.search(key) for p in drops):
            dropped.append(key)
            continue
        new_key = key
        for pattern, repl in renames:
            new_key = pattern.sub(repl, new_key)
        if not new_key:
            raise RepairError(f"rename turned '{key}' into an empty key")
        if new_key in origin:
            raise RepairError(f"rename collision: '{origin[new_key]}' and '{key}' both become '{new_key}'")
        origin[new_key] = key
        if new_key != key:
            renamed.append({"from": key, "to": new_key})

        bytes_before += value.numel() * value.element_size()
        if spec.cast is not None and value.is_floating_point() and value.dtype != spec.cast:
            value = value.to(spec.cast)
            cast_count += 1
        bytes_after += value.numel() * value.element_size()
        out[new_key] = value

    stats = {
        "renamed": renamed,
        "dropped": dropped,
        "cast_count": cast_count,
        "tensor_bytes_before": bytes_before,
        "tensor_bytes_after": bytes_after,
    }
    return out, stats


def repair_checkpoint(ckpt: Checkpoint, spec: RepairSpec) -> tuple[Any, dict[str, Any]]:
    """Return a repaired copy of ``ckpt.raw`` and a report. The input object is not modified."""
    if spec.is_empty:
        raise RepairError("nothing to do: pass at least one of --rename, --drop, --cast, --strip-ddp, --strip-compile")
    if not ckpt.model:
        raise RepairError("no model state_dict found to repair")

    warnings: list[str] = []
    parts: dict[str, Any] = {}

    if ckpt.is_raw_state_dict:
        new_obj, parts["model"] = transform_state_dict(ckpt.raw, spec)
    elif isinstance(ckpt.raw, Mapping):
        new_obj = dict(ckpt.raw)
        new_obj[ckpt.model_key], parts["model"] = transform_state_dict(ckpt.raw[ckpt.model_key], spec)
        if spec.include_ema and ckpt.ema_key is not None:
            container, inner = _ema_container(ckpt.raw[ckpt.ema_key])
            if container is not None:
                new_ema, parts["ema"] = transform_state_dict(container, spec)
                if inner is None:
                    new_obj[ckpt.ema_key] = new_ema
                else:
                    new_obj[ckpt.ema_key] = {**ckpt.raw[ckpt.ema_key], inner: new_ema}
    else:
        raise RepairError(f"cannot repair a checkpoint of type {type(ckpt.raw).__name__}")

    if parts["model"]["dropped"] and ckpt.optimizer is not None:
        warnings.append(
            "keys were dropped but optimizer state is kept: optimizer moments are indexed by parameter "
            "position and may no longer line up with the model"
        )
    if spec.cast is not None and ckpt.optimizer is not None:
        warnings.append("optimizer state was not cast; it keeps its original dtype")

    report = {
        "input": str(ckpt.path) if ckpt.path else None,
        "operations": {
            "renames": [list(r) for r in spec.renames],
            "drops": spec.drops,
            "cast": str(spec.cast).replace("torch.", "") if spec.cast else None,
        },
        "parts": parts,
        "warnings": warnings,
    }
    return new_obj, report


def write_repaired(
    ckpt: Checkpoint,
    spec: RepairSpec,
    out_path: str | Path,
    report_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Repair ``ckpt``, save it to ``out_path``, reload it to verify, and write a JSON report."""

    out = Path(out_path)
    if ckpt.path is not None and out.resolve() == Path(ckpt.path).resolve():
        raise RepairError("refusing to overwrite the input checkpoint; choose a different OUT path")
    if out.exists() and not force:
        raise RepairError(f"{out} already exists (use --force to overwrite)")

    new_obj, report = repair_checkpoint(ckpt, spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_obj, out)

    reloaded = parse_checkpoint(load_checkpoint(out, allow_pickle=not ckpt.weights_only).obj)
    expected = _model_signature(new_obj if ckpt.is_raw_state_dict else new_obj[ckpt.model_key])
    actual = {k: (tuple(t.shape), t.dtype) for k, t in reloaded.model.items()}
    report["output"] = str(out)
    report["verify"] = {
        "reloaded_weights_only": ckpt.weights_only,
        "model_tensors": len(actual),
        "ok": actual == expected,
    }
    report["file_bytes"] = {"before": ckpt.file_bytes, "after": out.stat().st_size}

    rp = Path(report_path) if report_path else out.with_name(out.name + ".report.json")
    rp.write_text(json.dumps(report, indent=2))
    report["report_path"] = str(rp)
    return report


def _model_signature(state: Mapping[str, Any]) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    return {k: (tuple(v.shape), v.dtype) for k, v in state.items() if isinstance(v, torch.Tensor)}


def _ema_container(value: Any) -> tuple[Mapping | None, str | None]:
    if isinstance(value, Mapping) and is_tensor_dict(value):
        return value, None
    if isinstance(value, Mapping):
        for inner in ("shadow", "state_dict", "model", "module", "params", "shadow_params"):
            if inner in value and isinstance(value[inner], Mapping) and is_tensor_dict(value[inner]):
                return value[inner], inner
    return None, None


def _compile(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise RepairError(f"invalid regex '{pattern}': {exc}") from None
