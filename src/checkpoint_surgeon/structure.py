"""Detect what a checkpoint object contains and where each part lives."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from checkpoint_surgeon.loader import LoadResult

MODEL_KEYS = ("model", "model_state_dict", "state_dict", "model_state", "net", "network", "weights")
OPTIMIZER_KEYS = ("optimizer", "optimizer_state_dict", "optim", "opt", "optimizer_states")
SCHEDULER_KEYS = ("scheduler", "lr_scheduler", "scheduler_state_dict", "sched", "lr_schedulers")
EMA_KEYS = ("ema", "ema_state_dict", "model_ema", "ema_model", "ema_state")
EPOCH_KEYS = ("epoch", "epochs", "cur_epoch")
STEP_KEYS = ("global_step", "step", "iteration", "iter", "steps", "num_updates")
CONFIG_KEYS = ("config", "cfg", "hparams", "hyper_parameters", "args", "train_config")
RNG_MARKERS = ("rng", "random_state", "generator", "seed_state")
EMA_CONFIG_NAMES = frozenset({"ema", "use_ema", "model_ema", "ema_decay", "ema_enabled", "enable_ema"})


@dataclass
class Checkpoint:
    """A parsed checkpoint with its parts located by key."""

    raw: Any
    kind: str
    model: dict[str, torch.Tensor]
    model_key: str | None
    optimizer: dict[str, Any] | None = None
    optimizer_key: str | None = None
    scheduler: dict[str, Any] | None = None
    scheduler_key: str | None = None
    ema: dict[str, torch.Tensor] | None = None
    ema_key: str | None = None
    epoch: int | None = None
    epoch_key: str | None = None
    step: int | None = None
    step_key: str | None = None
    rng_keys: list[str] = field(default_factory=list)
    config: dict[str, Any] | None = None
    config_key: str | None = None
    other_keys: list[str] = field(default_factory=list)
    non_tensor_model_entries: list[str] = field(default_factory=list)
    path: Path | None = None
    weights_only: bool = True
    file_bytes: int | None = None
    load_note: str | None = None

    @property
    def is_raw_state_dict(self) -> bool:
        return self.kind == "state_dict"

    def config_says_ema(self) -> bool:
        return self.config is not None and _search_ema_flag(self.config)


def parse_checkpoint(obj: Any, load: LoadResult | None = None) -> Checkpoint:
    """Classify ``obj`` as a raw state_dict or a training checkpoint and extract parts."""
    meta: dict[str, Any] = {}
    if load is not None:
        meta = {
            "path": load.path,
            "weights_only": load.weights_only,
            "file_bytes": load.file_bytes,
            "load_note": load.note,
        }

    if isinstance(obj, torch.nn.Module):
        return Checkpoint(raw=obj, kind="module", model=dict(obj.state_dict()), model_key=None, **meta)

    if not isinstance(obj, Mapping):
        raise ValueError(f"unsupported checkpoint top-level type: {type(obj).__name__}")

    if obj and is_tensor_dict(obj):
        tensors, skipped = _split_tensors(obj)
        return Checkpoint(
            raw=obj,
            kind="state_dict",
            model=tensors,
            model_key=None,
            non_tensor_model_entries=skipped,
            **meta,
        )

    used: set[str] = set()
    model_key = _first_key(obj, MODEL_KEYS, _looks_like_state_dict)
    model: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    if model_key is not None:
        model, skipped = _split_tensors(obj[model_key])
        used.add(model_key)

    optimizer_key = _first_key(obj, OPTIMIZER_KEYS, lambda v: _unwrap_list(v) is not None)
    optimizer = _unwrap_list(obj[optimizer_key]) if optimizer_key else None
    if optimizer is not None and not _looks_like_optimizer(optimizer):
        optimizer, optimizer_key = None, None
    if optimizer_key:
        used.add(optimizer_key)

    scheduler_key = _first_key(obj, SCHEDULER_KEYS, lambda v: _unwrap_list(v) is not None)
    scheduler = _unwrap_list(obj[scheduler_key]) if scheduler_key else None
    if scheduler_key:
        used.add(scheduler_key)

    ema_key = _first_key(obj, EMA_KEYS, lambda v: _ema_tensors(v) is not None)
    ema = _ema_tensors(obj[ema_key]) if ema_key else None
    if ema_key:
        used.add(ema_key)

    epoch_key = _first_key(obj, EPOCH_KEYS, _is_int_like)
    step_key = _first_key(obj, STEP_KEYS, _is_int_like)
    used.update(k for k in (epoch_key, step_key) if k)

    config_key = _first_key(obj, CONFIG_KEYS, lambda v: isinstance(v, Mapping) or hasattr(v, "__dict__"))
    config = _as_dict(obj[config_key]) if config_key else None
    if config_key:
        used.add(config_key)

    rng_keys = [k for k in obj if isinstance(k, str) and any(m in k.lower() for m in RNG_MARKERS)]
    used.update(rng_keys)

    is_lightning = "pytorch-lightning_version" in obj or "optimizer_states" in obj
    kind = "lightning" if is_lightning else ("training" if model_key else "unknown")

    return Checkpoint(
        raw=obj,
        kind=kind,
        model=model,
        model_key=model_key,
        optimizer=optimizer,
        optimizer_key=optimizer_key,
        scheduler=scheduler,
        scheduler_key=scheduler_key,
        ema=ema,
        ema_key=ema_key,
        epoch=int(obj[epoch_key]) if epoch_key else None,
        epoch_key=epoch_key,
        step=int(obj[step_key]) if step_key else None,
        step_key=step_key,
        rng_keys=rng_keys,
        config=config,
        config_key=config_key,
        other_keys=[str(k) for k in obj if k not in used],
        non_tensor_model_entries=skipped,
        **meta,
    )


def describe_value(value: Any) -> str:
    """One-line summary of a top-level checkpoint value."""
    if isinstance(value, torch.Tensor):
        return f"Tensor{tuple(value.shape)} {str(value.dtype).replace('torch.', '')}"
    if isinstance(value, Mapping):
        n_tensors = sum(isinstance(v, torch.Tensor) for v in value.values())
        return f"dict[{len(value)}] ({n_tensors} tensor{'s' if n_tensors != 1 else ''})" if n_tensors else f"dict[{len(value)}]"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__}[{len(value)}]"
    if isinstance(value, (int, float, bool, str)) or value is None:
        text = repr(value)
        return text if len(text) <= 40 else text[:37] + "..."
    return type(value).__name__


def is_tensor_dict(obj: Mapping) -> bool:
    values = list(obj.values())
    n_tensors = sum(isinstance(v, torch.Tensor) for v in values)
    return n_tensors > 0 and n_tensors >= 0.8 * len(values)


def _looks_like_state_dict(value: Any) -> bool:
    return isinstance(value, Mapping) and any(isinstance(v, torch.Tensor) for v in value.values())


def _looks_like_optimizer(value: Any) -> bool:
    return isinstance(value, Mapping) and "param_groups" in value and "state" in value


def _unwrap_list(value: Any) -> dict[str, Any] | None:
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) >= 1 else None
    return dict(value) if isinstance(value, Mapping) else None


def _ema_tensors(value: Any) -> dict[str, torch.Tensor] | None:
    if not isinstance(value, Mapping):
        return None
    if is_tensor_dict(value):
        return _split_tensors(value)[0]
    for inner in ("shadow", "state_dict", "model", "module", "params", "shadow_params"):
        if inner in value and isinstance(value[inner], Mapping) and is_tensor_dict(value[inner]):
            return _split_tensors(value[inner])[0]
    return None


def _split_tensors(mapping: Mapping) -> tuple[dict[str, torch.Tensor], list[str]]:
    tensors: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for k, v in mapping.items():
        if isinstance(v, torch.Tensor):
            tensors[str(k)] = v
        else:
            skipped.append(str(k))
    return tensors, skipped


def _first_key(obj: Mapping, candidates: tuple[str, ...], predicate) -> str | None:
    for key in candidates:
        if key in obj and predicate(obj[key]):
            return key
    return None


def _is_int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, torch.Tensor) and value.numel() == 1 and not value.is_floating_point()


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return dict(vars(value))


def _search_ema_flag(config: Any, depth: int = 0) -> bool:
    if depth > 4:
        return False
    if isinstance(config, Mapping):
        for k, v in config.items():
            if isinstance(k, str) and k.lower() in EMA_CONFIG_NAMES and _truthy(v):
                return True
            if isinstance(v, Mapping) and _search_ema_flag(v, depth + 1):
                return True
    return False


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "on"}
    if isinstance(value, Mapping):
        for switch in ("enabled", "enable", "use", "active"):
            if switch in value:
                return _truthy(value[switch])
        if "decay" in value:
            return _truthy(value["decay"])
        return bool(value)
    return False
