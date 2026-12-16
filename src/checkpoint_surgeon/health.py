"""`health`: numerical sanity of weights and optimizer state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from checkpoint_surgeon.findings import Finding, sort_findings
from checkpoint_surgeon.optim import param_ids, state_tensors, step_values
from checkpoint_surgeon.structure import Checkpoint


@dataclass(frozen=True)
class HealthConfig:
    dead_atol: float = 1e-8
    dead_rtol: float = 1e-3
    max_abs: float = 1e4


def nonfinite_counts(t: torch.Tensor) -> tuple[int, int]:
    if not (t.is_floating_point() or t.is_complex()):
        return 0, 0
    return int(torch.isnan(t).sum()), int(torch.isinf(t).sum())


def row_norms(weight: torch.Tensor) -> torch.Tensor:
    """L2 norm of each output unit: a Linear row or a Conv filter."""
    return weight.detach().to(torch.float64).reshape(weight.shape[0], -1).norm(dim=1)


def dead_units(weight: torch.Tensor, cfg: HealthConfig) -> tuple[int, int]:
    """Count output units whose weight norm is ~0, absolutely or relative to the layer median."""
    norms = row_norms(weight)
    finite = norms[torch.isfinite(norms)]
    if finite.numel() == 0:
        return 0, int(norms.numel())
    threshold = max(cfg.dead_atol, cfg.dead_rtol * float(finite.median()))
    return int((finite <= threshold).sum()), int(norms.numel())


def layer_stats(name: str, t: torch.Tensor, cfg: HealthConfig) -> dict[str, Any]:
    n_nan, n_inf = nonfinite_counts(t)
    stats: dict[str, Any] = {"name": name, "numel": t.numel(), "nan": n_nan, "inf": n_inf}
    if not t.is_floating_point() or t.numel() == 0:
        return stats
    finite = t.detach().to(torch.float64)
    finite = finite[torch.isfinite(finite)]
    stats["norm"] = float(finite.norm()) if finite.numel() else None
    stats["max_abs"] = float(finite.abs().max()) if finite.numel() else None
    stats["std"] = float(finite.std()) if finite.numel() > 1 else 0.0
    if t.ndim >= 2 and name.endswith("weight"):
        dead, total = dead_units(t, cfg)
        stats["dead_units"] = dead
        stats["units"] = total
    return stats


def check_tensors(
    tensors: dict[str, torch.Tensor], where: str, cfg: HealthConfig
) -> tuple[list[dict[str, Any]], list[Finding]]:
    layers: list[dict[str, Any]] = []
    findings: list[Finding] = []
    for name, t in tensors.items():
        s = layer_stats(name, t, cfg)
        layers.append(s)
        if s["nan"] or s["inf"]:
            findings.append(
                Finding("error", "NONFINITE_WEIGHTS", f"{where}: {s['nan']} NaN and {s['inf']} Inf of {t.numel()} values", name)
            )
        if s.get("max_abs") is not None and s["max_abs"] > cfg.max_abs:
            findings.append(
                Finding("warning", "EXPLODING_WEIGHTS", f"{where}: max |w| = {s['max_abs']:.3g} > {cfg.max_abs:g}", name)
            )
        if s.get("dead_units"):
            dead, total = s["dead_units"], s["units"]
            severity = "error" if dead == total else "warning"
            findings.append(
                Finding(severity, "DEAD_UNITS", f"{where}: {dead}/{total} output units have ~zero weight norm", name)
            )
    return layers, findings


def check_optimizer(ckpt: Checkpoint) -> tuple[dict[str, Any], list[Finding]]:
    opt = ckpt.optimizer
    if opt is None:
        return {"present": False}, []
    findings: list[Finding] = []
    negative_sq = 0
    nonfinite_states = 0
    for pid, name, value in state_tensors(opt):
        if not value.is_floating_point():
            continue
        n_nan, n_inf = nonfinite_counts(value)
        if n_nan or n_inf:
            nonfinite_states += 1
            findings.append(
                Finding("error", "OPTIMIZER_NONFINITE", f"param {pid} '{name}': {n_nan} NaN, {n_inf} Inf", f"state.{pid}.{name}")
            )
        if name in ("exp_avg_sq", "max_exp_avg_sq", "square_avg") and bool((value < 0).any()):
            negative_sq += 1
            findings.append(
                Finding(
                    "error",
                    "OPTIMIZER_NEGATIVE_SECOND_MOMENT",
                    f"param {pid} '{name}' has {int((value < 0).sum())} negative value(s) (must be >= 0)",
                    f"state.{pid}.{name}",
                )
            )

    steps = step_values(opt)
    if steps and min(steps) != max(steps):
        findings.append(
            Finding("warning", "OPTIMIZER_STEP_SPREAD", f"per-param step counters differ: min {min(steps)}, max {max(steps)}")
        )
    if steps and ckpt.step is not None and max(steps) != ckpt.step:
        detail = " (more optimizer updates than recorded steps)" if max(steps) > ckpt.step else ""
        findings.append(
            Finding(
                "warning",
                "OPTIMIZER_STEP_MISMATCH",
                f"optimizer step {max(steps)} != stored {ckpt.step_key} {ckpt.step}{detail}",
            )
        )

    for i, group in enumerate(opt.get("param_groups", [])):
        lr = group.get("lr")
        lr_val = float(lr) if isinstance(lr, (int, float, torch.Tensor)) else None
        if lr_val is not None and (lr_val != lr_val or lr_val <= 0):
            findings.append(Finding("warning", "OPTIMIZER_BAD_LR", f"param group {i} lr = {lr_val}"))

    findings.extend(_optimizer_shape_findings(ckpt))
    summary = {
        "present": True,
        "num_params": len(param_ids(opt)),
        "step_min": min(steps) if steps else None,
        "step_max": max(steps) if steps else None,
        "negative_second_moment_tensors": negative_sq,
        "nonfinite_state_tensors": nonfinite_states,
    }
    return summary, findings


def _optimizer_shape_findings(ckpt: Checkpoint) -> list[Finding]:
    """Each optimizer moment must have the shape of some model parameter."""
    if ckpt.optimizer is None or not ckpt.model:
        return []
    model_shapes = {tuple(t.shape) for t in ckpt.model.values() if t.is_floating_point()}
    findings: list[Finding] = []
    n_params = len(param_ids(ckpt.optimizer))
    n_float = sum(1 for t in ckpt.model.values() if t.is_floating_point())
    if n_params > n_float:
        findings.append(
            Finding(
                "error",
                "OPTIMIZER_PARAM_COUNT",
                f"optimizer tracks {n_params} params but the model has only {n_float} float tensors",
            )
        )
    orphan = sorted(
        {
            f"state.{pid}.{name}{tuple(v.shape)}"
            for pid, name, v in state_tensors(ckpt.optimizer)
            if v.ndim > 0 and name != "step" and tuple(v.shape) not in model_shapes
        }
    )
    if orphan:
        findings.append(
            Finding(
                "error",
                "OPTIMIZER_SHAPE_MISMATCH",
                f"{len(orphan)} optimizer state tensors match no model parameter shape, e.g. {orphan[0]}",
            )
        )
    return findings


def health_check(
    ckpt: Checkpoint, cfg: HealthConfig | None = None
) -> tuple[dict[str, Any], list[Finding]]:
    """Return a JSON-serialisable report and the sorted findings."""
    cfg = cfg or HealthConfig()
    layers, findings = check_tensors(ckpt.model, "model", cfg)
    if ckpt.ema is not None:
        _, ema_findings = check_tensors(ckpt.ema, "ema", cfg)
        findings.extend(Finding(f.severity, f.code, f.message, f"ema:{f.key}") for f in ema_findings)
    optimizer, opt_findings = check_optimizer(ckpt)
    findings.extend(opt_findings)
    if not ckpt.model:
        findings.append(Finding("error", "NO_MODEL_TENSORS", "no model state_dict found in checkpoint"))
    findings = sort_findings(findings)
    report = {
        "path": str(ckpt.path) if ckpt.path else None,
        "num_tensors": len(layers),
        "layers": layers,
        "optimizer": optimizer,
        "findings": [f.to_dict() for f in findings],
    }
    return report, findings
