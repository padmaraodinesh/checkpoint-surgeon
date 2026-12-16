"""`resume-check`: will this checkpoint resume training exactly where it stopped?"""

from __future__ import annotations

from typing import Any

from checkpoint_surgeon.findings import Finding, sort_findings
from checkpoint_surgeon.optim import group_lrs, has_initial_lr, param_ids, step_values
from checkpoint_surgeon.structure import Checkpoint

LR_RTOL = 1e-6


def resume_check(ckpt: Checkpoint) -> tuple[dict[str, Any], list[Finding]]:
    """Return a report of resume-relevant state and the findings that would break a resume."""
    findings: list[Finding] = []
    passed: list[str] = []

    if ckpt.is_raw_state_dict or ckpt.kind == "module":
        findings.append(
            Finding(
                "error",
                "WEIGHTS_ONLY_CHECKPOINT",
                "checkpoint is a bare state_dict: optimizer, scheduler, RNG and step counters are all lost",
            )
        )
        return _report(ckpt, findings, passed), sort_findings(findings)

    if not ckpt.model:
        findings.append(Finding("error", "NO_MODEL_TENSORS", "no model state_dict found"))
    else:
        passed.append("model weights present")

    _check_optimizer(ckpt, findings, passed)
    _check_scheduler(ckpt, findings, passed)
    _check_rng(ckpt, findings, passed)
    _check_ema(ckpt, findings, passed)
    _check_counters(ckpt, findings, passed)
    return _report(ckpt, findings, passed), sort_findings(findings)


def _check_optimizer(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> None:
    opt = ckpt.optimizer
    if opt is None:
        findings.append(
            Finding(
                "error",
                "MISSING_OPTIMIZER",
                "no optimizer state: momentum/Adam moments restart from zero, causing a loss spike on resume",
            )
        )
        return
    if not opt.get("state"):
        findings.append(
            Finding(
                "warning",
                "EMPTY_OPTIMIZER_STATE",
                "optimizer state is empty: it was saved before the first step or its moments were stripped",
            )
        )
    else:
        passed.append(f"optimizer state for {len(opt['state'])} params")
    n_float = sum(1 for t in ckpt.model.values() if t.is_floating_point())
    n_params = len(param_ids(opt))
    if ckpt.model and n_params > n_float:
        findings.append(
            Finding(
                "error",
                "OPTIMIZER_PARAM_COUNT",
                f"optimizer tracks {n_params} params but model has {n_float} float tensors: "
                "load_state_dict will fail or misalign moments",
            )
        )


def _check_scheduler(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> None:
    opt = ckpt.optimizer
    sched = ckpt.scheduler
    if sched is None:
        if opt is not None and has_initial_lr(opt):
            findings.append(
                Finding(
                    "error",
                    "MISSING_SCHEDULER",
                    "optimizer param groups carry 'initial_lr' (an LR scheduler was attached) but no "
                    "scheduler state was saved: the schedule restarts at last_epoch=-1 on resume",
                )
            )
        else:
            findings.append(
                Finding("warning", "MISSING_SCHEDULER", "no scheduler state saved (fine only if the LR is constant)")
            )
        return
    last_epoch = sched.get("last_epoch")
    passed.append(f"scheduler state (last_epoch={last_epoch})")

    last_lr = sched.get("_last_lr")
    if opt is not None and isinstance(last_lr, (list, tuple)):
        opt_lrs = group_lrs(opt)
        for i, (s_lr, o_lr) in enumerate(zip(last_lr, opt_lrs)):
            if o_lr is None or s_lr is None:
                continue
            if abs(float(s_lr) - o_lr) > LR_RTOL * max(abs(o_lr), 1e-12):
                findings.append(
                    Finding(
                        "warning",
                        "SCHEDULER_LR_MISMATCH",
                        f"group {i}: scheduler _last_lr {float(s_lr):.6g} != optimizer lr {o_lr:.6g} "
                        "(optimizer and scheduler saved at different points)",
                    )
                )

    if isinstance(last_epoch, int) and last_epoch >= 0:
        candidates = {c for c in (ckpt.epoch, ckpt.step) if c is not None}
        near = {c + d for c in candidates for d in (-1, 0, 1)}
        if candidates and last_epoch not in near:
            findings.append(
                Finding(
                    "warning",
                    "SCHEDULER_COUNTER_MISMATCH",
                    f"scheduler last_epoch {last_epoch} matches neither epoch {ckpt.epoch} nor step {ckpt.step}",
                )
            )


def _check_rng(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> None:
    if ckpt.rng_keys:
        passed.append(f"RNG state ({', '.join(ckpt.rng_keys)})")
        return
    findings.append(
        Finding(
            "warning",
            "MISSING_RNG_STATE",
            "no RNG state: data order, dropout and augmentation diverge from an uninterrupted run",
        )
    )


def _check_ema(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> None:
    wants_ema = ckpt.config_says_ema()
    if ckpt.ema is not None:
        passed.append(f"EMA weights ({len(ckpt.ema)} tensors)")
        missing = sorted(set(ckpt.model) - set(ckpt.ema))
        float_missing = [k for k in missing if ckpt.model[k].is_floating_point()]
        if ckpt.model and float_missing and len(float_missing) == len(
            [k for k in ckpt.model if ckpt.model[k].is_floating_point()]
        ):
            findings.append(
                Finding(
                    "warning",
                    "EMA_KEY_MISMATCH",
                    "no EMA key matches a model key (different prefix?); EMA load_state_dict will fail",
                )
            )
        return
    if wants_ema:
        findings.append(
            Finding(
                "error",
                "MISSING_EMA",
                f"config '{ckpt.config_key}' enables EMA but no EMA weights were saved: "
                "EMA restarts from current weights",
            )
        )


def _check_counters(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> None:
    if ckpt.epoch is None and ckpt.step is None:
        findings.append(
            Finding("warning", "MISSING_COUNTERS", "no epoch or step counter: training restarts at epoch 0")
        )
        return
    passed.append(f"counters (epoch={ckpt.epoch}, step={ckpt.step})")
    if ckpt.epoch is not None and ckpt.step is not None and ckpt.step < ckpt.epoch:
        findings.append(
            Finding(
                "warning",
                "STEP_EPOCH_INCONSISTENT",
                f"step {ckpt.step} < epoch {ckpt.epoch}: at least one step per epoch is expected",
            )
        )
    steps = step_values(ckpt.optimizer) if ckpt.optimizer is not None else []
    if steps and ckpt.step is not None and max(steps) != ckpt.step:
        findings.append(
            Finding(
                "warning",
                "OPTIMIZER_STEP_MISMATCH",
                f"optimizer step counter {max(steps)} != stored {ckpt.step_key} {ckpt.step}",
            )
        )


def _report(ckpt: Checkpoint, findings: list[Finding], passed: list[str]) -> dict[str, Any]:
    ordered = sort_findings(findings)
    return {
        "path": str(ckpt.path) if ckpt.path else None,
        "structure": ckpt.kind,
        "resumable": not any(f.severity == "error" for f in ordered),
        "passed": passed,
        "findings": [f.to_dict() for f in ordered],
    }
