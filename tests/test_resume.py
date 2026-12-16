from __future__ import annotations

import copy

from checkpoint_surgeon.resume import resume_check
from conftest import save_and_parse, train_mlp


def run(obj, tmp_path):
    return resume_check(save_and_parse(obj, tmp_path / "r.pt"))


def by_code(findings):
    return {f.code: f for f in findings}


def test_complete_checkpoint_is_resumable(tmp_path, full_ckpt):
    report, findings = run(full_ckpt, tmp_path)
    assert report["resumable"] and findings == []
    assert len(report["passed"]) == 6


def test_raw_state_dict_cannot_resume(tmp_path, full_ckpt):
    report, findings = run(full_ckpt["model"], tmp_path)
    assert not report["resumable"]
    assert [f.code for f in findings] == ["WEIGHTS_ONLY_CHECKPOINT"]


def test_missing_scheduler_with_active_schedule_is_error(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    del bad["scheduler"]
    report, findings = run(bad, tmp_path)
    f = by_code(findings)["MISSING_SCHEDULER"]
    assert f.severity == "error" and "initial_lr" in f.message
    assert not report["resumable"]


def test_missing_scheduler_without_schedule_is_warning(tmp_path):
    model, opt, _ = train_mlp(3, scheduler=False)
    obj = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": 3, "rng": {}}
    report, findings = run(obj, tmp_path)
    assert by_code(findings)["MISSING_SCHEDULER"].severity == "warning"
    assert report["resumable"]


def test_missing_optimizer_rng_and_ema(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    for key in ("optimizer", "rng_state", "python_rng_state", "ema"):
        del bad[key]
    report, findings = run(bad, tmp_path)
    codes = by_code(findings)
    assert codes["MISSING_OPTIMIZER"].severity == "error"
    assert codes["MISSING_RNG_STATE"].severity == "warning"
    assert codes["MISSING_EMA"].severity == "error"
    assert not report["resumable"]


def test_missing_ema_is_fine_when_config_does_not_use_it(tmp_path, full_ckpt):
    ok = copy.deepcopy(full_ckpt)
    del ok["ema"]
    ok["config"] = {"ema": {"decay": 0.0}, "use_ema": False}
    _, findings = run(ok, tmp_path)
    assert "MISSING_EMA" not in by_code(findings)


def test_step_and_scheduler_counter_inconsistencies(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["global_step"] = 1
    bad["epoch"] = 40
    bad["scheduler"]["last_epoch"] = 17
    _, findings = run(bad, tmp_path)
    codes = by_code(findings)
    assert {"STEP_EPOCH_INCONSISTENT", "OPTIMIZER_STEP_MISMATCH", "SCHEDULER_COUNTER_MISMATCH"} <= set(codes)


def test_scheduler_lr_out_of_sync_with_optimizer(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["optimizer"]["param_groups"][0]["lr"] = 0.5
    _, findings = run(bad, tmp_path)
    assert "SCHEDULER_LR_MISMATCH" in by_code(findings)


def test_missing_counters(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    del bad["epoch"], bad["global_step"]
    _, findings = run(bad, tmp_path)
    assert "MISSING_COUNTERS" in by_code(findings)
