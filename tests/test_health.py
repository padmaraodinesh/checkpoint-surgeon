from __future__ import annotations

import copy

import torch

from checkpoint_surgeon.health import HealthConfig, dead_units, health_check
from conftest import SmallCNN, save_and_parse


def codes(findings) -> set[str]:
    return {f.code for f in findings}


def test_healthy_checkpoint_has_no_findings(tmp_path, full_ckpt):
    report, findings = health_check(save_and_parse(full_ckpt, tmp_path / "h.pt"))
    assert findings == []
    assert report["optimizer"]["step_max"] == 5
    assert all(layer["nan"] == 0 for layer in report["layers"])


def test_nan_and_inf_detected_in_model_and_ema(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["model"]["fc1.weight"][0, 0] = float("nan")
    bad["model"]["fc1.weight"][1, 1] = float("inf")
    bad["ema"]["fc2.bias"][0] = float("nan")
    _, findings = health_check(save_and_parse(bad, tmp_path / "nan.pt"))
    nonfinite = [f for f in findings if f.code == "NONFINITE_WEIGHTS"]
    assert {f.key for f in nonfinite} == {"fc1.weight", "ema:fc2.bias"}
    assert "1 NaN and 1 Inf" in next(f.message for f in nonfinite if f.key == "fc1.weight")
    assert all(f.severity == "error" for f in nonfinite)


def test_dead_conv_filters(tmp_path):
    torch.manual_seed(0)
    state = SmallCNN().state_dict()
    state["conv.weight"][1] = 0.0
    state["conv.weight"][3] = 1e-9
    report, findings = health_check(save_and_parse(state, tmp_path / "dead.pt"))
    dead = [f for f in findings if f.code == "DEAD_UNITS"]
    assert len(dead) == 1 and dead[0].key == "conv.weight" and "2/4" in dead[0].message
    conv = next(layer for layer in report["layers"] if layer["name"] == "conv.weight")
    assert conv["dead_units"] == 2 and conv["units"] == 4


def test_fully_zero_layer_is_an_error():
    dead, total = dead_units(torch.zeros(5, 3), HealthConfig())
    assert (dead, total) == (5, 5)


def test_negative_adam_second_moment_and_nan_moment(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["optimizer"]["state"][0]["exp_avg_sq"][0, 0] = -1.0
    bad["optimizer"]["state"][2]["exp_avg"][0, 0] = float("nan")
    report, findings = health_check(save_and_parse(bad, tmp_path / "opt.pt"))
    assert {"OPTIMIZER_NEGATIVE_SECOND_MOMENT", "OPTIMIZER_NONFINITE"} <= codes(findings)
    assert report["optimizer"]["negative_second_moment_tensors"] == 1


def test_step_counter_mismatch_and_spread(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["global_step"] = 100
    bad["optimizer"]["state"][1]["step"] = torch.tensor(3.0)
    _, findings = health_check(save_and_parse(bad, tmp_path / "steps.pt"))
    assert {"OPTIMIZER_STEP_MISMATCH", "OPTIMIZER_STEP_SPREAD"} <= codes(findings)


def test_optimizer_from_a_different_model(tmp_path, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["model"] = SmallCNN().state_dict()
    bad["ema"] = SmallCNN().state_dict()
    _, findings = health_check(save_and_parse(bad, tmp_path / "mismatch.pt"))
    assert "OPTIMIZER_SHAPE_MISMATCH" in codes(findings)


def test_exploding_weights_threshold(tmp_path):
    state = {"w.weight": torch.full((2, 2), 5.0)}
    _, findings = health_check(save_and_parse(state, tmp_path / "big.pt"), HealthConfig(max_abs=1.0))
    assert "EXPLODING_WEIGHTS" in codes(findings)
