from __future__ import annotations

import argparse
import copy
import json

import pytest
import torch
from click.testing import CliRunner

from checkpoint_surgeon.cli import main


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_inspect_json(runner, save, full_ckpt):
    path = save(full_ckpt)
    result = runner.invoke(main, ["inspect", str(path), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["structure"] == "training"
    assert data["total_params"] == 6 * 16 + 16 + 16 * 3 + 3


def test_inspect_human_output(runner, save, full_ckpt):
    result = runner.invoke(main, ["inspect", str(save(full_ckpt))])
    assert result.exit_code == 0
    assert "fc1.weight" in result.output and "total params" in result.output


def test_health_exit_codes_and_strict_json(runner, save, full_ckpt):
    assert runner.invoke(main, ["health", str(save(full_ckpt, "ok.pt"))]).exit_code == 0
    bad = copy.deepcopy(full_ckpt)
    bad["model"]["fc1.weight"][0, 0] = float("nan")
    result = runner.invoke(main, ["health", str(save(bad, "bad.pt")), "--json"])
    assert result.exit_code == 1
    data = json.loads(result.output)
    assert data["findings"][0]["code"] == "NONFINITE_WEIGHTS"


def test_resume_check_strict_turns_warnings_into_failure(runner, save, full_ckpt):
    no_rng = copy.deepcopy(full_ckpt)
    del no_rng["rng_state"], no_rng["python_rng_state"]
    path = str(save(no_rng))
    assert runner.invoke(main, ["resume-check", path]).exit_code == 0
    assert runner.invoke(main, ["resume-check", path, "--strict"]).exit_code == 1


def test_diff_and_repair_round_trip(runner, save, full_ckpt, tmp_path):
    wrapped = copy.deepcopy(full_ckpt)
    wrapped["model"] = {f"module.{k}": v for k, v in full_ckpt["model"].items()}
    a, b = str(save(full_ckpt, "a.pt")), str(save(wrapped, "b.pt"))

    before = runner.invoke(main, ["diff", a, b])
    assert before.exit_code == 1 and "prefix 'module.'" in before.output

    out = str(tmp_path / "fixed.pt")
    repaired = runner.invoke(main, ["repair", b, out, "--strip-ddp", "--json"])
    assert repaired.exit_code == 0, repaired.output
    assert json.loads(repaired.output)["verify"]["ok"]

    after = runner.invoke(main, ["diff", a, out, "--json"])
    assert after.exit_code == 0
    assert json.loads(after.output)["model"]["num_identical"] == 4


def test_load_errors_exit_2(runner, tmp_path):
    result = runner.invoke(main, ["inspect", str(tmp_path / "missing.pt")])
    assert result.exit_code == 2 and "not found" in result.output


def test_diff_fails_when_nan_appears_even_with_same_keys(runner, save, full_ckpt):
    bad = copy.deepcopy(full_ckpt)
    bad["model"]["fc2.weight"][0, 0] = float("nan")
    result = runner.invoke(main, ["diff", str(save(full_ckpt, "a.pt")), str(save(bad, "b.pt")), "--json"])
    assert result.exit_code == 1
    top = json.loads(result.output)["model"]["changes"][0]
    assert top["key"] == "fc2.weight" and top["nonfinite_mismatches"] == 1


def test_allow_pickle_flag(runner, tmp_path, full_ckpt):
    path = tmp_path / "ns.pt"
    torch.save({**full_ckpt, "config": argparse.Namespace(use_ema=True)}, path)
    assert runner.invoke(main, ["inspect", str(path)]).exit_code == 2
    result = runner.invoke(main, ["inspect", str(path), "--allow-pickle", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["loaded_with_weights_only"] is False
