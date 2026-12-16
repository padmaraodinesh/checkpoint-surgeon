from __future__ import annotations

import torch

from checkpoint_surgeon.diff import compare_tensors, diff_checkpoints, find_prefix_mapping, tensor_change
from conftest import full_checkpoint, save_and_parse


def test_identical_checkpoints(tmp_path, full_ckpt):
    a = save_and_parse(full_ckpt, tmp_path / "a.pt")
    b = save_and_parse(full_ckpt, tmp_path / "b.pt")
    report = diff_checkpoints(a, b)
    m = report["model"]
    assert m["missing_in_b"] == [] and m["unexpected_in_b"] == []
    assert m["num_identical"] == m["num_compared"] == 4


def test_missing_unexpected_shape_and_dtype(tmp_path):
    base = full_checkpoint()["model"]
    other = dict(base)
    del other["fc2.bias"]
    other["fc3.weight"] = torch.zeros(2, 2)
    other["fc1.weight"] = torch.zeros(8, 6)
    other["fc1.bias"] = base["fc1.bias"].half()
    m = compare_tensors(base, other)
    assert m["missing_in_b"] == ["fc2.bias"]
    assert m["unexpected_in_b"] == ["fc3.weight"]
    assert m["shape_mismatches"] == [{"key": "fc1.weight", "a": [16, 6], "b": [8, 6]}]
    assert m["dtype_changes"][0]["key"] == "fc1.bias"


def test_training_progress_shows_up(tmp_path):
    a = save_and_parse(full_checkpoint(steps=2), tmp_path / "a.pt")
    b = save_and_parse(full_checkpoint(steps=6), tmp_path / "b.pt")
    report = diff_checkpoints(a, b)
    assert report["optimizer"]["step"] == {"a": 2, "b": 6}
    assert report["optimizer"]["lr_changes"] == [{"group": 0, "a": 0.005, "b": 0.00125}]
    assert report["scheduler"]["last_epoch_a"] == 2 and report["scheduler"]["last_epoch_b"] == 6
    assert all(not c["identical"] for c in report["model"]["changes"])
    rels = [c["rel_change"] for c in report["model"]["changes"]]
    assert rels == sorted(rels, reverse=True)


def test_ddp_prefix_detected_and_values_still_compared():
    base = full_checkpoint()["model"]
    wrapped = {f"module.{k}": v.clone() for k, v in base.items()}
    wrapped["module.fc2.weight"][0, 0] = float("nan")
    m = compare_tensors(base, wrapped)
    assert "module." in m["prefix_hint"] and m["aligned_by_prefix"]
    top = m["changes"][0]
    assert top["key"] == "fc2.weight ~ module.fc2.weight"
    assert top["nonfinite_mismatches"] == 1
    assert m["num_identical"] == 3


def test_compile_prefix_mapping():
    hint, mapping = find_prefix_mapping(["a.w", "b.w"], ["_orig_mod.a.w", "_orig_mod.b.w"])
    assert "_orig_mod." in hint and mapping == {"a.w": "_orig_mod.a.w", "b.w": "_orig_mod.b.w"}
    assert find_prefix_mapping(["a.w"], ["zzz"]) == (None, {})


def test_tensor_change_relative_value():
    a = torch.tensor([3.0, 4.0])
    change = tensor_change(a, a + torch.tensor([0.0, 0.5]))
    assert change["max_abs_diff"] == 0.5
    assert abs(change["rel_change"] - 0.1) < 1e-12
