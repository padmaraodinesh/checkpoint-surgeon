from __future__ import annotations

import argparse

import pytest
import torch

from checkpoint_surgeon.inspection import inspect_checkpoint
from checkpoint_surgeon.loader import CheckpointLoadError, load_checkpoint
from checkpoint_surgeon.structure import parse_checkpoint
from conftest import MLP, SmallCNN, full_checkpoint, save_and_parse, train_mlp


def test_raw_state_dict_detected(tmp_path):
    model = SmallCNN()
    ckpt = save_and_parse(model.state_dict(), tmp_path / "raw.pt")
    assert ckpt.kind == "state_dict"
    assert ckpt.optimizer is None and ckpt.scheduler is None
    assert set(ckpt.model) == set(model.state_dict())


def test_training_checkpoint_parts_located(tmp_path, full_ckpt):
    ckpt = save_and_parse(full_ckpt, tmp_path / "full.pt")
    assert ckpt.kind == "training"
    assert ckpt.model_key == "model"
    assert ckpt.optimizer_key == "optimizer"
    assert ckpt.scheduler["last_epoch"] == 5
    assert ckpt.ema is not None and len(ckpt.ema) == 4
    assert ckpt.epoch == 5 and ckpt.step == 5 and ckpt.step_key == "global_step"
    assert set(ckpt.rng_keys) == {"rng_state", "python_rng_state"}
    assert ckpt.config_says_ema()
    assert ckpt.weights_only


def test_lightning_style_checkpoint(tmp_path):
    model, opt, sched = train_mlp(3)
    obj = {
        "pytorch-lightning_version": "2.4.0",
        "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()},
        "optimizer_states": [opt.state_dict()],
        "lr_schedulers": [sched.state_dict()],
        "epoch": 0,
        "global_step": 3,
    }
    ckpt = save_and_parse(obj, tmp_path / "pl.ckpt")
    assert ckpt.kind == "lightning"
    assert ckpt.model_key == "state_dict"
    assert ckpt.optimizer is not None and "param_groups" in ckpt.optimizer
    assert ckpt.scheduler["last_epoch"] == 3


def test_inspect_counts_params(tmp_path):
    model = MLP()
    ckpt = save_and_parse({"model": model.state_dict(), "epoch": 1}, tmp_path / "m.pt")
    report = inspect_checkpoint(ckpt)
    assert report["total_params"] == sum(p.numel() for p in model.parameters())
    assert report["num_tensors"] == 4
    assert report["tensors"][0] == {"name": "fc1.weight", "shape": [16, 6], "dtype": "float32", "numel": 96}
    assert report["parts"]["optimizer"] is None


def test_weights_only_refuses_pickled_objects_without_opt_in(tmp_path):
    path = tmp_path / "ns.pt"
    torch.save({"model": MLP().state_dict(), "args": argparse.Namespace(use_ema=True)}, path)
    with pytest.raises(CheckpointLoadError, match="--allow-pickle"):
        load_checkpoint(path)
    result = load_checkpoint(path, allow_pickle=True)
    assert not result.weights_only and result.note
    ckpt = parse_checkpoint(result.obj, result)
    assert ckpt.config_key == "args" and ckpt.config_says_ema()


def test_garbage_file_is_a_clear_error(tmp_path):
    path = tmp_path / "garbage.pt"
    path.write_bytes(b"definitely not a checkpoint")
    with pytest.raises(CheckpointLoadError):
        load_checkpoint(path)


def test_unsupported_top_level_type():
    with pytest.raises(ValueError, match="unsupported"):
        parse_checkpoint([1, 2, 3])


def test_full_checkpoint_helper_is_deterministic():
    a, b = full_checkpoint(), full_checkpoint()
    assert torch.equal(a["model"]["fc1.weight"], b["model"]["fc1.weight"])
