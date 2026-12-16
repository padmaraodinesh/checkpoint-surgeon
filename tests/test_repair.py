from __future__ import annotations

import json

import pytest
import torch

from checkpoint_surgeon.loader import load_checkpoint
from checkpoint_surgeon.repair import (
    STRIP_COMPILE,
    STRIP_DDP,
    RepairError,
    RepairSpec,
    parse_dtype,
    transform_state_dict,
    write_repaired,
)
from conftest import MLP, save_and_parse


def test_strip_ddp_and_compile_prefixes_then_load_into_model(tmp_path, full_ckpt):
    wrapped = dict(full_ckpt)
    wrapped["model"] = {f"module._orig_mod.{k}": v for k, v in full_ckpt["model"].items()}
    wrapped["ema"] = {f"module.{k}": v for k, v in full_ckpt["ema"].items()}
    ckpt = save_and_parse(wrapped, tmp_path / "in.pt")
    out = tmp_path / "out.pt"

    report = write_repaired(ckpt, RepairSpec(renames=[STRIP_COMPILE, STRIP_DDP]), out)

    assert report["verify"]["ok"] and report["verify"]["reloaded_weights_only"]
    assert len(report["parts"]["model"]["renamed"]) == 4
    assert len(report["parts"]["ema"]["renamed"]) == 4
    fixed = torch.load(out, weights_only=True)
    MLP().load_state_dict(fixed["model"])
    MLP().load_state_dict(fixed["ema"])
    assert fixed["optimizer"]["param_groups"] == full_ckpt["optimizer"]["param_groups"]
    saved_report = json.loads((tmp_path / "out.pt.report.json").read_text())
    assert saved_report["parts"]["model"]["renamed"][0]["to"] == "fc1.weight"


def test_drop_and_cast_raw_state_dict(tmp_path):
    state = MLP().state_dict()
    state["num_batches_tracked"] = torch.tensor(7)
    ckpt = save_and_parse(state, tmp_path / "raw.pt")
    out = tmp_path / "half.pt"
    report = write_repaired(ckpt, RepairSpec(drops=[r"^fc2\."], cast=parse_dtype("fp16")), out)

    fixed = load_checkpoint(out).obj
    assert set(fixed) == {"fc1.weight", "fc1.bias", "num_batches_tracked"}
    assert fixed["fc1.weight"].dtype == torch.float16
    assert fixed["num_batches_tracked"].dtype == torch.int64
    stats = report["parts"]["model"]
    assert stats["dropped"] == ["fc2.weight", "fc2.bias"]
    assert stats["cast_count"] == 2
    assert stats["tensor_bytes_after"] < stats["tensor_bytes_before"]


def test_dropping_keys_with_optimizer_warns(tmp_path, full_ckpt):
    ckpt = save_and_parse(full_ckpt, tmp_path / "in.pt")
    report = write_repaired(ckpt, RepairSpec(drops=["fc2.bias"]), tmp_path / "out.pt")
    assert any("optimizer" in w for w in report["warnings"])


def test_rename_collision_is_rejected():
    state = {"a.0.w": torch.zeros(1), "a.1.w": torch.zeros(1)}
    with pytest.raises(RepairError, match="collision"):
        transform_state_dict(state, RepairSpec(renames=[(r"\.\d+\.", ".")]))


def test_refuses_to_overwrite_input_and_bad_specs(tmp_path, full_ckpt):
    path = tmp_path / "in.pt"
    ckpt = save_and_parse(full_ckpt, path)
    with pytest.raises(RepairError, match="overwrite the input"):
        write_repaired(ckpt, RepairSpec(drops=["x"]), path)
    with pytest.raises(RepairError, match="nothing to do"):
        write_repaired(ckpt, RepairSpec(), tmp_path / "o.pt")
    with pytest.raises(RepairError, match="invalid regex"):
        RepairSpec(drops=["("])
    with pytest.raises(RepairError, match="unknown dtype"):
        parse_dtype("float8")
    (tmp_path / "exists.pt").write_bytes(b"")
    with pytest.raises(RepairError, match="--force"):
        write_repaired(ckpt, RepairSpec(drops=["x"]), tmp_path / "exists.pt")
