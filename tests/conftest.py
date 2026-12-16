from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from checkpoint_surgeon.loader import load_checkpoint  # noqa: E402
from checkpoint_surgeon.structure import Checkpoint, parse_checkpoint  # noqa: E402


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        return self.fc(h.mean(dim=(2, 3)))


def train_mlp(steps: int = 5, scheduler: bool = True, seed: int = 0):
    torch.manual_seed(seed)
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5) if scheduler else None
    x, y = torch.randn(32, 6), torch.randint(0, 3, (32,))
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
    return model, opt, sched


def full_checkpoint(steps: int = 5) -> dict:
    model, opt, sched = train_mlp(steps)
    return {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "ema": {k: v.clone() for k, v in model.state_dict().items()},
        "epoch": steps,
        "global_step": steps,
        "rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "config": {"optim": {"lr": 1e-2}, "ema": {"decay": 0.999}},
    }


def save_and_parse(obj, path: Path) -> Checkpoint:
    torch.save(obj, path)
    result = load_checkpoint(path)
    return parse_checkpoint(result.obj, result)


@pytest.fixture
def full_ckpt() -> dict:
    return full_checkpoint()


@pytest.fixture
def save(tmp_path):
    def _save(obj, name: str = "ckpt.pt") -> Path:
        path = tmp_path / name
        torch.save(obj, path)
        return path

    return _save
