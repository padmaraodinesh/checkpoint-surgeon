"""Train a tiny CNN for 3 of 10 planned epochs and save a healthy and a broken checkpoint.

The broken checkpoint reproduces common real-world faults:
  * keys saved from a DDP-wrapped model ("module." prefix)
  * a NaN that crept into a conv weight
  * two conv filters collapsed to zero (dead units)
  * a corrupted Adam second moment (negative values)
  * scheduler, RNG and EMA state forgotten, although the config enables EMA
  * a stale step counter that disagrees with the optimizer

Usage: python examples/make_demo_checkpoints.py [OUT_DIR]
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import torch
from torch import nn

SEED = 0
STEPS_PER_EPOCH = 10
EPOCHS_DONE = 3
TOTAL_EPOCHS = 10
CONFIG = {"lr": 3e-3, "weight_decay": 0.01, "ema_decay": 0.99, "epochs": TOTAL_EPOCHS, "batch_size": 16}


class TinyCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def train() -> dict:
    torch.manual_seed(SEED)
    random.seed(SEED)
    model = TinyCNN()
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TOTAL_EPOCHS * STEPS_PER_EPOCH)
    x = torch.randn(STEPS_PER_EPOCH * CONFIG["batch_size"], 1, 12, 12)
    y = torch.randint(0, 4, (x.shape[0],))

    step = 0
    for _epoch in range(EPOCHS_DONE):
        perm = torch.randperm(x.shape[0])
        for i in range(STEPS_PER_EPOCH):
            idx = perm[i * CONFIG["batch_size"] : (i + 1) * CONFIG["batch_size"]]
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            with torch.no_grad():
                for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.is_floating_point():
                        pe.mul_(CONFIG["ema_decay"]).add_(pm, alpha=1 - CONFIG["ema_decay"])
                    else:
                        pe.copy_(pm)

    return {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "ema": ema.state_dict(),
        "epoch": EPOCHS_DONE,
        "global_step": step,
        "rng_state": {"torch": torch.get_rng_state(), "python": random.getstate()},
        "config": dict(CONFIG),
    }


def break_checkpoint(healthy: dict) -> dict:
    model = {f"module.{k}": v.clone() for k, v in healthy["model"].items()}
    model["module.features.0.weight"][3, 0, 1, 1] = float("nan")
    model["module.features.4.weight"][[2, 9]] = 0.0

    optimizer = copy.deepcopy(healthy["optimizer"])
    optimizer["state"][4]["exp_avg_sq"][0, 0, 0, 0] = -1e-3

    return {
        "model": model,
        "optimizer": optimizer,
        "epoch": healthy["epoch"],
        "global_step": healthy["global_step"] - STEPS_PER_EPOCH,
        "config": dict(CONFIG),
    }


def main(out_dir: str = "demo_ckpts") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    healthy = train()
    torch.save(healthy, out / "healthy.pt")
    torch.save(break_checkpoint(healthy), out / "broken.pt")
    print(f"wrote {out / 'healthy.pt'} and {out / 'broken.pt'}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
