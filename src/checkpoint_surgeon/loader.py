"""Safe checkpoint loading with an explicit, opt-in pickle fallback."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


class CheckpointLoadError(RuntimeError):
    """Raised when a checkpoint file cannot be loaded."""


@dataclass
class LoadResult:
    obj: Any
    path: Path
    weights_only: bool
    file_bytes: int
    note: str | None = None


def load_checkpoint(path: str | Path, allow_pickle: bool = False) -> LoadResult:
    """Load ``path`` on CPU with ``weights_only=True``.

    ``weights_only`` refuses arbitrary pickled objects (custom classes,
    ``argparse.Namespace`` configs, ...). If that fails and ``allow_pickle``
    is set, the file is reloaded with full unpickling, which can execute code
    from the file, so it is only done when the caller explicitly trusts it.
    """
    p = Path(path)
    if not p.exists():
        raise CheckpointLoadError(f"{p}: file not found")
    if not p.is_file():
        raise CheckpointLoadError(f"{p}: not a regular file")
    size = p.stat().st_size

    try:
        obj = torch.load(p, map_location="cpu", weights_only=True)
        return LoadResult(obj=obj, path=p, weights_only=True, file_bytes=size)
    except (pickle.UnpicklingError, RuntimeError, AttributeError, TypeError) as exc:
        safe_error = _first_line(exc)
    except (EOFError, OSError, ValueError) as exc:
        raise CheckpointLoadError(f"{p}: not a readable torch checkpoint ({_first_line(exc)})") from exc

    if not allow_pickle:
        raise CheckpointLoadError(
            f"{p}: weights_only=True load failed ({safe_error}). The file contains "
            "pickled Python objects. Re-run with --allow-pickle only if you trust its source."
        )
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - report any unpickling failure uniformly
        raise CheckpointLoadError(f"{p}: full unpickling also failed ({_first_line(exc)})") from exc
    return LoadResult(
        obj=obj,
        path=p,
        weights_only=False,
        file_bytes=size,
        note=f"loaded with weights_only=False after safe load failed: {safe_error}",
    )


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0][:200]
