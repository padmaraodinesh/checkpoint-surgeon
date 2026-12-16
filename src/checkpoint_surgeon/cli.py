"""Command-line interface: ``checkpoint-surgeon inspect|diff|health|resume-check|repair``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console

from checkpoint_surgeon import __version__
from checkpoint_surgeon.diff import diff_checkpoints, has_breaking_differences
from checkpoint_surgeon.findings import exit_code_for
from checkpoint_surgeon.health import HealthConfig, health_check
from checkpoint_surgeon.inspection import inspect_checkpoint
from checkpoint_surgeon.loader import CheckpointLoadError, load_checkpoint
from checkpoint_surgeon.render import (
    render_diff,
    render_health,
    render_inspect,
    render_repair,
    render_resume,
)
from checkpoint_surgeon.repair import STRIP_COMPILE, STRIP_DDP, RepairError, RepairSpec, parse_dtype, write_repaired
from checkpoint_surgeon.resume import resume_check
from checkpoint_surgeon.structure import Checkpoint, parse_checkpoint

EXIT_USAGE = 2

json_option = click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
pickle_option = click.option(
    "--allow-pickle",
    is_flag=True,
    help="If the weights_only=True load fails, fall back to full unpickling (runs code from the file).",
)
rows_option = click.option("--max-rows", default=40, show_default=True, help="Rows shown in tables.")


def to_jsonable(value: Any) -> Any:
    """Make reports strict-JSON safe (non-finite floats become strings)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def emit_json(report: dict[str, Any]) -> None:
    click.echo(json.dumps(to_jsonable(report), indent=2, allow_nan=False))


def open_checkpoint(path: str, allow_pickle: bool) -> Checkpoint:
    try:
        result = load_checkpoint(path, allow_pickle=allow_pickle)
        return parse_checkpoint(result.obj, result)
    except (CheckpointLoadError, ValueError) as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(EXIT_USAGE)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="checkpoint-surgeon")
def main() -> None:
    """Inspect, compare, health-check and repair PyTorch checkpoints.

    Exit codes: 0 = ok, 1 = problems found, 2 = could not load / bad usage.
    """


@main.command("inspect")
@click.argument("path", type=click.Path(dir_okay=False))
@json_option
@pickle_option
@rows_option
def inspect_cmd(path: str, as_json: bool, allow_pickle: bool, max_rows: int) -> None:
    """List tensors, parameter counts and the checkpoint's top-level structure."""
    report = inspect_checkpoint(open_checkpoint(path, allow_pickle))
    if as_json:
        emit_json(report)
    else:
        render_inspect(Console(), report, max_rows)


@main.command("diff")
@click.argument("a", type=click.Path(dir_okay=False))
@click.argument("b", type=click.Path(dir_okay=False))
@json_option
@pickle_option
@rows_option
def diff_cmd(a: str, b: str, as_json: bool, allow_pickle: bool, max_rows: int) -> None:
    """Compare checkpoint A to B.

    Exits 1 on missing/unexpected keys, shape or dtype changes, or NaN/Inf flips.
    """
    report = diff_checkpoints(open_checkpoint(a, allow_pickle), open_checkpoint(b, allow_pickle))
    if as_json:
        emit_json(report)
    else:
        render_diff(Console(), report, max_rows)
    sys.exit(1 if has_breaking_differences(report) else 0)


@main.command("health")
@click.argument("path", type=click.Path(dir_okay=False))
@click.option("--dead-rtol", default=1e-3, show_default=True, help="Unit is dead if its norm <= rtol * layer median.")
@click.option("--dead-atol", default=1e-8, show_default=True, help="Unit is dead if its norm <= atol.")
@click.option("--max-abs", default=1e4, show_default=True, help="Warn when any |weight| exceeds this.")
@click.option("--strict", is_flag=True, help="Exit 1 on warnings too.")
@json_option
@pickle_option
@rows_option
def health_cmd(
    path: str,
    dead_rtol: float,
    dead_atol: float,
    max_abs: float,
    strict: bool,
    as_json: bool,
    allow_pickle: bool,
    max_rows: int,
) -> None:
    """NaN/Inf, weight norms, dead units and optimizer-state sanity."""
    cfg = HealthConfig(dead_atol=dead_atol, dead_rtol=dead_rtol, max_abs=max_abs)
    report, findings = health_check(open_checkpoint(path, allow_pickle), cfg)
    if as_json:
        emit_json(report)
    else:
        render_health(Console(), report, max_rows)
    sys.exit(exit_code_for(findings, strict))


@main.command("resume-check")
@click.argument("path", type=click.Path(dir_okay=False))
@click.option("--strict", is_flag=True, help="Exit 1 on warnings too.")
@json_option
@pickle_option
def resume_cmd(path: str, strict: bool, as_json: bool, allow_pickle: bool) -> None:
    """Flag state that would make a resumed run silently diverge."""
    report, findings = resume_check(open_checkpoint(path, allow_pickle))
    if as_json:
        emit_json(report)
    else:
        render_resume(Console(), report)
    sys.exit(exit_code_for(findings, strict))


@main.command("repair")
@click.argument("path", type=click.Path(dir_okay=False))
@click.argument("out", type=click.Path(dir_okay=False))
@click.option("--rename", nargs=2, multiple=True, metavar="REGEX REPL", help="re.sub(REGEX, REPL, key); repeatable.")
@click.option("--drop", multiple=True, metavar="REGEX", help="Drop tensors whose key matches; repeatable.")
@click.option("--cast", "cast", metavar="DTYPE", help="Cast floating tensors, e.g. float16, bfloat16, float32.")
@click.option("--strip-ddp", is_flag=True, help="Strip the leading 'module.' added by DataParallel/DDP.")
@click.option("--strip-compile", is_flag=True, help="Strip '_orig_mod.' added by torch.compile.")
@click.option("--no-ema", is_flag=True, help="Leave EMA weights untouched.")
@click.option("--report", "report_path", type=click.Path(dir_okay=False), help="JSON report path [OUT.report.json].")
@click.option("--force", is_flag=True, help="Overwrite OUT if it exists.")
@json_option
@pickle_option
def repair_cmd(
    path: str,
    out: str,
    rename: tuple[tuple[str, str], ...],
    drop: tuple[str, ...],
    cast: str | None,
    strip_ddp: bool,
    strip_compile: bool,
    no_ema: bool,
    report_path: str | None,
    force: bool,
    as_json: bool,
    allow_pickle: bool,
) -> None:
    """Rename/drop/cast keys and write a new checkpoint plus a JSON report."""
    renames: list[tuple[str, str]] = []
    if strip_compile:
        renames.append(STRIP_COMPILE)
    if strip_ddp:
        renames.append(STRIP_DDP)
    renames.extend((p, r) for p, r in rename)
    ckpt = open_checkpoint(path, allow_pickle)
    try:
        spec = RepairSpec(
            renames=renames,
            drops=list(drop),
            cast=parse_dtype(cast) if cast else None,
            include_ema=not no_ema,
        )
        report = write_repaired(ckpt, spec, Path(out), report_path, force=force)
    except (RepairError, CheckpointLoadError) as exc:
        click.echo(f"error: {exc}", err=True)
        sys.exit(EXIT_USAGE)
    if as_json:
        emit_json(report)
    else:
        render_repair(Console(), report)
    sys.exit(0 if report["verify"]["ok"] else 1)


if __name__ == "__main__":
    main()
