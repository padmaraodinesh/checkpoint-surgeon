"""Human-readable rendering of reports with rich."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.table import Table

SEVERITY_STYLE = {"error": "bold red", "warning": "yellow", "info": "cyan"}


def human_bytes(n: int | None) -> str:
    if n is None:
        return "-"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def fmt_float(x: float | None, spec: str = ".3g") -> str:
    return "-" if x is None else format(x, spec)


def render_inspect(console: Console, report: dict[str, Any], max_rows: int) -> None:
    console.print(f"[bold]{report['path']}[/]  ({human_bytes(report['file_bytes'])})")
    load = "weights_only=True" if report["loaded_with_weights_only"] else "[yellow]weights_only=False[/]"
    console.print(f"structure: [bold]{report['structure']}[/]   loaded with {load}")
    if report["top_level_keys"]:
        t = Table(title="top-level keys", title_justify="left")
        t.add_column("key")
        t.add_column("value")
        for k, v in report["top_level_keys"].items():
            t.add_row(k, v)
        console.print(t)
    parts = report["parts"]
    found = {k: v for k, v in parts.items() if v}
    missing = [k for k, v in parts.items() if not v]
    console.print("detected: " + ", ".join(f"{k}={v}" for k, v in found.items()))
    if missing:
        console.print("[dim]absent: " + ", ".join(missing) + "[/]")

    t = Table(title=f"model tensors ({report['num_tensors']})", title_justify="left")
    for col in ("name", "shape", "dtype"):
        t.add_column(col)
    t.add_column("numel", justify="right")
    for row in report["tensors"][:max_rows]:
        t.add_row(row["name"], str(tuple(row["shape"])), row["dtype"], f"{row['numel']:,}")
    console.print(t)
    hidden = report["num_tensors"] - max_rows
    if hidden > 0:
        console.print(f"[dim]... {hidden} more tensors (use --max-rows or --json)[/]")
    dtypes = ", ".join(f"{k}: {v:,}" for k, v in report["dtypes"].items())
    console.print(
        f"total params: [bold]{report['total_params']:,}[/]  ({dtypes})  "
        f"tensor bytes: {human_bytes(report['tensor_bytes'])}"
    )
    if "optimizer" in report:
        o = report["optimizer"]
        console.print(
            f"optimizer: {o['num_param_groups']} group(s), {o['num_params']} params, "
            f"lr=[{', '.join(fmt_float(lr, '.4g') for lr in o['lrs'])}], "
            f"state={o['state_names']}, step={o['step_max']}"
        )
    if "scheduler" in report:
        s = report["scheduler"]
        last_lr = s["last_lr"]
        lr_text = "[" + ", ".join(fmt_float(float(x), ".4g") for x in last_lr) + "]" if last_lr else "-"
        console.print(f"scheduler: last_epoch={s['last_epoch']}, last_lr={lr_text}")
    if "ema" in report:
        console.print(f"ema: {report['ema']['num_tensors']} tensors, {report['ema']['total_params']:,} params")
    if report["epoch"] is not None or report["step"] is not None:
        console.print(f"epoch={report['epoch']} step={report['step']}")


def render_diff(console: Console, report: dict[str, Any], max_rows: int) -> None:
    m = report["model"]
    console.print(f"[bold]A[/] {report['a']}  ({report['structure']['a']})")
    console.print(f"[bold]B[/] {report['b']}  ({report['structure']['b']})")
    console.print(
        f"model tensors: A={m['num_a']} B={m['num_b']}  compared={m['num_compared']} "
        f"identical={m['num_identical']}"
    )
    _print_list(console, "missing in B", m["missing_in_b"], "red", max_rows)
    _print_list(console, "unexpected in B", m["unexpected_in_b"], "red", max_rows)
    if m["prefix_hint"]:
        console.print(f"[cyan]hint:[/] {m['prefix_hint']} (fix with `checkpoint-surgeon repair`)")
        if m["aligned_by_prefix"]:
            console.print("[cyan]values below are compared through that prefix mapping[/]")
    for s in m["shape_mismatches"][:max_rows]:
        console.print(f"[red]shape mismatch[/] {s['key']}: {tuple(s['a'])} -> {tuple(s['b'])}")
    dtype_groups: dict[tuple[str, str], list[str]] = {}
    for d in m["dtype_changes"]:
        dtype_groups.setdefault((d["a"], d["b"]), []).append(d["key"])
    for (da, db), keys in dtype_groups.items():
        _print_list(console, f"dtype {da} -> {db}", keys, "yellow", min(max_rows, 3))

    changed = [c for c in m["changes"] if not c["identical"]]
    if changed:
        t = Table(title=f"largest changes ({len(changed)} tensors differ)", title_justify="left")
        t.add_column("tensor")
        t.add_column("max |a-b|", justify="right")
        t.add_column("rel change", justify="right")
        t.add_column("NaN/Inf flips", justify="right")
        for c in changed[:max_rows]:
            flips = c["nonfinite_mismatches"]
            t.add_row(
                c["key"],
                fmt_float(c["max_abs_diff"]),
                fmt_float(c["rel_change"]),
                f"[red]{flips}[/]" if flips else "0",
            )
        console.print(t)

    o = report["optimizer"]
    if o["present_a"] and o["present_b"]:
        lr = ", ".join(f"g{c['group']}: {c['a']} -> {c['b']}" for c in o["lr_changes"]) or "unchanged"
        console.print(
            f"optimizer: step {o['step']['a']} -> {o['step']['b']}, lr {lr}, "
            f"params {o['num_params']['a']} -> {o['num_params']['b']}"
        )
    else:
        console.print(f"optimizer: present A={o['present_a']} B={o['present_b']}")
    s = report["scheduler"]
    console.print(
        f"scheduler: present A={s['present_a']} B={s['present_b']}, "
        f"last_epoch {s['last_epoch_a']} -> {s['last_epoch_b']}"
    )
    e = report["ema"]
    console.print(f"ema: present A={e['present_a']} B={e['present_b']}")
    console.print(
        f"epoch {report['epoch']['a']} -> {report['epoch']['b']}, step {report['step']['a']} -> {report['step']['b']}"
    )


def render_findings(console: Console, findings: list[dict[str, Any]]) -> None:
    if not findings:
        console.print("[green]no problems found[/]")
        return
    t = Table(show_lines=False)
    t.add_column("severity")
    t.add_column("code", no_wrap=True)
    t.add_column("where", overflow="fold")
    t.add_column("message", overflow="fold")
    for f in findings:
        style = SEVERITY_STYLE[f["severity"]]
        t.add_row(f"[{style}]{f['severity']}[/]", f["code"], f["key"] or "", f["message"])
    console.print(t)


def render_health(console: Console, report: dict[str, Any], max_rows: int) -> None:
    console.print(f"[bold]{report['path']}[/]  {report['num_tensors']} tensors")
    t = Table(title="per-layer stats", title_justify="left")
    t.add_column("tensor")
    for col in ("norm", "max |w|", "std", "nan", "inf", "dead/units"):
        t.add_column(col, justify="right")
    for s in report["layers"][:max_rows]:
        dead = f"{s['dead_units']}/{s['units']}" if "units" in s else ""
        t.add_row(
            s["name"],
            fmt_float(s.get("norm")),
            fmt_float(s.get("max_abs")),
            fmt_float(s.get("std")),
            str(s["nan"]),
            str(s["inf"]),
            dead,
        )
    console.print(t)
    o = report["optimizer"]
    if o["present"]:
        console.print(
            f"optimizer: {o['num_params']} params, step {o['step_min']}..{o['step_max']}, "
            f"negative 2nd-moment tensors={o['negative_second_moment_tensors']}, "
            f"non-finite state tensors={o['nonfinite_state_tensors']}"
        )
    render_findings(console, report["findings"])


def render_resume(console: Console, report: dict[str, Any]) -> None:
    verdict = "[green]RESUMABLE[/]" if report["resumable"] else "[bold red]WILL NOT RESUME CORRECTLY[/]"
    console.print(f"[bold]{report['path']}[/]  ({report['structure']})  {verdict}")
    for p in report["passed"]:
        console.print(f"  [green]ok[/]  {p}")
    render_findings(console, report["findings"])


def render_repair(console: Console, report: dict[str, Any]) -> None:
    for part, stats in report["parts"].items():
        console.print(
            f"{part}: renamed {len(stats['renamed'])}, dropped {len(stats['dropped'])}, "
            f"cast {stats['cast_count']}, tensor bytes "
            f"{human_bytes(stats['tensor_bytes_before'])} -> {human_bytes(stats['tensor_bytes_after'])}"
        )
        for r in stats["renamed"][:5]:
            console.print(f"  [dim]{r['from']} -> {r['to']}[/]")
        if len(stats["renamed"]) > 5:
            console.print(f"  [dim]... {len(stats['renamed']) - 5} more renames[/]")
        for d in stats["dropped"][:5]:
            console.print(f"  [dim]dropped {d}[/]")
    for w in report["warnings"]:
        console.print(f"[yellow]warning:[/] {w}")
    v = report["verify"]
    status = "[green]ok[/]" if v["ok"] else "[bold red]FAILED[/]"
    console.print(f"wrote {report['output']} ({human_bytes(report['file_bytes']['after'])}); reload check {status}")
    console.print(f"report: {report['report_path']}")


def _print_list(console: Console, label: str, items: list[str], style: str, max_rows: int) -> None:
    if not items:
        return
    shown = ", ".join(items[:max_rows])
    more = f" (+{len(items) - max_rows} more)" if len(items) > max_rows else ""
    console.print(f"[{style}]{label} ({len(items)}):[/] {shown}{more}")
