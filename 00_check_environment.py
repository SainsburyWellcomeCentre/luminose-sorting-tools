#!/usr/bin/env python3
"""
Pre-flight check: packages, GPUs, data paths, session discovery, disk space.

    python 00_check_environment.py -f /path/to/sorting_config.yml

Exit code 1 if anything required is missing; warnings do not fail.
"""

import argparse
import sys
import uuid
from importlib import metadata
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import pipeline_config as pc
from pipeline_config import GIB, PipelineConfig, fmt_gib, load_config

console = Console()


class Section:
    """Rows of PASS / WARN / FAIL; FAILs are collected into `failures`."""

    def __init__(self, title: str, failures: list[str]):
        self.title, self.failures = title, failures
        self.t = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
        self.t.add_column("status", width=6, no_wrap=True)
        self.t.add_column("check", width=34)
        self.t.add_column("value", overflow="fold")

    def ok(self, label, value=""):
        self.t.add_row("[green]PASS[/green]", label, str(value))

    def warn(self, label, value):
        self.t.add_row("[yellow]WARN[/yellow]", label, f"[yellow]{value}[/yellow]")

    def fail(self, label, value):
        self.t.add_row("[red]FAIL[/red]", label, f"[red]{value}[/red]")
        self.failures.append(f"{label}: {value}")

    def check(self, label, fn) -> bool:
        try:
            self.ok(label, fn())
            return True
        except Exception as exc:
            self.fail(label, exc)
            return False

    def show(self):
        console.print(f"\n  [bold cyan]{self.title}[/bold cyan]")
        console.print(self.t)


def _pinned_versions() -> dict[str, str]:
    """`name==version` pins from pyproject.toml."""
    import tomllib  # py3.11+
    text = (pc.REPO_DIR / "pyproject.toml").read_bytes()
    deps = tomllib.loads(text.decode())["project"]["dependencies"]
    pins = {}
    for d in deps:
        if "==" in d:
            name, ver = d.split("==", 1)
            pins[name.split("[")[0].strip()] = ver.split(";")[0].strip()
    return pins


def check_packages(failures: list[str]) -> None:
    s = Section("Python packages", failures)
    s.ok("Python", sys.version.split()[0])
    try:
        pins = _pinned_versions()
    except Exception as exc:
        pins = {}
        s.warn("pyproject.toml pins", f"could not read ({exc})")
    for name in ("spikeinterface", "kilosort", "neo", "torch", "numpy", "rich", "pyyaml", "six"):
        try:
            ver = metadata.version(name)
        except metadata.PackageNotFoundError:
            s.fail(name, "not installed")
            continue
        want = pins.get(name)
        if want and ver != want:
            s.fail(name, f"{ver} installed, pyproject.toml pins {want} (re-run uv sync --locked)")
        else:
            s.ok(name, ver + (" (pinned)" if want else ""))
    try:
        import spikeinterface.sorters as ss
        if "kilosort4" in ss.installed_sorters():
            s.ok("SpikeInterface sees kilosort4", "yes")
        else:
            s.fail("SpikeInterface sees kilosort4", "no")
    except Exception as exc:
        s.fail("spikeinterface.sorters import", exc)
    s.show()


def check_gpus(cfg: PipelineConfig, failures: list[str]) -> None:
    s = Section("GPUs", failures)
    try:
        import torch
    except Exception as exc:
        s.fail("torch import", exc)
        s.show()
        return
    if not torch.cuda.is_available():
        s.fail("CUDA available", f"no (torch {torch.__version__}, built for CUDA {torch.version.cuda})")
        s.show()
        return
    s.ok("CUDA", f"torch {torch.__version__}, CUDA {torch.version.cuda}")
    devices = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device=i)
        name = torch.cuda.get_device_properties(i).name
        devices.append({"index": i, "free_gib": free / GIB, "total_gib": total / GIB})
        label = f"GPU {i}: {name}"
        val = f"{free / GIB:.1f}/{total / GIB:.1f} GiB free"
        if free / GIB >= cfg.vram_per_sort_gib:
            s.ok(label, val)
        elif free / GIB >= cfg.min_gpu_gib:
            s.warn(label, f"{val} — below vram_per_sort_gib {cfg.vram_per_sort_gib:g}: one shank at a time")
        else:
            s.warn(label, f"{val} — below min_gpu_gib {cfg.min_gpu_gib:g}: not used")
    cpus, ram = pc.available_cpus(), pc.available_ram_gib()
    s.ok("CPUs / RAM", f"{cpus} CPU(s), " + (f"{ram:.0f} GiB RAM available" if ram is not None else "RAM unknown"))
    try:
        plan = pc.plan_capacity(devices, cpus, ram, cfg)
    except pc.CapacityError as exc:
        s.fail("Shanks at a time", exc)
    else:
        (s.warn if plan.warnings else s.ok)("Shanks at a time", f"{plan.total} — {plan.note}")
        for w in plan.warnings:
            s.warn("", w)

    def _matmul():
        a = torch.randn(1000, 1000, device="cuda")
        torch.matmul(a, a)
        torch.cuda.synchronize()
        return "1000×1000 matmul OK"
    s.check("GPU compute", _matmul)
    s.show()


def _probe_write(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    probe = root / f".write_test_{uuid.uuid4().hex}"
    probe.write_text("ok")
    probe.unlink()
    return str(root)


def check_config(cfg: PipelineConfig, failures: list[str]) -> None:
    s = Section("Config and paths", failures)
    s.ok("Run config", cfg.config_path)
    s.check("Sorting params", lambda: ", ".join(
        str(p) for p in pc.load_sorting_params(cfg, None, pc.si_kilosort4_keys()).sources))
    for animal in cfg.animals:
        raw, out = cfg.raw_for(animal), cfg.output_for(animal)
        if raw.is_dir():
            s.ok(f"[{animal}] raw data root", raw)
        else:
            s.fail(f"[{animal}] raw data root", f"missing: {raw}")
        s.check(f"[{animal}] output root writable", lambda o=out: _probe_write(o))
    s.show()


def check_sessions(cfg: PipelineConfig, failures: list[str]) -> list[dict]:
    console.print("\n  [bold cyan]Session discovery[/bold cyan]")
    if cfg.sessions:
        console.print(f"  [dim]Filter: {cfg.sessions}[/dim]")
    jobs = []
    for animal in cfg.animals:
        found = pc.discover_jobs(cfg, animal, cfg.sessions)
        for j in found:
            console.print(f"  [green]PASS[/green]  [{animal}] {j['session_name']}  [dim]{j['stream_name']}[/dim]")
        jobs.extend(found)
    if not jobs:
        failures.append("No sortable sessions discovered (see stderr for skipped folders)")
        console.print("  [red]FAIL[/red]  no sortable sessions")
    return jobs


def check_disk(cfg: PipelineConfig, jobs: list[dict], failures: list[str]) -> None:
    s = Section("Disk space (pending shanks, bad channels not subtracted)", failures)
    try:
        est = pc.estimate_jobs(cfg, jobs, cfg.output_for, overwrite=False)
    except Exception as exc:
        s.warn("Estimate", f"failed: {exc}")
        s.show()
        return
    for path, need, free in pc.disk_by_filesystem(est):
        msg = f"needs ~{fmt_gib(need)}, {fmt_gib(free)} free"
        (s.ok if need <= free else s.warn)(str(path), msg)
    s.show()


def main() -> None:
    ap = argparse.ArgumentParser(description="Environment check for the Kilosort4 pipeline.")
    ap.add_argument("-f", "--file", "--config", required=True, dest="config_file", metavar="PATH",
                    help="Run config (YAML/JSON). See config.example.yml.")
    args = ap.parse_args()
    cfg = load_config(args.config_file)

    console.print(Panel(
        "[bold white]Kilosort4 Pipeline — Environment Check[/bold white]\n"
        f"[dim]Config: {cfg.config_path}  ·  animals: {', '.join(cfg.animals)}  ·  "
        f"env: {'SLURM' if pc.running_under_slurm() else 'workstation'}[/dim]",
        border_style="cyan", padding=(0, 2)))

    failures: list[str] = []
    check_packages(failures)
    check_gpus(cfg, failures)
    check_config(cfg, failures)
    jobs = check_sessions(cfg, failures)
    if jobs:
        check_disk(cfg, jobs, failures)

    console.print()
    if failures:
        console.print(Panel(
            f"[bold red]FAILED — {len(failures)} issue(s):[/bold red]\n"
            + "\n".join(f"  [red]•[/red] {f}" for f in failures),
            border_style="red", padding=(0, 2)))
        sys.exit(1)
    console.print(Panel(
        "[bold green]All checks passed.[/bold green]\n"
        f"[dim]Next:[/dim] python 01_run_kilosort4.py -f {cfg.config_path} --dry-run",
        border_style="green", padding=(0, 2)))


if __name__ == "__main__":
    main()
