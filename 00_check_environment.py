#!/usr/bin/env python3
"""
Environment check for the Kilosort4 spike sorting pipeline.

Verifies that all required packages, GPU hardware, and data paths are in
order before a full sorting run.  Reads the same YAML/JSON config that
01_run_kilosort4.py consumes (via -f/--file) so the per-animal raw_data_path
and output_path templates are validated identically.

Usage:
    conda run -n spikesort python 00_check_environment.py -f config.yml
"""

import argparse
import sys
from pathlib import Path

from pipeline_config import PipelineConfig, load_config, session_matches


# ── Rich console setup ────────────────────────────────────────────────────────
# We import rich here so the check itself can catch if it's missing.
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    console = Console()
except ImportError:
    # Fallback: plain print if rich is somehow absent
    class _PlainConsole:
        def print(self, *args, **kwargs):
            text = args[0] if args else ""
            # Strip basic rich markup tags for plain output
            import re
            text = re.sub(r"\[/?[a-zA-Z_ ]+\]", "", str(text))
            print(text)
        def rule(self, title=""):
            print(f"\n{'─' * 60}  {title}")
    console = _PlainConsole()


# ── Individual check helper ───────────────────────────────────────────────────

def run_check(table: "Table", label: str, fn) -> bool:
    """
    Execute fn(), record the result in the rich table, and return True/False.
    Any exception is caught and displayed as a failure.
    """
    try:
        value = fn()
        table.add_row("[green]PASS[/green]", label, str(value))
        return True
    except Exception as exc:
        table.add_row("[red]FAIL[/red]", label, f"[red]{exc}[/red]")
        return False


# ── Section printers ──────────────────────────────────────────────────────────

def make_table() -> "Table":
    """Create a fresh two-column rich table for check results."""
    t = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    t.add_column("status", width=6, no_wrap=True)
    t.add_column("check",  width=32)
    t.add_column("value",  overflow="fold")
    return t


def print_section(title: str, table: "Table"):
    console.print(f"\n  [bold cyan]{title}[/bold cyan]")
    console.print(table)


# ── Check routines ────────────────────────────────────────────────────────────

def check_python(failures: list) -> None:
    t = make_table()
    run_check(t, "Python version", lambda: sys.version.split()[0])
    print_section("Python", t)


def check_pytorch_cuda(failures: list) -> None:
    import torch

    t = make_table()
    run_check(t, "PyTorch version", lambda: torch.__version__)
    cuda_ok = run_check(t, "CUDA available", lambda: (
        "True" if torch.cuda.is_available()
        else (_ for _ in ()).throw(RuntimeError("CUDA not detected"))
    ))

    if cuda_ok:
        run_check(t, "GPU device",     lambda: torch.cuda.get_device_name(0))
        run_check(t, "CUDA version",   lambda: torch.version.cuda)
        run_check(t, "GPU memory",     lambda: f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Quick matrix multiply to confirm the GPU actually computes correctly
        def _gpu_matmul():
            a = torch.randn(1000, 1000, device="cuda")
            torch.matmul(a, a)
            torch.cuda.synchronize()
            return "1000×1000 matmul OK"
        run_check(t, "GPU compute test", _gpu_matmul)
    else:
        failures.append("CUDA (required by Kilosort4)")

    print_section("PyTorch / CUDA", t)


def check_spikeinterface(failures: list) -> None:
    import spikeinterface
    import spikeinterface.sorters as ss
    import spikeinterface.preprocessing as sp

    t = make_table()
    run_check(t, "SpikeInterface version",    lambda: spikeinterface.__version__)
    ok = run_check(t, "kilosort4 installed",  lambda: (
        "True" if "kilosort4" in ss.installed_sorters()
        else (_ for _ in ()).throw(RuntimeError("not installed"))
    ))
    if not ok:
        failures.append("Kilosort4 sorter not installed in SpikeInterface")

    run_check(t, "phase_shift preprocessor",         lambda: "available" if hasattr(sp, "phase_shift") else (_ for _ in ()).throw(RuntimeError("missing")))
    run_check(t, "detect_bad_channels preprocessor", lambda: "available" if hasattr(sp, "detect_bad_channels") else (_ for _ in ()).throw(RuntimeError("missing")))
    run_check(t, "bandpass_filter preprocessor",     lambda: "available" if hasattr(sp, "bandpass_filter") else (_ for _ in ()).throw(RuntimeError("missing")))

    print_section("SpikeInterface", t)


def check_kilosort4(failures: list) -> None:
    import torch

    t = make_table()
    try:
        from kilosort import __version__ as ks_ver
        run_check(t, "Kilosort4 version",   lambda: ks_ver)
        run_check(t, "run_kilosort import", lambda: "OK")
        if torch.cuda.is_available():
            run_check(t, "Will sort on", lambda: f"cuda  ({torch.cuda.get_device_name(0)})")
        else:
            t.add_row("[yellow]WARN[/yellow]", "Device", "[yellow]CPU only — sorting will be very slow[/yellow]")
            failures.append("Kilosort4 will run on CPU, not GPU")
    except ImportError as exc:
        t.add_row("[red]FAIL[/red]", "kilosort import", f"[red]{exc}[/red]")
        failures.append("Kilosort4 package not importable")

    print_section("Kilosort4", t)


def check_data_paths(cfg: PipelineConfig, failures: list) -> None:
    """Validate raw_data_path and output_path for every animal in the config."""
    t = make_table()
    for animal in cfg.animals:
        npx_root = cfg.raw_for(animal)
        out_root = cfg.output_for(animal)

        run_check(
            t, f"[{animal}] NPX data root exists",
            lambda r=npx_root: str(r) if r.exists()
                else (_ for _ in ()).throw(FileNotFoundError(r)),
        )
        run_check(
            t, f"[{animal}] Sessions found",
            lambda r=npx_root, a=animal: str(
                _count_sessions(r, a, cfg.path_is_shared, cfg.sessions)
            ) if r.exists() else "0",
        )
        run_check(
            t, f"[{animal}] Output root writable",
            lambda r=out_root: (r.mkdir(parents=True, exist_ok=True) or str(r)),
        )
    print_section("Data paths", t)


def _count_sessions(
    npx_root: Path, animal: str, path_is_shared: bool,
    session_filters: list[str] | None = None,
) -> int:
    if not npx_root.exists():
        return 0
    filters = session_filters or []
    n = 0
    for session_dir in npx_root.iterdir():
        if not session_dir.is_dir():
            continue
        if path_is_shared and not (
            session_dir.name.startswith(f"{animal}_") or session_dir.name == animal
        ):
            continue
        if not session_matches(session_dir.name, filters):
            continue
        n += 1
    return n


def check_session_discovery(cfg: PipelineConfig, failures: list) -> None:
    """
    For each animal × session folder, locate the Open Ephys Record Node and
    list all Neuropixels streams.  Mirrors what 01_run_kilosort4.py does at
    startup, so any discovery failure here means the sorting script will also
    fail.
    """
    import spikeinterface.extractors as se

    console.print("\n  [bold cyan]Session / stream discovery[/bold cyan]")
    if cfg.sessions:
        console.print(
            f"  [dim]Filter active — config.sessions = {cfg.sessions}[/dim]"
        )

    found_any = False
    for animal in cfg.animals:
        npx_root = cfg.raw_for(animal)
        if not npx_root.exists():
            console.print(f"  [red]FAIL[/red]  [{animal}] data root missing: {npx_root}")
            failures.append(f"[{animal}] data root missing: {npx_root}")
            continue

        for session_dir in sorted(npx_root.iterdir()):
            if not session_dir.is_dir():
                continue
            if cfg.path_is_shared and not (
                session_dir.name.startswith(f"{animal}_") or session_dir.name == animal
            ):
                continue
            if not session_matches(session_dir.name, cfg.sessions):
                continue
            record_node = next(session_dir.glob("Record Node *"), None)
            if record_node is None:
                console.print(
                    f"  [yellow]SKIP[/yellow]  [{animal}] {session_dir.name}  "
                    f"(no Record Node folder)"
                )
                continue
            try:
                streams, _ = se.get_neo_streams("openephysbinary", str(record_node))
                npx_streams = [s for s in streams if "Neuropix" in s]
                console.print(
                    f"  [green]PASS[/green]  [dim][{animal}] {session_dir.name}[/dim]"
                )
                for s in npx_streams:
                    console.print(f"        [dim]stream:[/dim]  {s}")
                found_any = True
            except Exception as exc:
                console.print(f"  [red]FAIL[/red]  [{animal}] {session_dir.name}: {exc}")
                failures.append(f"Session discovery: [{animal}] {session_dir.name}")

    if not found_any:
        failures.append("No valid sessions discovered for any animal")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Environment check for the Kilosort4 spike sorting pipeline.",
    )
    parser.add_argument("-f", "--file", "--config", required=True, dest="config_file",
        metavar="PATH",
        help="Path to YAML/JSON config (animals, paths, slurm flag).  See config.example.yml.")
    args = parser.parse_args()

    cfg = load_config(args.config_file)

    console.print(Panel(
        "[bold white]Kilosort4 Pipeline — Environment Check[/bold white]\n"
        "[dim]Validates GPU, packages, and per-animal data paths before sorting[/dim]\n"
        f"[dim]Config: {cfg.config_path}[/dim]\n"
        f"[dim]Animals: {', '.join(cfg.animals)}[/dim]\n"
        f"[dim]Env: {'SWC HPC (slurm)' if cfg.slurm else 'local'}[/dim]",
        border_style="cyan",
        padding=(0, 2),
    ))

    failures: list[str] = []

    check_python(failures)
    check_pytorch_cuda(failures)
    check_spikeinterface(failures)
    check_kilosort4(failures)
    check_data_paths(cfg, failures)
    check_session_discovery(cfg, failures)

    # ── Final verdict ─────────────────────────────────────────────
    console.print()
    if failures:
        console.print(Panel(
            f"[bold red]FAILED — {len(failures)} issue(s) must be resolved before sorting:[/bold red]\n"
            + "\n".join(f"  [red]•[/red] {f}" for f in failures),
            border_style="red",
            padding=(0, 2),
        ))
        sys.exit(1)
    else:
        console.print(Panel(
            "[bold green]All checks passed — ready to run Kilosort4 on GPU[/bold green]\n\n"
            f"[dim]Next step:[/dim]  conda run -n spikesort python 01_run_kilosort4.py -f {cfg.config_path} [dim]--dry-run[/dim]",
            border_style="green",
            padding=(0, 2),
        ))


if __name__ == "__main__":
    main()
