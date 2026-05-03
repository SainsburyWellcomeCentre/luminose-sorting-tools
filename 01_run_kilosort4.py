#!/usr/bin/env python3
"""
Kilosort4 spike sorting pipeline for LUMS0013 Neuropixels 2.0 (4-shank) data.

Preprocessing applied before Kilosort4:
  1. phase_shift — corrects NP2.0 TDM channel timing offsets (~1 sample / channel)
  2. detect_bad_channels — run per shank (4 × 96 ch) to avoid cross-shank false positives;
     coherence+psd flags 2–15% bad per shank when applied within each shank

Kilosort4 handles internally: high-pass filter, CAR, whitening, drift correction.

Output layout:
  {OUTPUT_ROOT}/
    {session}/{stream_folder}/
      shank{n}/
        bad_channels.json
        kilosort4/
          sorter_output/     ← Phy-compatible output (spike_times.npy, params.py, …)
      preprocessing_report.json
    logs/
      run_kilosort4_{timestamp}.log

Usage:
  conda run -n spikesort python 01_run_kilosort4.py --dry-run    # validate only
  conda run -n spikesort python 01_run_kilosort4.py              # sort all sessions
  conda run -n spikesort python 01_run_kilosort4.py --overwrite  # re-sort existing
  conda run -n spikesort python 01_run_kilosort4.py --session SESSION_NAME

Important:
  Run only ONE instance of this script at a time.  Two concurrent instances
  competing for the same GPU will cause CUDA OOM during Kilosort4's clustering
  phase.  A per-session file lock (.sort.lock) detects and blocks duplicates.
"""

import gc
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import spikeinterface.core as si
import spikeinterface.extractors as se
import spikeinterface.preprocessing as sp
import spikeinterface.sorters as ss

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


# ── Fixed paths ────────────────────────────────────────────────────────────────
NPX_DATA_ROOT = Path("/mnt/ssd2tb/LUMS0013/luminose_hf_NPX")
OUTPUT_ROOT   = Path("/mnt/ssd2tb/LUMS0013/luminose_hf_kilosort")
LOGS_DIR      = OUTPUT_ROOT / "logs"

# SpikeInterface I/O parallelism.  Kept moderate: each persistent loky worker
# process can hold a CUDA context (~300–800 MiB) that stays alive between tasks.
# The sort step itself switches to n_jobs=1 (see sort_shank) to guarantee the
# full 10 GiB VRAM is available for Kilosort4's clustering phase.
_N_IO_JOBS = min(8, os.cpu_count() or 4)

KS4_PARAMS = {
    "torch_device":    "cuda",
    "nblocks":         5,      # non-rigid drift (5 depth segments; 1=rigid, 0=none)
    "do_CAR":          True,
    "Th_universal":    9,
    "Th_learned":      8,
    "batch_size":      60000,  # samples / GPU batch (~2 s at 30 kHz); halved on OOM retry
    "clear_cache":     True,   # flush GPU cache between batches to limit fragmentation
    "save_extra_vars": False,
    "use_binary_file": True,
    "delete_recording_dat": True,
    "skip_kilosort_preprocessing": False,
}


console = Console()


# ── Logging ────────────────────────────────────────────────────────────────────

def setup_file_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ks4_pipeline")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter(
        fmt="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(fh)
    return logger


def clog(console_msg: str, log: logging.Logger, file_msg: str = None, level: str = "info") -> None:
    """Print to terminal (rich markup) and write plain text to log file."""
    getattr(log, level)(file_msg if file_msg is not None else console_msg)
    console.print(console_msg)


# ── GPU helpers ────────────────────────────────────────────────────────────────

def _clear_gpu() -> None:
    """Collect Python garbage and flush CUDA cache before or between sorts."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ── Session / stream discovery ─────────────────────────────────────────────────

def discover_sessions(session_filter: str | None = None) -> list[dict]:
    """
    Walk NPX_DATA_ROOT, return one dict per Neuropixels stream.
    Discovers the PXI slot name dynamically (it differs between sessions).
    """
    jobs = []
    for session_dir in sorted(NPX_DATA_ROOT.iterdir()):
        if not session_dir.is_dir():
            continue
        if session_filter and session_dir.name != session_filter:
            continue

        record_node = next(session_dir.glob("Record Node *"), None)
        if record_node is None:
            continue

        try:
            streams, _ = se.get_neo_streams("openephysbinary", str(record_node))
        except Exception:
            continue

        for stream_name in streams:
            if "Neuropix" not in stream_name:
                continue
            stream_folder = stream_name.split("#")[1]
            jobs.append({
                "session_name":    session_dir.name,
                "record_node_dir": str(record_node),
                "stream_name":     stream_name,
                "stream_folder":   stream_folder,
            })
    return jobs


# ── Bad channel detection ──────────────────────────────────────────────────────

def detect_bad_channels_per_shank(rec_ps: si.BaseRecording, log: logging.Logger) -> dict[str, dict]:
    """
    Detect bad channels within each shank's 96 channels independently.
    Uses a bandpass-filtered copy for detection only; the phase-shifted
    unfiltered recording (rec_ps) is passed to Kilosort4 so it can apply
    its own filtering pipeline.

    Returns a dict keyed by shank_id with n_total, n_bad, method, channels.
    """
    rec_hpf = sp.bandpass_filter(rec_ps, freq_min=300, freq_max=9000)
    result = {}
    for shank_id, shank_rec in rec_hpf.split_by("group").items():
        ch_ids  = shank_rec.get_channel_ids()
        n_total = len(ch_ids)

        bad_ids, all_labels = sp.detect_bad_channels(
            shank_rec, method="coherence+psd", seed=42,
        )

        label_by_id = dict(zip(ch_ids, all_labels))
        bad_ch_map  = {str(ch): str(label_by_id[ch]) for ch in bad_ids}
        result[str(shank_id)] = {
            "n_total":  n_total,
            "n_bad":    len(bad_ids),
            "method":   "coherence+psd",
            "channels": bad_ch_map,
        }

        n_bad = len(bad_ids)
        ids_str = ", ".join(str(x) for x in bad_ids[:6])
        if n_bad > 6:
            ids_str += f"  [dim](+{n_bad - 6} more)[/dim]"
        bar_filled = round(n_bad / n_total * 20)
        bar = "[red]" + "■" * bar_filled + "[/red]" + "[dim]" + "□" * (20 - bar_filled) + "[/dim]"
        pct = f"{n_bad / n_total * 100:.0f}%"
        clog(
            f"      Shank [bold]{shank_id}[/bold]  [{bar}] {n_bad:2d}/{n_total} ({pct:>3s}) bad"
            + (f"  ···  [dim]{ids_str}[/dim]" if n_bad > 0 else "  ···  [green]all good[/green]"),
            log,
            file_msg=f"    Shank {shank_id}: {n_bad}/{n_total} bad channels"
            + (f" — {', '.join(str(x) for x in bad_ids)}" if n_bad > 0 else " — none"),
        )
    return result


# ── Sorting helpers ────────────────────────────────────────────────────────────

def _is_oom_error(exc: BaseException | None) -> bool:
    """Walk the exception chain; return True if any link is a CUDA OOM error."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
        if "out of memory" in str(exc).lower():
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _run_sorter(rec: si.BaseRecording, ks_out: Path, params: dict) -> int:
    """Run Kilosort4 in the local process; return unit count on success."""
    sorting = ss.run_sorter(
        "kilosort4",
        rec,
        folder=str(ks_out),
        remove_existing_folder=True,
        verbose=True,
        **params,
    )
    return len(sorting.get_unit_ids())


def _sort_complete(ks_out: Path) -> bool:
    """True if a previous sort finished successfully.

    SpikeInterface ≥0.101 writes Phy files into sorter_output/; older versions
    wrote them directly into the output folder.  Check both locations.
    """
    return (
        (ks_out / "sorter_output" / "spike_times.npy").exists()
        or (ks_out / "spike_times.npy").exists()
    )


# ── Per-shank sorting ──────────────────────────────────────────────────────────

def sort_shank(
    shank_id: str,
    shank_rec: si.BaseRecording,
    bad_info: dict,
    output_dir: Path,
    session_name: str,
    dry_run: bool,
    overwrite: bool,
    log: logging.Logger,
) -> dict:
    """
    Sort one shank with Kilosort4:
      1. Skip if output exists (--overwrite to force).
      2. Drop bad channels; abort if fewer than 10 good channels remain.
      3. Write bad_channels.json.
      4. Clear GPU memory, log available VRAM, then run Kilosort4.
         On CUDA OOM, retry with batch_size halved.
    """
    ks_out   = output_dir / "kilosort4"
    bad_json = output_dir / "bad_channels.json"
    n_bad    = bad_info["n_bad"]
    n_total  = bad_info["n_total"]
    n_good   = n_total - n_bad

    summary = {
        "session_name": session_name,
        "shank":        shank_id,
        "n_total_ch":   n_total,
        "n_bad_ch":     n_bad,
        "n_good_ch":    n_good,
        "status":       None,
        "n_units":      None,
        "ks4_output":   str(ks_out),
    }

    if _sort_complete(ks_out) and not overwrite:
        clog(
            f"      [yellow]SKIP[/yellow] Shank {shank_id} — output exists (use --overwrite to redo)",
            log, file_msg=f"    Shank {shank_id}: skipped — output already exists",
        )
        summary["status"] = "skipped_existing"
        return summary

    bad_ids_set = set(bad_info["channels"].keys())
    good_ch_ids = [ch for ch in shank_rec.get_channel_ids() if str(ch) not in bad_ids_set]

    if len(good_ch_ids) < 10:
        clog(
            f"      [red]SKIP[/red] Shank {shank_id} — only {len(good_ch_ids)} good channels",
            log, file_msg=f"    Shank {shank_id}: skipped — too few good channels ({len(good_ch_ids)})",
            level="warning",
        )
        summary["status"] = "skipped_too_few_channels"
        output_dir.mkdir(parents=True, exist_ok=True)
        bad_json.write_text(json.dumps(bad_info, indent=2))
        return summary

    output_dir.mkdir(parents=True, exist_ok=True)
    bad_json.write_text(json.dumps(bad_info, indent=2))

    if dry_run:
        clog(
            f"      [dim]Shank {shank_id}  →  {n_good}/{n_total} channels  [DRY RUN][/dim]",
            log, file_msg=f"    Shank {shank_id}: {n_good}/{n_total} channels ready — dry-run",
        )
        summary["status"] = "dry_run"
        return summary

    shank_clean = shank_rec.select_channels(good_ch_ids) if n_bad > 0 else shank_rec

    # Drop to single-threaded I/O before sorting.  With n_jobs > 1, persistent
    # loky workers can hold CUDA contexts that fragment VRAM and trigger OOM
    # during Kilosort4's clustering phase.
    _clear_gpu()
    si.set_global_job_kwargs(n_jobs=1, chunk_duration="1s", progress_bar=True)
    free_vram, total_vram = torch.cuda.mem_get_info()

    if free_vram < 7e9:
        clog(
            f"      [yellow]WARN[/yellow] Shank {shank_id}  →  only {free_vram/1e9:.1f} GiB VRAM free — "
            f"another process may be using the GPU",
            log, file_msg=f"    Shank {shank_id}: WARNING — only {free_vram/1e9:.1f} GiB free before sort",
            level="warning",
        )

    clog(
        f"      [cyan]RUN[/cyan]  Shank {shank_id}  →  {n_good} channels  "
        f"[dim](VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free)[/dim]",
        log, file_msg=f"    Shank {shank_id}: starting Kilosort4 on {n_good} channels "
        f"(VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free)",
    )

    try:
        n_units = _run_sorter(shank_clean, ks_out, KS4_PARAMS)
        clog(
            f"      [green]DONE[/green] Shank {shank_id}  →  [bold]{n_units} units[/bold]",
            log, file_msg=f"    Shank {shank_id}: completed — {n_units} units",
        )
        summary["status"] = "completed"
        summary["n_units"] = n_units

    except Exception as exc:
        if _is_oom_error(exc):
            clog(
                f"      [yellow]OOM[/yellow]  Shank {shank_id}  →  retrying with batch_size=30000 …",
                log, file_msg=f"    Shank {shank_id}: CUDA OOM — retrying with batch_size=30000",
                level="warning",
            )
            _clear_gpu()
            try:
                n_units = _run_sorter(shank_clean, ks_out, {**KS4_PARAMS, "batch_size": 30000})
                clog(
                    f"      [green]DONE[/green] Shank {shank_id}  →  [bold]{n_units} units[/bold]  [dim](retry)[/dim]",
                    log, file_msg=f"    Shank {shank_id}: completed on retry — {n_units} units",
                )
                summary["status"] = "completed"
                summary["n_units"] = n_units
            except Exception as exc2:
                clog(
                    f"      [red]FAIL[/red] Shank {shank_id}  →  {exc2}",
                    log, file_msg=f"    Shank {shank_id}: FAILED on retry — {exc2}",
                    level="error",
                )
                log.exception("Full traceback:")
                summary["status"] = "failed"
                summary["error"]  = str(exc2)
        else:
            clog(
                f"      [red]FAIL[/red] Shank {shank_id}  →  {exc}",
                log, file_msg=f"    Shank {shank_id}: FAILED — {exc}",
                level="error",
            )
            log.exception("Full traceback:")
            summary["status"] = "failed"
            summary["error"]  = str(exc)

    # Restore parallel I/O for the next shank's preprocessing steps
    _clear_gpu()
    si.set_global_job_kwargs(n_jobs=_N_IO_JOBS, chunk_duration="1s", progress_bar=True)
    return summary


# ── Per-session pipeline ───────────────────────────────────────────────────────

def run_session(
    job: dict,
    dry_run: bool,
    overwrite: bool,
    log: logging.Logger,
) -> list[dict]:
    """
    Full pipeline for one recording session:
      1. Load the Open Ephys binary recording.
      2. Apply phase_shift correction.
      3. Detect bad channels per shank.
      4. Sort each shank with Kilosort4.
      5. Write preprocessing_report.json.

    A session-level file lock (.sort.lock) prevents two script instances from
    sorting the same session concurrently.  Concurrent sorts compete for GPU
    VRAM and cause OOM during Kilosort4's clustering phase.
    """
    session_name  = job["session_name"]
    record_node   = job["record_node_dir"]
    stream_name   = job["stream_name"]
    stream_folder = job["stream_folder"]

    session_out = OUTPUT_ROOT / session_name / stream_folder
    session_out.mkdir(parents=True, exist_ok=True)

    # ── Session lock ──────────────────────────────────────────────
    lock_file = session_out / ".sort.lock"
    if lock_file.exists():
        try:
            existing_pid = int(lock_file.read_text().strip())
            if Path(f"/proc/{existing_pid}").exists():
                clog(
                    f"  [red]SKIP[/red] {session_name} already being sorted by "
                    f"PID {existing_pid}.  Run only one instance per GPU.",
                    log, file_msg=f"  Session {session_name}: skipped — already running (PID {existing_pid})",
                    level="warning",
                )
                return []
        except Exception:
            pass
        lock_file.unlink(missing_ok=True)

    lock_file.write_text(str(os.getpid()))

    try:
        return _sort_session(job, session_out, dry_run, overwrite, log)
    finally:
        lock_file.unlink(missing_ok=True)


def _sort_session(
    job: dict,
    session_out: Path,
    dry_run: bool,
    overwrite: bool,
    log: logging.Logger,
) -> list[dict]:
    session_name  = job["session_name"]
    record_node   = job["record_node_dir"]
    stream_name   = job["stream_name"]

    log.info(f"  Session : {session_name}")
    log.info(f"  Stream  : {stream_name}")
    log.info(f"  Output  : {session_out}")

    # ── Load recording ────────────────────────────────────────────
    clog("    [dim]Loading recording …[/dim]", log, file_msg="  Loading recording")
    rec   = se.read_openephys(record_node, stream_name=stream_name)
    n_ch  = rec.get_num_channels()
    fs    = rec.get_sampling_frequency()
    dur_s = rec.get_num_samples() / fs
    h, m  = divmod(int(dur_s) // 60, 60)
    probe    = rec.get_probe()
    n_shanks = len(np.unique(probe.shank_ids)) if hasattr(probe, "shank_ids") else "?"

    clog(
        f"    [green]✓[/green] {n_ch} ch  ·  {fs/1e3:.0f} kHz  ·  {h}h {m:02d}m  ·  {n_shanks} shanks",
        log, file_msg=f"  Recording: {n_ch} ch, {fs/1e3:.0f} kHz, {h}h {m:02d}m, {n_shanks} shanks",
    )

    # ── Phase shift correction ────────────────────────────────────
    clog("    [dim]Applying phase_shift correction …[/dim]", log, file_msg="  Applying phase_shift")
    rec_ps = sp.phase_shift(rec)
    clog("    [green]✓[/green] Phase shift applied", log, file_msg="  Phase shift done")

    # ── Bad channel detection ─────────────────────────────────────
    clog(
        "    [dim]Detecting bad channels per shank (coherence+psd) …[/dim]",
        log, file_msg="  Detecting bad channels per shank",
    )
    bad_by_shank = detect_bad_channels_per_shank(rec_ps, log)

    # ── Sort each shank ───────────────────────────────────────────
    shank_recs    = rec_ps.split_by("group")
    all_shank_ids = sorted(shank_recs.keys(), key=lambda x: int(x))

    session_summaries = []
    for shank_id in all_shank_ids:
        bad_info  = bad_by_shank.get(
            str(shank_id),
            {"n_total": 96, "n_bad": 0, "method": "coherence+psd", "channels": {}},
        )
        shank_out = session_out / f"shank{shank_id}"
        result = sort_shank(
            shank_id=str(shank_id),
            shank_rec=shank_recs[shank_id],
            bad_info=bad_info,
            output_dir=shank_out,
            session_name=session_name,
            dry_run=dry_run,
            overwrite=overwrite,
            log=log,
        )
        session_summaries.append(result)

    # ── Write preprocessing report ────────────────────────────────
    report = {
        "session":             session_name,
        "stream":              stream_name,
        "n_channels":          n_ch,
        "sample_rate_hz":      fs,
        "duration_s":          round(dur_s, 1),
        "probe_model":         probe.model_name if hasattr(probe, "model_name") else "unknown",
        "n_shanks":            n_shanks,
        "preprocessing_steps": ["phase_shift", "detect_bad_channels_per_shank"],
        "bad_channel_method":  "coherence+psd (applied per shank)",
        "ks4_params":          KS4_PARAMS,
        "shanks": [
            {
                "shank":      r["shank"],
                "n_total_ch": r["n_total_ch"],
                "n_bad_ch":   r["n_bad_ch"],
                "n_good_ch":  r["n_good_ch"],
                "status":     r["status"],
                "n_units":    r["n_units"],
            }
            for r in session_summaries
        ],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    report_path = session_out / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    clog(
        f"    [green]✓[/green] Report saved → [dim]{report_path}[/dim]",
        log, file_msg=f"  Preprocessing report saved: {report_path}",
    )

    return session_summaries


# ── Summary table ──────────────────────────────────────────────────────────────

def print_summary(all_results: list[dict], log: logging.Logger) -> None:
    STATUS_DISPLAY = {
        "completed":               ("[bold green]  DONE[/bold green]",        "DONE"),
        "dry_run":                 ("[dim]  DRY RUN[/dim]",                   "DRY RUN"),
        "skipped_existing":        ("[yellow]  SKIPPED[/yellow]",             "SKIPPED (exists)"),
        "skipped_too_few_channels":("[red]  TOO FEW CH[/red]",               "SKIPPED (too few ch)"),
        "failed":                  ("[bold red]  FAILED[/bold red]",          "FAILED"),
    }

    table = Table(
        title="[bold]Pipeline Summary[/bold]",
        box=box.ROUNDED,
        show_lines=True,
        border_style="cyan",
        title_style="bold white",
    )
    table.add_column("Session",  style="dim", no_wrap=True)
    table.add_column("Shank",    justify="center")
    table.add_column("Channels", justify="center")
    table.add_column("Bad ch",   justify="center")
    table.add_column("Status",   justify="left")
    table.add_column("Units",    justify="center")

    log.info("")
    log.info("─" * 78)
    log.info("SUMMARY")
    log.info(f"  {'Session':<46}  {'Shank':>5}  {'Ch':>8}  {'Bad':>4}  {'Status':<20}  {'Units':>5}")
    log.info("─" * 78)

    prev_session = None
    for r in all_results:
        session_label = r["session_name"] if r["session_name"] != prev_session else ""
        short_session = r["session_name"].replace("LUMS0013_luminose_hf_goNogo_", "")
        short_label   = short_session if r["session_name"] != prev_session else ""
        prev_session  = r["session_name"]

        rich_status, plain_status = STATUS_DISPLAY.get(r["status"], (r["status"], r["status"]))
        units_str = str(r["n_units"]) if r["n_units"] is not None else "—"

        table.add_row(
            short_label,
            str(r["shank"]),
            f"{r['n_good_ch']}/{r['n_total_ch']}",
            str(r["n_bad_ch"]),
            rich_status,
            units_str,
        )
        log.info(
            f"  {session_label:<46}  {r['shank']:>5}  "
            f"{r['n_good_ch']:>3}/{r['n_total_ch']:<3}  {r['n_bad_ch']:>4}  "
            f"{plain_status:<20}  {units_str:>5}"
        )

    log.info("─" * 78)
    console.print()
    console.print(table)

    n_done   = sum(1 for r in all_results if r["status"] == "completed")
    n_total  = len(all_results)
    n_failed = sum(1 for r in all_results if r["status"] == "failed")

    summary_lines = [f"[bold]Sorted:[/bold] {n_done}/{n_total} shanks completed"]
    if n_failed:
        summary_lines.append(f"[red]Failed: {n_failed}[/red]")

    console.print("  " + "   ".join(summary_lines))
    log.info(f"Sorted: {n_done}/{n_total} shanks  |  Failed: {n_failed}")


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Kilosort4 spike sorting pipeline for LUMS0013 NP2.0 (4-shank) data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python 01_run_kilosort4.py --dry-run\n"
            "  python 01_run_kilosort4.py\n"
            "  python 01_run_kilosort4.py --session LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31\n"
            "  python 01_run_kilosort4.py --overwrite\n"
        ),
    )
    parser.add_argument("--dry-run", action="store_true",
        help="Preprocessing and bad-channel detection only; skip Kilosort4")
    parser.add_argument("--overwrite", action="store_true",
        help="Re-sort shanks that already have a completed kilosort4/ output")
    parser.add_argument("--session", default=None, metavar="SESSION_NAME",
        help="Sort only this session folder (default: all sessions)")
    args = parser.parse_args()

    # Parallel chunk I/O for preprocessing (bad channel detection, write_binary).
    # sort_shank drops this to n_jobs=1 for the actual sort and restores it after.
    si.set_global_job_kwargs(n_jobs=_N_IO_JOBS, chunk_duration="1s", progress_bar=True)

    if not torch.cuda.is_available():
        console.print(Panel(
            "[bold red]CUDA not available — aborting.[/bold red]\n"
            "Kilosort4 requires an NVIDIA GPU with CUDA.\n"
            "Run [bold]00_check_environment.py[/bold] to diagnose.",
            border_style="red",
        ))
        sys.exit(1)

    gpu_name  = torch.cuda.get_device_name(0)
    cuda_ver  = torch.version.cuda
    free_vram, total_vram = torch.cuda.mem_get_info()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = LOGS_DIR / f"run_kilosort4_{timestamp}.log"
    log       = setup_file_logger(log_file)

    jobs = discover_sessions(session_filter=args.session)
    if not jobs:
        console.print(f"[red]No Neuropixels sessions found under {NPX_DATA_ROOT}[/red]")
        sys.exit(1)

    n_shanks_total = len(jobs) * 4
    mode_tag = "DRY RUN — preprocessing only" if args.dry_run else "FULL SORT"
    if args.overwrite:
        mode_tag += " + overwrite"

    import spikeinterface
    from kilosort import __version__ as ks_ver

    console.print(Panel(
        f"[bold white]Kilosort4 Spike Sorting Pipeline[/bold white]  ·  LUMS0013\n"
        f"NP2013 (4-shank, 384 ch)  ·  SpikeInterface {spikeinterface.__version__}  ·  Kilosort4 {ks_ver}\n"
        f"GPU: [cyan]{gpu_name}[/cyan]  ·  CUDA {cuda_ver}  ·  "
        f"VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free",
        border_style="cyan",
        padding=(0, 2),
    ))
    console.print(f"  [bold]Mode   :[/bold]  {mode_tag}")
    console.print(f"  [bold]Jobs   :[/bold]  {len(jobs)} session(s)  ×  4 shanks  =  {n_shanks_total} sort jobs")
    console.print(f"  [bold]Log    :[/bold]  [dim]{log_file}[/dim]")

    log.info("=" * 78)
    log.info("Kilosort4 Pipeline  —  LUMS0013 NP2.0 (4-shank)")
    log.info(f"Mode    : {mode_tag}")
    log.info(f"GPU     : {gpu_name}  |  CUDA {cuda_ver}  |  VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free")
    log.info(f"Jobs    : {len(jobs)} session(s), {n_shanks_total} sort jobs")
    log.info(f"Log     : {log_file}")
    log.info("=" * 78)

    for j in jobs:
        console.print(f"         [dim]·[/dim] {j['session_name']}  /  {j['stream_name']}")
        log.info(f"  {j['session_name']}  /  {j['stream_name']}")

    all_results: list[dict] = []
    for idx, job in enumerate(jobs, 1):
        short = job["session_name"].replace("LUMS0013_luminose_hf_goNogo_", "")
        console.print()
        console.rule(f"[bold cyan]Job {idx}/{len(jobs)}  ·  {short}[/bold cyan]")
        log.info("")
        log.info(f"{'─' * 78}")
        log.info(f"Job {idx}/{len(jobs)}: {job['session_name']}")
        log.info(f"{'─' * 78}")

        try:
            results = run_session(job, args.dry_run, args.overwrite, log)
            all_results.extend(results)
        except Exception as exc:
            console.print(f"  [bold red]SESSION FAILED:[/bold red] {exc}")
            log.exception(f"Session {job['session_name']} failed with unhandled exception")

    console.print()
    console.rule("[bold]Done[/bold]")
    print_summary(all_results, log)
    console.print(f"\n  [dim]Log saved → {log_file}[/dim]")
    log.info(f"Log saved: {log_file}")


if __name__ == "__main__":
    main()
