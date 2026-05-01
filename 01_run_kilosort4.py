#!/usr/bin/env python3
"""
Kilosort4 spike sorting pipeline for LUMS0013 Neuropixels 2.0 (4-shank) data.

──────────────────────────────────────────────────────────────────────
Preprocessing steps applied before Kilosort4 (raw data, no prior filtering)
──────────────────────────────────────────────────────────────────────
1. phase_shift
   Neuropixels 2.0 uses time-division multiplexing (TDM): all 384 channels
   are NOT sampled at the same instant.  Each channel has a small temporal
   offset (up to ~1 sample).  phase_shift corrects these offsets so that
   spikes align correctly across channels during template matching.
   Skipping this step causes waveform smearing and artificially low spike
   amplitudes on adjacent channels.

2. detect_bad_channels  (applied per shank, not across all 384 ch)
   Identifies dead (flat / disconnected) and noisy channels before sorting.
   WHY PER-SHANK: the coherence+psd method checks whether nearby channels
   share similar LFP signals.  Channels from different shanks are spatially
   separated and are naturally incoherent — running detection on all 384
   channels simultaneously flags ~93% as "bad" (false positives).
   Splitting into 4 × 96-channel shanks first produces realistic 2–15%
   bad-channel rates.

──────────────────────────────────────────────────────────────────────
What Kilosort4 handles internally (do NOT pre-apply these)
──────────────────────────────────────────────────────────────────────
  • High-pass filtering     (>300 Hz, set by highpass_cutoff)
  • Common average reference (do_CAR=True)
  • Whitening
  • Drift / motion correction (nblocks=5 → non-rigid, 5 depth blocks)

──────────────────────────────────────────────────────────────────────
Output layout
──────────────────────────────────────────────────────────────────────
  {OUTPUT_ROOT}/
    {session}/{stream_folder}/
      shank{n}/
        bad_channels.json        ← bad channel IDs + labels (not the full 96)
        kilosort4/               ← Phy-compatible Kilosort4 output
      preprocessing_report.json  ← per-session summary (all shanks)
    logs/
      run_kilosort4_{timestamp}.log

──────────────────────────────────────────────────────────────────────
Usage
──────────────────────────────────────────────────────────────────────
  # Preprocessing only (no sorting) — use to validate before a long run
  conda run -n spikesort python 01_run_kilosort4.py --dry-run

  # Sort all sessions
  conda run -n spikesort python 01_run_kilosort4.py

  # Sort one specific session
  conda run -n spikesort python 01_run_kilosort4.py \\
      --session LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31

  # Re-sort shanks that already have output (e.g. after changing parameters)
  conda run -n spikesort python 01_run_kilosort4.py --overwrite
"""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# SpikeInterface modules
import spikeinterface.core as si
import spikeinterface.extractors as se
import spikeinterface.preprocessing as sp
import spikeinterface.sorters as ss

# Rich modules for pretty terminal output
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.text import Text


# ── Fixed paths ───────────────────────────────────────────────────────────────
NPX_DATA_ROOT = Path("/mnt/ssd2tb/LUMS0013/luminose_hf_NPX")
OUTPUT_ROOT   = Path("/mnt/ssd2tb/LUMS0013/luminose_hf_kilosort")
LOGS_DIR      = OUTPUT_ROOT / "logs"

# ── Kilosort4 sorting parameters ──────────────────────────────────────────────
# These are passed directly to spikeinterface.sorters.run_sorter("kilosort4", ...).
# Modify here to tune sorting behaviour; changes are recorded in the log and
# preprocessing_report.json so runs remain reproducible.
KS4_PARAMS = {
    # GPU device.  "cuda" forces GPU; "auto" falls back to CPU if no GPU found.
    "torch_device":    "cuda",

    # Non-rigid drift correction: the probe depth is divided into nblocks
    # independent segments, each with its own drift estimate.
    # nblocks=5  → recommended for long (>1 h) recordings
    # nblocks=1  → rigid (single global shift)
    # nblocks=0  → no drift correction (not recommended for long recordings)
    "nblocks":         5,

    # Common average reference within each shank.  Reduces shared noise.
    # Effective here because we pass one shank at a time (96 ch), so the
    # reference is computed within anatomically coherent channels.
    "do_CAR":          True,

    # Spike detection thresholds.  Universal templates use Th_universal;
    # learned (data-driven) templates use Th_learned.
    "Th_universal":    9,
    "Th_learned":      8,

    # Number of time samples per GPU batch.  60000 @ 30 kHz = 2 s per batch.
    # Reduce to 30000 if you get CUDA out-of-memory errors on the RTX 3080.
    "batch_size":      60000,

    # Keep GPU tensor cache between batches.  Disable if memory is tight.
    "clear_cache":     False,

    # Save additional diagnostic variables (templates, drift maps, etc.).
    # Set True only if you need them — they add significant disk space.
    "save_extra_vars": False,

    # Write recording to a temporary binary file before sorting.
    # Required for SpikeInterface → Kilosort4 handoff when the input is
    # a lazy (non-binary) recording object.
    "use_binary_file": True,

    # Delete the temporary .dat file after sorting to recover disk space.
    # Each shank's temp file is ~75 GB for a 4-hour recording.
    "delete_recording_dat": True,

    # Let Kilosort4 apply its own high-pass filter, CAR, and whitening.
    # Setting True would skip those steps and pass data as-is.
    "skip_kilosort_preprocessing": False,
}


# ── Global rich console (terminal output only) ────────────────────────────────
console = Console()


# ── File-only logger ──────────────────────────────────────────────────────────

def setup_file_logger(log_path: Path) -> logging.Logger:
    """
    Create a logger that writes plain-text records to log_path only.
    No console handler — terminal output is handled entirely by rich.
    Log format: 2026-05-01 17:05:39  INFO     message text
    """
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


# ── Dual print + log helper ───────────────────────────────────────────────────

def clog(console_msg: str, log: logging.Logger, file_msg: str = None, level: str = "info") -> None:
    """
    Print console_msg to the terminal (rich markup supported) and write
    file_msg (or plain console_msg) to the log file.
    """
    getattr(log, level)(file_msg if file_msg is not None else console_msg)
    console.print(console_msg)


# ── Session / stream discovery ────────────────────────────────────────────────

def discover_sessions(session_filter: str | None = None) -> list[dict]:
    """
    Walk NPX_DATA_ROOT and return one entry per Neuropixels stream found.

    Each session folder contains a "Record Node *" subdirectory with an
    OpenEphys binary recording.  The probe stream name differs between
    sessions if the probe was plugged into a different PXI slot (e.g.
    Neuropix-PXI-110 vs Neuropix-PXI-112), so we discover it dynamically
    rather than hard-coding it.

    Returns a list of dicts:
        session_name, record_node_dir, stream_name, stream_folder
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

        # Keep only Neuropixels probe streams (skip NI-DAQmx analog inputs etc.)
        for stream_name in streams:
            if "Neuropix" not in stream_name:
                continue
            stream_folder = stream_name.split("#")[1]   # e.g. "Neuropix-PXI-110.ProbeA"
            jobs.append({
                "session_name":    session_dir.name,
                "record_node_dir": str(record_node),
                "stream_name":     stream_name,
                "stream_folder":   stream_folder,
            })
    return jobs


# ── Bad channel detection (per shank) ────────────────────────────────────────

def detect_bad_channels_per_shank(
    rec_ps: si.BaseRecording,
    log: logging.Logger,
) -> dict[str, dict]:
    """
    Detect bad channels independently within each shank's 96 channels.

    Returns a dict keyed by shank_id (str) with:
        {
          "n_total":   96,
          "n_bad":     int,
          "method":    "coherence+psd",
          "channels":  {"CH1": "dead", "CH10": "noise", ...}
        }

    The high-pass filtered copy (rec_hpf) is used ONLY for detection;
    the phase-shifted unfiltered recording (rec_ps) is what gets passed
    to Kilosort4 so that KS4 can apply its own filtering pipeline.
    """
    # Bandpass filter for bad-channel detection only (not used for sorting)
    rec_hpf = sp.bandpass_filter(rec_ps, freq_min=300, freq_max=9000)

    # Split into per-shank sub-recordings (each 96 channels)
    shank_recs_hpf = rec_hpf.split_by("group")

    result = {}
    for shank_id, shank_rec in shank_recs_hpf.items():
        ch_ids  = shank_rec.get_channel_ids()
        n_total = len(ch_ids)

        # detect_bad_channels returns:
        #   bad_ids  — channel IDs identified as bad
        #   all_labels — label for EVERY channel (length = n_total)
        # Labels: "good", "dead" (flat/disconnected), "noise" (high-amp),
        #         "out" (outside tissue, e.g. above brain surface)
        bad_ids, all_labels = sp.detect_bad_channels(
            shank_rec,
            method="coherence+psd",
            seed=42,            # fixed seed for reproducibility
        )

        # Build {channel_id → label} only for bad channels
        label_by_id = dict(zip(ch_ids, all_labels))
        bad_ch_map  = {str(ch): str(label_by_id[ch]) for ch in bad_ids}

        result[str(shank_id)] = {
            "n_total":  n_total,
            "n_bad":    len(bad_ids),
            "method":   "coherence+psd",
            "channels": bad_ch_map,
        }

        # Terminal and file output
        n_bad   = len(bad_ids)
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


# ── Per-shank sorting ─────────────────────────────────────────────────────────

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
    Sort one shank with Kilosort4.  Steps:
      1. Check if output already exists (skip unless --overwrite).
      2. Remove bad channels from the phase-shifted recording.
      3. Write bad_channels.json.
      4. Run Kilosort4 via SpikeInterface (or skip in dry-run mode).

    Returns a summary dict consumed by run_session() and the final table.
    """
    ks_out   = output_dir / "kilosort4"
    bad_json = output_dir / "bad_channels.json"

    n_bad    = bad_info["n_bad"]
    n_total  = bad_info["n_total"]
    n_good   = n_total - n_bad

    summary = {
        "session_name":  session_name,
        "shank":         shank_id,
        "n_total_ch":    n_total,
        "n_bad_ch":      n_bad,
        "n_good_ch":     n_good,
        "status":        None,
        "n_units":       None,
        "ks4_output":    str(ks_out),
    }

    # ── Already sorted? ───────────────────────────────────────────
    if ks_out.exists() and not overwrite:
        clog(
            f"      [yellow]SKIP[/yellow] Shank {shank_id} — output exists (use --overwrite to redo)",
            log,
            file_msg=f"    Shank {shank_id}: skipped — output already exists",
        )
        summary["status"] = "skipped_existing"
        return summary

    # ── Build clean recording (bad channels removed) ──────────────
    bad_ids_set = set(bad_info["channels"].keys())
    good_ch_ids = [ch for ch in shank_rec.get_channel_ids() if str(ch) not in bad_ids_set]

    if n_bad > 0:
        shank_clean = shank_rec.select_channels(good_ch_ids)
    else:
        shank_clean = shank_rec

    # Safety check: Kilosort4 needs at least ~10 channels for template fitting
    if len(good_ch_ids) < 10:
        clog(
            f"      [red]SKIP[/red] Shank {shank_id} — only {len(good_ch_ids)} good channels, cannot sort",
            log,
            file_msg=f"    Shank {shank_id}: skipped — too few good channels ({len(good_ch_ids)})",
            level="warning",
        )
        summary["status"] = "skipped_too_few_channels"
        output_dir.mkdir(parents=True, exist_ok=True)
        bad_json.write_text(json.dumps(bad_info, indent=2))
        return summary

    # ── Save bad channel report ───────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    bad_json.write_text(json.dumps(bad_info, indent=2))

    # ── Dry-run exit ──────────────────────────────────────────────
    if dry_run:
        clog(
            f"      [dim]Shank {shank_id}  →  {n_good}/{n_total} channels  [DRY RUN][/dim]",
            log,
            file_msg=f"    Shank {shank_id}: {n_good}/{n_total} channels ready — dry-run, sorting skipped",
        )
        summary["status"] = "dry_run"
        return summary

    # ── Run Kilosort4 ─────────────────────────────────────────────
    clog(
        f"      [cyan]RUN[/cyan]  Shank {shank_id}  →  {n_good} channels  "
        f"[dim](GPU: cuda, nblocks={KS4_PARAMS['nblocks']})[/dim]",
        log,
        file_msg=f"    Shank {shank_id}: starting Kilosort4 on {n_good} channels",
    )
    try:
        sorting = ss.run_sorter(
            "kilosort4",
            shank_clean,
            folder=str(ks_out),
            remove_existing_folder=True,
            verbose=True,
            **KS4_PARAMS,
        )
        n_units = len(sorting.get_unit_ids())
        clog(
            f"      [green]DONE[/green] Shank {shank_id}  →  [bold]{n_units} units[/bold]",
            log,
            file_msg=f"    Shank {shank_id}: completed — {n_units} units",
        )
        summary["status"] = "completed"
        summary["n_units"] = n_units

    except Exception as exc:
        clog(
            f"      [red]FAIL[/red] Shank {shank_id}  →  {exc}",
            log,
            file_msg=f"    Shank {shank_id}: FAILED — {exc}",
            level="error",
        )
        log.exception("Full traceback:")
        summary["status"] = "failed"
        summary["error"]  = str(exc)

    return summary


# ── Per-session pipeline ──────────────────────────────────────────────────────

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
      4. Split recording into 4 per-shank sub-recordings.
      5. Sort each shank with Kilosort4.
      6. Write preprocessing_report.json.

    Returns a list of per-shank result dicts (one per shank).
    """
    session_name  = job["session_name"]
    record_node   = job["record_node_dir"]
    stream_name   = job["stream_name"]
    stream_folder = job["stream_folder"]

    session_out = OUTPUT_ROOT / session_name / stream_folder
    session_out.mkdir(parents=True, exist_ok=True)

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
    probe = rec.get_probe()
    n_shanks = len(np.unique(probe.shank_ids)) if hasattr(probe, "shank_ids") else "?"

    clog(
        f"    [green]✓[/green] {n_ch} ch  ·  {fs/1e3:.0f} kHz  ·  {h}h {m:02d}m  ·  {n_shanks} shanks",
        log,
        file_msg=f"  Recording: {n_ch} ch, {fs/1e3:.0f} kHz, {h}h {m:02d}m, {n_shanks} shanks",
    )

    # ── Phase shift correction ────────────────────────────────────
    # NP2.0 samples channels in a time-multiplexed sequence; phase_shift
    # realigns them all to the same virtual sampling instant.
    clog("    [dim]Applying phase_shift correction …[/dim]", log, file_msg="  Applying phase_shift")
    rec_ps = sp.phase_shift(rec)
    clog("    [green]✓[/green] Phase shift applied", log, file_msg="  Phase shift done")

    # ── Bad channel detection ─────────────────────────────────────
    clog(
        "    [dim]Detecting bad channels per shank (coherence+psd) …[/dim]",
        log,
        file_msg="  Detecting bad channels per shank",
    )
    bad_by_shank = detect_bad_channels_per_shank(rec_ps, log)

    # ── Split by shank and sort ───────────────────────────────────
    # split_by("group") uses the channel property "group" that SpikeInterface
    # reads from the probe geometry — group 0/1/2/3 = shank 0/1/2/3.
    shank_recs   = rec_ps.split_by("group")
    all_shank_ids = sorted(shank_recs.keys(), key=lambda x: int(x))

    session_summaries = []
    for shank_id in all_shank_ids:
        bad_info  = bad_by_shank.get(str(shank_id), {"n_total": 96, "n_bad": 0, "method": "coherence+psd", "channels": {}})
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
    # This JSON captures everything needed to reproduce or audit the run.
    report = {
        "session":            session_name,
        "stream":             stream_name,
        "n_channels":         n_ch,
        "sample_rate_hz":     fs,
        "duration_s":         round(dur_s, 1),
        "probe_model":        probe.model_name if hasattr(probe, "model_name") else "unknown",
        "n_shanks":           n_shanks,
        "preprocessing_steps": ["phase_shift", "detect_bad_channels_per_shank"],
        "bad_channel_method": "coherence+psd (applied per shank)",
        "ks4_params":         KS4_PARAMS,
        "shanks":             [
            {
                "shank":     r["shank"],
                "n_total_ch": r["n_total_ch"],
                "n_bad_ch":  r["n_bad_ch"],
                "n_good_ch": r["n_good_ch"],
                "status":    r["status"],
                "n_units":   r["n_units"],
            }
            for r in session_summaries
        ],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    report_path = session_out / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    clog(
        f"    [green]✓[/green] Report saved → [dim]{report_path}[/dim]",
        log,
        file_msg=f"  Preprocessing report saved: {report_path}",
    )

    return session_summaries


# ── Final summary table ───────────────────────────────────────────────────────

def print_summary(all_results: list[dict], log: logging.Logger) -> None:
    """
    Print a rich table summarising every shank across all sessions, and
    write the same information to the log file in plain text.
    """
    # Status → display text + colour
    STATUS_DISPLAY = {
        "completed":               ("[bold green]  DONE[/bold green]",       "DONE"),
        "dry_run":                 ("[dim]  DRY RUN[/dim]",                  "DRY RUN"),
        "skipped_existing":        ("[yellow]  SKIPPED[/yellow]",            "SKIPPED (exists)"),
        "skipped_too_few_channels":("[red]  TOO FEW CH[/red]",              "SKIPPED (too few ch)"),
        "failed":                  ("[bold red]  FAILED[/bold red]",         "FAILED"),
    }

    table = Table(
        title="[bold]Pipeline Summary[/bold]",
        box=box.ROUNDED,
        show_lines=True,
        border_style="cyan",
        title_style="bold white",
    )
    table.add_column("Session",   style="dim",  no_wrap=True)
    table.add_column("Shank",     justify="center")
    table.add_column("Channels",  justify="center")
    table.add_column("Bad ch",    justify="center")
    table.add_column("Status",    justify="left")
    table.add_column("Units",     justify="center")

    log.info("")
    log.info("─" * 78)
    log.info("SUMMARY")
    log.info(f"  {'Session':<46}  {'Shank':>5}  {'Ch':>8}  {'Bad':>4}  {'Status':<20}  {'Units':>5}")
    log.info("─" * 78)

    prev_session = None
    for r in all_results:
        # Show session name only on the first row of each session
        session_label = r["session_name"] if r["session_name"] != prev_session else ""
        # Shorten for display: strip the leading "LUMS0013_luminose_hf_goNogo_"
        short_session = r["session_name"].replace("LUMS0013_luminose_hf_goNogo_", "")
        short_label   = short_session if r["session_name"] != prev_session else ""
        prev_session  = r["session_name"]

        rich_status, plain_status = STATUS_DISPLAY.get(
            r["status"], (r["status"], r["status"])
        )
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

    # Completion counts
    n_done   = sum(1 for r in all_results if r["status"] == "completed")
    n_total  = len(all_results)
    n_failed = sum(1 for r in all_results if r["status"] == "failed")

    summary_lines = [f"[bold]Sorted:[/bold] {n_done}/{n_total} shanks completed"]
    if n_failed:
        summary_lines.append(f"[red]Failed: {n_failed}[/red]")

    console.print("  " + "   ".join(summary_lines))
    log.info(f"Sorted: {n_done}/{n_total} shanks  |  Failed: {n_failed}")


# ── Entry point ───────────────────────────────────────────────────────────────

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
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run preprocessing and bad-channel detection only; do not start Kilosort4",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-sort shanks that already have a kilosort4/ output folder",
    )
    parser.add_argument(
        "--session", default=None, metavar="SESSION_NAME",
        help="Sort only this session folder name (default: all sessions)",
    )
    args = parser.parse_args()

    # ── Parallelise SpikeInterface chunk I/O (write_binary_recording etc.) ──
    # Without this, SpikeInterface uses n_jobs=1 and prints "no parallelization".
    # n_jobs=-1 uses all logical CPU cores; chunk_duration controls memory use.
    si.set_global_job_kwargs(n_jobs=-1, chunk_duration="1s", progress_bar=True)

    # ── GPU check — fail fast before any preprocessing ────────────
    import torch
    if not torch.cuda.is_available():
        console.print(Panel(
            "[bold red]CUDA not available — aborting.[/bold red]\n"
            "Kilosort4 requires an NVIDIA GPU with CUDA.\n"
            "Run [bold]00_check_environment.py[/bold] to diagnose.",
            border_style="red",
        ))
        sys.exit(1)
    gpu_name = torch.cuda.get_device_name(0)
    cuda_ver = torch.version.cuda

    # ── Log file setup ────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = LOGS_DIR / f"run_kilosort4_{timestamp}.log"
    log       = setup_file_logger(log_file)

    # ── Discover sessions ─────────────────────────────────────────
    jobs = discover_sessions(session_filter=args.session)
    if not jobs:
        console.print(f"[red]No Neuropixels sessions found under {NPX_DATA_ROOT}[/red]")
        sys.exit(1)

    n_shanks_total = len(jobs) * 4   # NP2013 always has 4 shanks

    # ── Header panel ──────────────────────────────────────────────
    mode_tag = "DRY RUN — preprocessing only" if args.dry_run else "FULL SORT"
    if args.overwrite:
        mode_tag += " + overwrite"

    import spikeinterface
    from kilosort import __version__ as ks_ver

    console.print(Panel(
        f"[bold white]Kilosort4 Spike Sorting Pipeline[/bold white]  ·  LUMS0013\n"
        f"NP2013 (4-shank, 384 ch)  ·  SpikeInterface {spikeinterface.__version__}  ·  Kilosort4 {ks_ver}\n"
        f"GPU: [cyan]{gpu_name}[/cyan]  ·  CUDA {cuda_ver}",
        border_style="cyan",
        padding=(0, 2),
    ))
    console.print(f"  [bold]Mode   :[/bold]  {mode_tag}")
    console.print(f"  [bold]Jobs   :[/bold]  {len(jobs)} session(s)  ×  4 shanks  =  {n_shanks_total} sort jobs")
    console.print(f"  [bold]Log    :[/bold]  [dim]{log_file}[/dim]")

    log.info("=" * 78)
    log.info(f"Kilosort4 Pipeline  —  LUMS0013 NP2.0 (4-shank)")
    log.info(f"Mode    : {mode_tag}")
    log.info(f"GPU     : {gpu_name}  |  CUDA {cuda_ver}")
    log.info(f"Jobs    : {len(jobs)} session(s), {n_shanks_total} sort jobs")
    log.info(f"Log     : {log_file}")
    log.info("=" * 78)

    for j in jobs:
        console.print(f"         [dim]·[/dim] {j['session_name']}  /  {j['stream_name']}")
        log.info(f"  {j['session_name']}  /  {j['stream_name']}")

    # ── Process each session ──────────────────────────────────────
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

    # ── Summary ───────────────────────────────────────────────────
    console.print()
    console.rule("[bold]Done[/bold]")
    print_summary(all_results, log)
    console.print(f"\n  [dim]Log saved → {log_file}[/dim]")
    log.info(f"Log saved: {log_file}")


if __name__ == "__main__":
    main()
