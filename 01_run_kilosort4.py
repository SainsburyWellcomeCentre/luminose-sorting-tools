#!/usr/bin/env python3
"""
Kilosort4 spike sorting pipeline for Neuropixels 2.0 (4-shank) data.

Configuration is loaded from a YAML or JSON file passed via -f/--file.  The
config supplies the list of animals to sort, raw-data and output path
templates (with `{animal}` substitution), and a `slurm` flag indicating
whether the run is on the SWC HPC cluster or a local workstation.  See
config.example.yml for the schema.

Preprocessing applied before Kilosort4:
  1. phase_shift — corrects NP2.0 TDM channel timing offsets (~1 sample / channel)
  2. detect_bad_channels — run per shank (4 × 96 ch) to avoid cross-shank false positives;
     coherence+psd flags 2–15% bad per shank when applied within each shank

Kilosort4 handles internally: high-pass filter, CAR, whitening, drift correction.

GPU isolation and parallelism:
  Each shank's Kilosort4 sort runs in a freshly-spawned subprocess so the CUDA
  context (and therefore all GPU allocations) is destroyed when the shank
  finishes.  This prevents memory fragmentation from accumulating across shanks
  on the 10 GiB RTX 3080, which was the cause of intermittent CUDA OOMs in
  Kilosort4's clustering phase (`kmeans_plusplus` / `assign_iclust`).

  Auto parallelism is VRAM-aware:
    - total VRAM across all visible GPUs ≥ 16 GiB
        → one concurrent slot per GPU (parallel across GPUs)
    - total VRAM < 16 GiB
        → single slot pinned to the GPU with the most free VRAM
          (all shanks of a session sort fully serially)
  `--max-parallel N` (any N > 0) overrides the small-GPU safety policy.

Quality:
  Quality-defining clustering parameters (cluster_downsampling,
  max_cluster_subset) are NEVER reduced — first attempt and every retry
  run at Kilosort4's recommended quality defaults.  When VRAM is the
  problem, the pipeline reschedules the shank to run later with full
  per-GPU VRAM, never lowers landmark counts.

Deferred OOM retry — two layers, all at quality defaults:
  Layer 1 (within-session serial retry).  If a shank OOMs in the
    parallel pass, it is marked `oom_deferred`.  After the session's
    ThreadPoolExecutor joins (so all other shanks have released their
    VRAM), a serial retry runs on a pool slot with full per-GPU VRAM
    available.
  Layer 2 (cross-session retry).  If layer 1 still OOMs, the shank
    stays `oom_deferred`.  After every other shank in the entire run
    has finished, `cross_session_oom_retry()` polls for free VRAM,
    picks the GPU with the most free memory, and retries each
    remaining shank one last time with `final_attempt=True`.  The
    free-VRAM target is the GPU's *startup baseline* (captured before
    any sort began) minus a small tolerance — a percentage-of-total
    target would be unrealistic on workstations whose desktop /
    browser already holds ~0.5 GiB of foreign VRAM.  Wait timeout 30
    min so the user has time to free the GPU manually if needed.
  The script always continues to the next session/shank and never exits
  early because of a CUDA OOM.  Only OOMs that persist through both
  layers — i.e. the GPU genuinely cannot fit the shank at quality
  defaults even with no co-tenants — appear as `failed` in the final
  summary, with a message asking the user to re-run on a bigger GPU or
  when more VRAM is available.

Output layout (per animal, under config.output_path with {animal} substituted):
  {output_path}/
    {session}/{stream_folder}/
      shank{n}/
        bad_channels.json
        kilosort4/
          sorter_output/     ← Phy-compatible output (spike_times.npy, params.py, …)
      preprocessing_report.json
    logs/                    ← log dir lives under the first selected animal's
      run_kilosort4_{timestamp}.log

Usage (config-driven):
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml --dry-run
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml --overwrite
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml --animal LUMS0013
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml --session SESSION_NAME
  conda run -n spikesort python 01_run_kilosort4.py -f config.yml --list-tasks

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
import multiprocessing as mp
import pickle
import queue as _queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from pipeline_config import PipelineConfig, load_config, session_matches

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


# Configuration (animals, raw_data_path, output_path, slurm flag) is loaded
# from a YAML / JSON file via -f/--file at the command line.  See
# `pipeline_config.PipelineConfig` and `config.example.yml`.

# SpikeInterface I/O parallelism for parent-side preprocessing (bad-channel
# detection, recording reads).  The Kilosort4 sort itself runs in a spawned
# subprocess that forces n_jobs=1 internally so the full 10 GiB VRAM is
# available for the clustering phase.
_N_IO_JOBS = min(8, os.cpu_count() or 4)

# Total-VRAM threshold (sum across all visible CUDA devices) below which the
# pipeline forces *fully serial* shank sorting in --max-parallel auto mode.
# Two motivations:
#   1. Concurrent shanks on a small individual card (≤10 GiB) would split
#      VRAM and OOM during clustering.  Running shanks one-at-a-time keeps
#      the full per-GPU VRAM available to each Kilosort4 sort.
#   2. On multi-small-GPU rigs (e.g. 2× 8 GiB = 16 GiB total), each
#      individual GPU still cannot fit a sort at quality defaults; even
#      though the SlotPool would normally allocate one slot per GPU, here
#      we serialize everything onto the GPU with the most free VRAM.
# Quality is never reduced pre-emptively — clustering parameters stay at
# Kilosort4's recommended defaults regardless of VRAM size.
SMALL_GPU_TOTAL_VRAM_GIB = 16.0

# Quality-first KS4 parameters.  cluster_downsampling and max_cluster_subset
# are intentionally NOT set here so that Kilosort4's own defaults apply on
# every attempt (cluster_downsampling=20, max_cluster_subset=25000) —
# regardless of GPU size.  These defaults are KS4's recommended quality
# setting; lowering them sacrifices unit-isolation quality and therefore
# is never done by this pipeline, even reactively after an OOM.  When a
# shank OOMs, the response is to reschedule it for later with full
# per-GPU VRAM, not to reduce landmark counts.
KS4_PARAMS = {
    "torch_device":    "cuda",
    "nblocks":         5,      # non-rigid drift (5 depth segments; 1=rigid, 0=none)
    "do_CAR":          True,
    "Th_universal":    9,
    "Th_learned":      8,
    "batch_size":      60000,  # samples / GPU batch (~2 s at 30 kHz)
    "clear_cache":     True,   # flush GPU cache between batches to limit fragmentation
    "save_extra_vars": False,
    "use_binary_file": True,
    "delete_recording_dat": True,
    "skip_kilosort_preprocessing": False,
}

# Cross-session OOM retry: how long to wait for the target GPU to reach the
# free-VRAM threshold before giving up on a deferred shank.  Generous by
# design — by the time this runs, every other shank in the run has finished
# and the only remaining VRAM consumers are foreign processes, so a long
# wait gives the user time to free the GPU manually if needed.
CROSS_SESSION_VRAM_WAIT_S = 1800.0  # 30 minutes

# Tolerance below the per-GPU startup-baseline free VRAM that the cross-
# session retry will accept as "ready to retry".  A hard percentage of
# total VRAM (e.g. 95%) is unrealistic on a workstation with a display
# server / browser holding ~0.5 GiB of foreign VRAM — wait_for_vram would
# always time out without ever reaching it.  Instead we record free VRAM
# at script startup (when no sort is running) as the per-host baseline,
# and accept anything within this tolerance of that baseline.
CROSS_SESSION_VRAM_TOLERANCE_GIB = 0.3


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


def detect_gpus() -> list[dict]:
    """Return one dict per CUDA device: {index, name, total_gib, free_gib}."""
    if not torch.cuda.is_available():
        return []
    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        free, total = torch.cuda.mem_get_info(device=i)
        devices.append({
            "index":     i,
            "name":      props.name,
            "total_gib": total / 1e9,
            "free_gib":  free  / 1e9,
        })
    return devices


class GpuSlotPool:
    """Thread-safe pool of GPU indices.

    Each slot represents a permission to run one Kilosort4 subprocess on the
    given GPU.  `acquire()` blocks until a slot is free; `release()` returns
    one.  By default we create one slot per detected GPU, which keeps each
    sort fully isolated to its own VRAM (no quality compromise).  If the user
    requests more slots than GPUs, slots are round-robined across GPUs and
    multiple shanks may share a GPU — only safe on big-VRAM cards.
    """

    def __init__(self, slots: list[int]):
        if not slots:
            raise ValueError("GpuSlotPool needs at least one slot")
        self._slots = list(slots)
        self._available = list(slots)
        self._cv = threading.Condition()

    @property
    def size(self) -> int:
        return len(self._slots)

    @property
    def gpu_indices(self) -> list[int]:
        return list(dict.fromkeys(self._slots))  # unique, preserve order

    def acquire(self) -> int:
        with self._cv:
            while not self._available:
                self._cv.wait()
            return self._available.pop(0)

    def release(self, gpu_idx: int) -> None:
        with self._cv:
            self._available.append(gpu_idx)
            self._cv.notify()


def build_gpu_pool(max_parallel: int) -> tuple["GpuSlotPool", str]:
    """Construct a GpuSlotPool sized to the available GPUs.

    max_parallel = 0 → auto:
        - If total VRAM across all visible GPUs ≥ SMALL_GPU_TOTAL_VRAM_GIB,
          allocate one slot per detected GPU (parallel across GPUs).
        - Else (small total VRAM): force a single slot, pinned to the GPU
          with the most free VRAM, so all shanks sort fully serially.
    max_parallel > 0 → user override: that many slots, round-robined across
        GPUs (oversubscribes a GPU if max_parallel > #GPUs).  No VRAM
        safety check — the user has explicitly opted in.

    Returns the pool and a short human-readable note describing the policy
    choice (used in the startup banner / log).
    """
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No CUDA devices available")

    if max_parallel > 0:
        slots = [i % n_gpus for i in range(max_parallel)]
        note = f"user override: --max-parallel {max_parallel}"
        return GpuSlotPool(slots), note

    devices = detect_gpus()
    total_vram_gib = sum(d["total_gib"] for d in devices)

    if total_vram_gib < SMALL_GPU_TOTAL_VRAM_GIB:
        # Pin the single slot to the GPU with the most free VRAM.
        best = max(devices, key=lambda d: d["free_gib"])
        slots = [best["index"]]
        note = (
            f"auto (small-GPU policy): total VRAM {total_vram_gib:.1f} GiB "
            f"< {SMALL_GPU_TOTAL_VRAM_GIB:.0f} GiB threshold → forcing serial "
            f"sort on GPU {best['index']}"
        )
    else:
        slots = list(range(n_gpus))
        note = (
            f"auto: total VRAM {total_vram_gib:.1f} GiB "
            f"≥ {SMALL_GPU_TOTAL_VRAM_GIB:.0f} GiB threshold → one slot per GPU"
        )
    return GpuSlotPool(slots), note


# Serializes Process.start() across threads so that the per-spawn manipulation
# of CUDA_VISIBLE_DEVICES (which the spawn_target inherits at fork time) is
# atomic w.r.t. other threads launching their own subprocesses.
_SPAWN_LOCK = threading.Lock()


def _pick_gpu_with_most_free_vram() -> tuple[int, float, float]:
    """Return (gpu_idx, free_gib, total_gib) for the GPU with the most free VRAM."""
    best_idx, best_free, best_total = 0, -1.0, 0.0
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(device=i)
        if free / 1e9 > best_free:
            best_idx, best_free, best_total = i, free / 1e9, total / 1e9
    return best_idx, best_free, best_total


def wait_for_vram(
    gpu_idx: int,
    min_free_gib: float,
    log: logging.Logger,
    timeout_s: float = 600.0,
    poll_interval_s: float = 15.0,
) -> float:
    """Poll until GPU `gpu_idx` reports at least `min_free_gib` GiB free, or timeout.

    Returns the free VRAM (GiB) at exit.  Logs each poll attempt.  Used by the
    cross-session deferred-OOM retry pass to make sure we retry only once
    transient VRAM holders (driver scratch, lingering CUDA contexts, foreign
    processes) have released as much memory as they will release.
    """
    deadline = time.monotonic() + timeout_s
    last_logged = -1.0
    while True:
        free_b, total_b = torch.cuda.mem_get_info(device=gpu_idx)
        free_gib = free_b / 1e9
        if free_gib >= min_free_gib:
            return free_gib
        if time.monotonic() >= deadline:
            log.warning(
                f"  VRAM wait timeout on GPU {gpu_idx}: {free_gib:.1f} GiB free "
                f"(needed {min_free_gib:.1f} GiB); proceeding anyway"
            )
            return free_gib
        # Log only when free VRAM changes meaningfully, to keep the log readable.
        if abs(free_gib - last_logged) >= 0.1:
            log.info(
                f"  Waiting for VRAM on GPU {gpu_idx}: {free_gib:.1f} GiB free, "
                f"need {min_free_gib:.1f} GiB; sleeping {poll_interval_s:.0f}s"
            )
            last_logged = free_gib
        time.sleep(poll_interval_s)


def cross_session_oom_retry(
    all_results: list[dict],
    log: logging.Logger,
    gpu_free_baseline_gib: dict[int, float],
) -> None:
    """Final retry pass for shanks that stayed `oom_deferred` after their
    own session's serial retry.

    By the time this runs, every other shank in the entire run has finished,
    every sort subprocess has exited, and the GPU(s) are at maximum-possible
    free VRAM.  Each deferred shank is retried in turn on the GPU with the
    most free VRAM, after waiting up to CROSS_SESSION_VRAM_WAIT_S for the
    card to return to within CROSS_SESSION_VRAM_TOLERANCE_GIB of its
    *startup baseline* free VRAM (`gpu_free_baseline_gib[gpu_idx]`).  The
    baseline is captured at script startup before any sort runs, so it
    naturally reflects whatever desktop / browser / driver overhead exists
    on this host — much more realistic than a hard percentage of total VRAM.

    The retry uses the same quality-default KS4_PARAMS — clustering
    parameters are never reduced.  `final_attempt=True` is passed so a
    persistent OOM here is finally recorded as `failed` (with a "re-run
    when more VRAM is available" message) rather than deferred again,
    guaranteeing the pass terminates.

    `all_results` is mutated in place: deferred entries are replaced with the
    new outcome (`completed` or `failed`).
    """
    deferred_idx = [
        i for i, r in enumerate(all_results)
        if r.get("status") == "oom_deferred" and r.get("_retry_ctx")
    ]
    if not deferred_idx:
        return

    console.print()
    console.rule("[bold yellow]Cross-session OOM retry pass[/bold yellow]")
    log.info("")
    log.info("─" * 78)
    log.info(f"Cross-session OOM retry pass — {len(deferred_idx)} shank(s) still deferred")
    log.info("─" * 78)

    for n, idx in enumerate(deferred_idx, start=1):
        r   = all_results[idx]
        ctx = r["_retry_ctx"]
        sid = r["shank"]
        sname_short = r["session_name"].replace("LUMS0013_luminose_hf_goNogo_", "")

        gpu_idx, free_gib, total_gib = _pick_gpu_with_most_free_vram()
        # Per-GPU target: return to within tolerance of the startup baseline
        # for *this* GPU.  Falls back to (total - 0.5 GiB) if for some reason
        # the picked GPU wasn't in the baseline dict (shouldn't happen).
        baseline = gpu_free_baseline_gib.get(gpu_idx, total_gib - 0.5)
        min_free_target = max(0.0, baseline - CROSS_SESSION_VRAM_TOLERANCE_GIB)
        clog(
            f"  [cyan]Retry {n}/{len(deferred_idx)}[/cyan]  ·  "
            f"{sname_short} / shank {sid}  →  picked GPU {gpu_idx} "
            f"[dim]({free_gib:.1f}/{total_gib:.1f} GiB free, "
            f"target ≥ {min_free_target:.1f} GiB)[/dim]",
            log,
            file_msg=f"  Retry {n}/{len(deferred_idx)}: {r['session_name']} / shank {sid} "
            f"on GPU {gpu_idx} ({free_gib:.1f}/{total_gib:.1f} GiB free, "
            f"target ≥ {min_free_target:.1f} GiB; baseline {baseline:.1f} GiB)",
        )
        free_gib = wait_for_vram(
            gpu_idx, min_free_target, log,
            timeout_s=CROSS_SESSION_VRAM_WAIT_S,
        )
        clog(
            f"    [dim]VRAM ready: {free_gib:.1f} GiB free on GPU {gpu_idx}[/dim]",
            log, file_msg=f"  VRAM ready: {free_gib:.1f} GiB free on GPU {gpu_idx}",
        )

        new_summary = sort_shank(
            shank_id=sid,
            shank_rec=ctx["shank_rec"],
            bad_info=ctx["bad_info"],
            output_dir=ctx["output_dir"],
            session_name=ctx["session_name"],
            dry_run=ctx["dry_run"],
            overwrite=True,
            log=log,
            gpu_idx=gpu_idx,
            final_attempt=True,
        )
        # Don't carry the retry context past this point: it pins recording
        # references and we're done with them.
        new_summary.pop("_retry_ctx", None)
        all_results[idx] = new_summary


# ── Session / stream discovery ─────────────────────────────────────────────────

def discover_sessions(
    npx_root: Path,
    animal: str,
    session_filters: list[str] | None = None,
    *,
    path_is_shared: bool = False,
) -> list[dict]:
    """
    Walk `npx_root`, return one dict per Neuropixels stream belonging to
    `animal`.  Discovers the PXI slot name dynamically (it differs between
    sessions).

    When `path_is_shared` is True (the config's raw_data_path template did
    not contain `{animal}`), restricts to session folders whose name starts
    with `f"{animal}_"` so multi-animal configs don't re-process the same
    sessions under each animal.

    `session_filters`: optional list of rules; each rule is either a
    `YYYY-MM-DD` date (substring match) or a full session folder name
    (exact match).  An empty or None list disables filtering.
    """
    jobs = []
    if not npx_root.exists():
        return jobs
    filters = session_filters or []
    for session_dir in sorted(npx_root.iterdir()):
        if not session_dir.is_dir():
            continue
        if path_is_shared and not (
            session_dir.name.startswith(f"{animal}_") or session_dir.name == animal
        ):
            continue
        if not session_matches(session_dir.name, filters):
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
                "animal":          animal,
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

_OOM_MARKERS = ("out of memory", "outofmemoryerror", "cuda oom", "cudamalloc")


def _looks_like_oom(text: str) -> bool:
    text = (text or "").lower()
    return any(marker in text for marker in _OOM_MARKERS)


def _sort_subprocess_target(rec_pickle: bytes, ks_out_str: str, params: dict, q) -> None:
    """Run Kilosort4 inside a freshly-spawned subprocess.

    Each subprocess gets its own CUDA context, so when it exits all GPU memory
    (including any fragmentation accumulated during the sort) is fully
    reclaimed.  The result — success or failure with an OOM flag — is sent back
    via a multiprocessing.Queue.
    """
    # spawn() inherits parent env vars on Linux but be explicit so the
    # subprocess is robust to being launched in other contexts too.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import traceback as _tb
    try:
        import spikeinterface.core as _si
        import spikeinterface.sorters as _ss
        # Single-threaded I/O inside the sort subprocess: extra loky workers
        # would each create their own CUDA context and steal VRAM from KS4.
        _si.set_global_job_kwargs(n_jobs=1, chunk_duration="1s", progress_bar=True)
        rec = pickle.loads(rec_pickle)
        sorting = _ss.run_sorter(
            "kilosort4",
            rec,
            folder=ks_out_str,
            remove_existing_folder=True,
            verbose=True,
            **params,
        )
        q.put({"status": "ok", "n_units": len(sorting.get_unit_ids())})
    except BaseException as exc:
        tb_str = _tb.format_exc()
        is_oom = _looks_like_oom(f"{type(exc).__name__} {exc} {tb_str}")
        q.put({
            "status":    "oom" if is_oom else "fail",
            "error":     f"{type(exc).__name__}: {exc}",
            "traceback": tb_str,
        })


def _run_sorter_isolated(
    rec: si.BaseRecording,
    ks_out: Path,
    params: dict,
    gpu_idx: int,
) -> dict:
    """Spawn a subprocess pinned to one physical GPU and run Kilosort4 inside.

    The child sees only the assigned GPU (via CUDA_VISIBLE_DEVICES set in the
    parent at spawn time).  `torch_device="cuda"` therefore routes to that
    GPU and "cuda:0" inside the child means the same physical device.

    Returned dict keys:
      status:    "ok" | "oom" | "fail"
      n_units:   set on success
      error:     short error message on failure
      traceback: full traceback string on failure
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    rec_pickle = pickle.dumps(rec)
    proc = ctx.Process(
        target=_sort_subprocess_target,
        args=(rec_pickle, str(ks_out), params, q),
    )

    # Spawn captures the parent's env at the moment Process.start() is called.
    # Lock so concurrent threads pinning to different GPUs don't clobber each
    # other's CUDA_VISIBLE_DEVICES between the set and the start.  The lock
    # is released before .join() so the (long-running) sort does not block
    # other shanks from being spawned.
    with _SPAWN_LOCK:
        prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        try:
            proc.start()
        finally:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd

    proc.join()

    try:
        return q.get_nowait()
    except _queue.Empty:
        return {
            "status":    "fail",
            "error":     f"sort subprocess exited (code={proc.exitcode}) without returning a result",
            "traceback": "",
        }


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
    gpu_idx: int,
    final_attempt: bool = False,
) -> dict:
    """
    Sort one shank with Kilosort4 on the GPU specified by `gpu_idx`:
      1. Skip if output exists (--overwrite to force).
      2. Drop bad channels; abort if fewer than 10 good channels remain.
      3. Write bad_channels.json.
      4. Log available VRAM on the assigned GPU, then run Kilosort4 in an
         isolated subprocess pinned to that GPU via CUDA_VISIBLE_DEVICES.
         The sort always runs at KS4's recommended clustering quality
         defaults; clustering parameters are never lowered to fit a small
         card.

    On CUDA OOM:
      - `final_attempt=False` (default — first / parallel / serial pass):
        mark the shank `oom_deferred` so a later pass with more free VRAM
        can retry it at the same quality defaults.  No in-attempt retry
        and no quality reduction.
      - `final_attempt=True` (cross-session retry pass): mark `failed`.
        At that point every other shank in the run has finished and the
        cross-session pass already waited for VRAM to free, so a
        persistent OOM means the GPU genuinely cannot fit this shank at
        quality defaults — the failure message asks the user to re-run
        with more VRAM available.
    Non-OOM exceptions are always recorded as `failed` immediately
    regardless of `final_attempt`.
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

    # Query the assigned GPU's free VRAM before spawning, so we can warn if a
    # foreign process is squatting on it.  Each subprocess gets its own CUDA
    # context, fully reclaimed when the subprocess exits.
    free_vram, total_vram = torch.cuda.mem_get_info(device=gpu_idx)

    if free_vram < 7e9:
        clog(
            f"      [yellow]WARN[/yellow] Shank {shank_id} (GPU {gpu_idx})  →  "
            f"only {free_vram/1e9:.1f} GiB VRAM free — another process may be using the GPU",
            log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): WARNING — only {free_vram/1e9:.1f} GiB free before sort",
            level="warning",
        )

    clog(
        f"      [cyan]RUN[/cyan]  Shank {shank_id} on GPU {gpu_idx}  →  {n_good} channels  "
        f"[dim](VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free)[/dim]",
        log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): starting Kilosort4 on {n_good} channels "
        f"(VRAM {free_vram/1e9:.1f}/{total_vram/1e9:.1f} GiB free)",
    )

    # Single attempt at quality defaults.  No in-attempt retry tiers — if
    # this OOMs, we defer the shank and retry it later (when more VRAM has
    # freed up) at the *same* quality defaults rather than degrading
    # clustering parameters to fit the current memory pressure.
    result = _run_sorter_isolated(shank_clean, ks_out, KS4_PARAMS, gpu_idx)

    if result["status"] == "ok":
        n_units = result["n_units"]
        clog(
            f"      [green]DONE[/green] Shank {shank_id} (GPU {gpu_idx})  →  [bold]{n_units} units[/bold]",
            log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): completed — {n_units} units",
        )
        summary["status"] = "completed"
        summary["n_units"] = n_units
    elif result["status"] == "oom" and not final_attempt:
        # Other parts of the run (parallel siblings, the parent CUDA
        # context, future sessions, foreign processes) may still be
        # holding VRAM on the GPU set.  Defer the shank — first to the
        # within-session serial retry, then if still failing to the
        # cross-session retry pass after every other shank in the run
        # has finished and the GPU is at its maximum free VRAM.  The
        # retry uses the same KS4_PARAMS — quality is never reduced.
        err = result.get("error", "CUDA OOM at quality defaults")
        clog(
            f"      [yellow]DEFER[/yellow] Shank {shank_id} (GPU {gpu_idx})  →  "
            f"OOM at quality defaults; deferred for retry once VRAM is free",
            log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): DEFERRED — CUDA OOM at quality "
            f"defaults, queued for retry once VRAM is available",
            level="warning",
        )
        if result.get("traceback"):
            log.warning("Full traceback (deferred):\n%s", result["traceback"])
        summary["status"] = "oom_deferred"
        summary["error"]  = err
        # Stash everything needed to retry without re-loading the session.
        # The shank_rec object is lazy (no copy of the underlying ~50 GB
        # binary), so keeping the reference is cheap.
        summary["_retry_ctx"] = {
            "shank_rec":    shank_rec,
            "bad_info":     bad_info,
            "output_dir":   output_dir,
            "session_name": session_name,
            "dry_run":      dry_run,
        }
    elif result["status"] == "oom":
        # final_attempt=True — every prior pass and the cross-session
        # VRAM wait already gave this shank its best shot at quality
        # defaults.  A persistent OOM here means the GPU genuinely cannot
        # fit the shank at quality defaults; record `failed` rather than
        # silently degrading clustering quality.
        err = result.get("error", "CUDA OOM at quality defaults")
        clog(
            f"      [red]FAIL[/red] Shank {shank_id} (GPU {gpu_idx})  →  "
            f"OOM at quality defaults — re-run with more free VRAM (or on a bigger GPU)",
            log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): FAILED — CUDA OOM persists at quality "
            f"defaults; re-run when more VRAM is available or use a bigger GPU "
            f"(quality is never reduced by this pipeline)",
            level="error",
        )
        if result.get("traceback"):
            log.error("Full traceback:\n%s", result["traceback"])
        summary["status"] = "failed"
        summary["error"]  = err
    else:
        err = result.get("error", "unknown error")
        clog(
            f"      [red]FAIL[/red] Shank {shank_id} (GPU {gpu_idx})  →  {err}",
            log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): FAILED — {err}",
            level="error",
        )
        if result.get("traceback"):
            log.error("Full traceback:\n%s", result["traceback"])
        summary["status"] = "failed"
        summary["error"]  = err

    return summary


# ── Per-session pipeline ───────────────────────────────────────────────────────

def run_session(
    job: dict,
    output_root: Path,
    dry_run: bool,
    overwrite: bool,
    log: logging.Logger,
    gpu_pool: GpuSlotPool,
) -> list[dict]:
    """
    Full pipeline for one recording session:
      1. Load the Open Ephys binary recording.
      2. Apply phase_shift correction.
      3. Detect bad channels per shank.
      4. Sort each shank with Kilosort4 (in parallel across `gpu_pool` slots).
      5. Write preprocessing_report.json.

    `output_root` is the per-animal kilosort output root (resolved by
    `PipelineConfig.output_for(animal)`).

    A session-level file lock (.sort.lock) prevents two script instances from
    sorting the same session concurrently.  Concurrent script-level instances
    on the same GPU set would compete for VRAM and cause OOM during clustering;
    within a single instance, the GpuSlotPool serializes shanks per GPU.
    """
    session_name  = job["session_name"]
    record_node   = job["record_node_dir"]
    stream_name   = job["stream_name"]
    stream_folder = job["stream_folder"]

    session_out = output_root / session_name / stream_folder
    session_out.mkdir(parents=True, exist_ok=True)

    # ── Session lock ──────────────────────────────────────────────
    lock_file = session_out / ".sort.lock"
    if lock_file.exists():
        try:
            existing_pid = int(lock_file.read_text().strip())
            if Path(f"/proc/{existing_pid}").exists():
                clog(
                    f"  [red]SKIP[/red] {session_name} already being sorted by "
                    f"PID {existing_pid}.  Run only one instance per GPU set.",
                    log, file_msg=f"  Session {session_name}: skipped — already running (PID {existing_pid})",
                    level="warning",
                )
                return []
        except Exception:
            pass
        lock_file.unlink(missing_ok=True)

    lock_file.write_text(str(os.getpid()))

    try:
        return _sort_session(job, session_out, dry_run, overwrite, log, gpu_pool)
    finally:
        lock_file.unlink(missing_ok=True)


def _sort_session(
    job: dict,
    session_out: Path,
    dry_run: bool,
    overwrite: bool,
    log: logging.Logger,
    gpu_pool: GpuSlotPool,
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
    # Shanks are dispatched to GPU slots from `gpu_pool`.  With one slot per
    # GPU (default), all shanks of a session can run concurrently when
    # multiple GPUs are present; on a single-GPU machine they serialize.
    shank_recs    = rec_ps.split_by("group")
    all_shank_ids = sorted(shank_recs.keys(), key=lambda x: int(x))

    def _run_one_shank(shank_id) -> dict:
        bad_info = bad_by_shank.get(
            str(shank_id),
            {"n_total": 96, "n_bad": 0, "method": "coherence+psd", "channels": {}},
        )
        shank_out = session_out / f"shank{shank_id}"
        gpu_idx = gpu_pool.acquire()
        try:
            return sort_shank(
                shank_id=str(shank_id),
                shank_rec=shank_recs[shank_id],
                bad_info=bad_info,
                output_dir=shank_out,
                session_name=session_name,
                dry_run=dry_run,
                overwrite=overwrite,
                log=log,
                gpu_idx=gpu_idx,
            )
        finally:
            gpu_pool.release(gpu_idx)

    n_workers = min(len(all_shank_ids), gpu_pool.size)
    session_summaries: list[dict] = []
    with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="shank") as exe:
        futures = {exe.submit(_run_one_shank, sid): sid for sid in all_shank_ids}
        for fut in as_completed(futures):
            session_summaries.append(fut.result())

    # ── Within-session deferred OOM retry pass ────────────────────
    # Any shank that OOMed during the parallel pass is now retried serially
    # (one-at-a-time, with the ThreadPoolExecutor already joined so all GPU
    # slots are released).  Each retry runs at the *same* KS4 quality
    # defaults — only the timing changes, not the parameters — but with the
    # full per-GPU VRAM available, no contention from peer shanks.
    # `final_attempt=False`: if this retry also OOMs, the shank stays
    # `oom_deferred` and gets one more chance in the cross-session retry
    # pass at the very end of `main()`, where the entire run is idle and
    # free VRAM is at its absolute maximum.
    deferred = [r for r in session_summaries if r.get("status") == "oom_deferred"]
    if deferred:
        deferred_ids = ", ".join(r["shank"] for r in deferred)
        clog(
            f"    [yellow]Deferred retry:[/yellow] {len(deferred)} shank(s) "
            f"[{deferred_ids}] OOMed in parallel pass — retrying serially with "
            f"full per-GPU VRAM …",
            log,
            file_msg=f"  Deferred retry: {len(deferred)} OOM shank(s) [{deferred_ids}] "
            f"— retrying serially with full per-GPU VRAM",
        )
        for r in deferred:
            sid_str = r["shank"]
            sid = next(s for s in all_shank_ids if str(s) == sid_str)
            bad_info = bad_by_shank.get(
                sid_str,
                {"n_total": 96, "n_bad": 0, "method": "coherence+psd", "channels": {}},
            )
            shank_out = session_out / f"shank{sid}"
            gpu_idx = gpu_pool.acquire()
            try:
                # Pass overwrite=True because the deferred shank's output
                # folder contains an incomplete sort from the failed parallel
                # attempt; without this _sort_complete() would still report
                # False (no spike_times.npy) but a leftover folder would
                # block run_sorter.  The KS4 wrapper handles the cleanup
                # via remove_existing_folder=True (set in the spawn target).
                new_summary = sort_shank(
                    shank_id=sid_str,
                    shank_rec=shank_recs[sid],
                    bad_info=bad_info,
                    output_dir=shank_out,
                    session_name=session_name,
                    dry_run=dry_run,
                    overwrite=True,
                    log=log,
                    gpu_idx=gpu_idx,
                    final_attempt=False,
                )
            finally:
                gpu_pool.release(gpu_idx)
            for i, s in enumerate(session_summaries):
                if s["shank"] == sid_str:
                    session_summaries[i] = new_summary
                    break

    # Restore session-order ordering for the summary report
    session_summaries.sort(key=lambda r: int(r["shank"]))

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
        # Defensive: oom_deferred should be replaced by 'completed' or
        # 'failed' before the summary is printed; if it isn't, surface it.
        "oom_deferred":            ("[bold red]  OOM (deferred)[/bold red]", "OOM (deferred)"),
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


# ── End-of-run failure guidance ────────────────────────────────────────────────

def print_failure_guidance(
    all_results: list[dict],
    cfg: PipelineConfig,
    log: logging.Logger,
) -> None:
    """If any shanks ended in `failed`, print a prominent panel telling the
    user how to recover.  Tone depends on `cfg.slurm` — local users are
    pointed at bigger GPUs / SWC HPC; cluster users at larger-VRAM partitions."""
    failed = [r for r in all_results if r["status"] == "failed"]
    if not failed:
        return

    failed_lines = "\n".join(
        f"  • [dim]{r['session_name']}[/dim] / shank [bold]{r['shank']}[/bold]: "
        f"{((r.get('error') or 'failed').splitlines() or ['failed'])[0][:120]}"
        for r in failed
    )

    if cfg.slurm:
        body = (
            f"[bold red]{len(failed)} shank(s) failed[/bold red] on the "
            f"allocated GPU at quality defaults.\n"
            f"[dim]Quality is never reduced by this pipeline — clustering "
            f"parameters stay at Kilosort4's recommended settings.[/dim]\n\n"
            f"{failed_lines}\n\n"
            f"[bold]Next step on SWC HPC:[/bold]\n"
            f"  Re-submit the failed sessions on a larger-VRAM GPU partition.  "
            f"Edit the SBATCH header in\n"
            f"  [dim]slurm/run_kilosort_array.sbatch[/dim] to request a bigger "
            f"card (e.g. an A100 80 GiB),\n"
            f"  then re-submit only the failed array indices."
        )
        title  = "[bold]Failed shanks need a bigger GPU partition[/bold]"
        border = "red"
    else:
        body = (
            f"[bold red]{len(failed)} shank(s) failed[/bold red] on this local "
            f"machine at Kilosort4's quality defaults.\n"
            f"[dim]Quality is never reduced by this pipeline — clustering "
            f"parameters stay at Kilosort4's recommended settings, even when "
            f"VRAM is tight.[/dim]\n\n"
            f"{failed_lines}\n\n"
            f"[bold]Next steps:[/bold]\n"
            f"  1. Make sure no other process holds VRAM "
            f"([dim]nvidia-smi[/dim]) and re-run with [cyan]--overwrite[/cyan].\n"
            f"  2. If the local GPU is genuinely too small, re-run on a "
            f"workstation with a larger GPU\n"
            f"     ([dim]≥16 GiB total VRAM[/dim] is the safe threshold for "
            f"Kilosort4 clustering at quality defaults), OR\n"
            f"  3. Submit the run to the SWC HPC cluster — see "
            f"[dim]slurm/README.md[/dim] and set [cyan]slurm: true[/cyan] in "
            f"your config."
        )
        title  = "[bold]Failed shanks need a bigger GPU or the SWC HPC[/bold]"
        border = "yellow"

    console.print()
    console.print(Panel(body, title=title, border_style=border, padding=(0, 2)))
    log.warning("─" * 78)
    log.warning(f"{len(failed)} shank(s) failed (slurm={cfg.slurm}); see end-of-run panel.")
    for r in failed:
        log.warning(
            f"  FAILED  {r['session_name']} / shank {r['shank']}: "
            f"{r.get('error') or 'failed'}"
        )


# ── Entry point ────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kilosort4 spike sorting pipeline (config-driven, multi-animal)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python 01_run_kilosort4.py -f config.yml --dry-run\n"
            "  python 01_run_kilosort4.py -f config.yml\n"
            "  python 01_run_kilosort4.py -f config.yml --animal LUMS0013\n"
            "  python 01_run_kilosort4.py -f config.yml --session LUMS0013_..._11-32-31\n"
            "  python 01_run_kilosort4.py -f config.yml --overwrite\n"
            "  python 01_run_kilosort4.py -f config.yml --list-tasks   # SLURM enumeration\n"
        ),
    )
    parser.add_argument("-f", "--file", "--config", required=True, dest="config_file",
        metavar="PATH",
        help="Path to YAML/JSON config (animals, paths, slurm flag).  See config.example.yml.")
    parser.add_argument("--dry-run", action="store_true",
        help="Preprocessing and bad-channel detection only; skip Kilosort4.")
    parser.add_argument("--overwrite", action="store_true",
        help="Re-sort shanks that already have a completed kilosort4/ output.")
    parser.add_argument("--animal", default=None, metavar="ANIMAL_ID",
        help="Sort only this animal (must appear in config.animals).  Default: all animals.")
    parser.add_argument("--session", default=None, metavar="SESSION_NAME",
        help="Sort only this session folder (exact name).  Overrides "
             "config.sessions if both are set.  For multi-session filters "
             "or filtering by date, use the `sessions:` list in the config.")
    parser.add_argument("--max-parallel", type=int, default=None, metavar="N",
        help="Override config.max_parallel.  0 = auto (one slot per detected GPU when "
             "total VRAM ≥ 16 GiB, else single slot pinned to the GPU with most free "
             "VRAM); N > 0 = user override (round-robined across GPUs).")
    parser.add_argument("--list-tasks", action="store_true",
        help="Print one '<animal>/<session>' pair per line on stdout, then exit.  "
             "Used by SLURM array sbatch to enumerate tasks.")
    return parser


def main():
    args = _build_arg_parser().parse_args()
    cfg  = load_config(args.config_file)

    # Validate --animal filter against config.
    if args.animal and args.animal not in cfg.animals:
        raise SystemExit(
            f"--animal {args.animal!r} not in config.animals "
            f"({', '.join(cfg.animals)})"
        )
    animals_to_run = [args.animal] if args.animal else list(cfg.animals)

    # Effective max_parallel: CLI overrides config.
    max_parallel = args.max_parallel if args.max_parallel is not None else cfg.max_parallel

    # Effective session filter: CLI --session is a single-rule exact match
    # and overrides cfg.sessions entirely.  Otherwise the config filter
    # (dates and/or full names) applies; empty list = no filter.
    effective_session_filters = [args.session] if args.session else list(cfg.sessions)

    # ── --list-tasks: enumerate (animal, session) pairs and exit ─────────
    # No CUDA / log-file setup; this is purely metadata for SLURM sbatch.
    if args.list_tasks:
        for animal in animals_to_run:
            jobs = discover_sessions(
                cfg.raw_for(animal), animal,
                session_filters=effective_session_filters,
                path_is_shared=cfg.path_is_shared,
            )
            seen = set()
            for j in jobs:
                if j["session_name"] in seen:
                    continue
                seen.add(j["session_name"])
                print(f"{animal}/{j['session_name']}")
        return

    # Parallel chunk I/O for parent-side preprocessing (bad channel detection,
    # recording reads).  Each sort subprocess sets its own n_jobs=1 internally.
    si.set_global_job_kwargs(n_jobs=_N_IO_JOBS, chunk_duration="1s", progress_bar=True)

    if not torch.cuda.is_available():
        console.print(Panel(
            "[bold red]CUDA not available — aborting.[/bold red]\n"
            "Kilosort4 requires an NVIDIA GPU with CUDA.\n"
            "Run [bold]00_check_environment.py[/bold] to diagnose.",
            border_style="red",
        ))
        sys.exit(1)

    gpus = detect_gpus()
    cuda_ver = torch.version.cuda
    gpu_pool, pool_policy_note = build_gpu_pool(max_parallel)

    # Per-GPU baseline of free VRAM at startup, before any sort has run.
    # Used by the cross-session OOM retry pass to decide when a GPU is
    # "as free as it's going to get" — much more realistic than a fixed
    # percentage of total VRAM, since it naturally accounts for whatever
    # display server / browser / driver scratch is consuming VRAM on
    # this host.
    gpu_free_baseline_gib = {g["index"]: g["free_gib"] for g in gpus}

    # Discover all jobs across selected animals.  Done before opening the
    # log file so we can fail fast (and not leave an empty log) if no
    # sessions match.
    all_jobs: list[dict] = []
    for animal in animals_to_run:
        animal_jobs = discover_sessions(
            cfg.raw_for(animal), animal,
            session_filters=effective_session_filters,
            path_is_shared=cfg.path_is_shared,
        )
        if not animal_jobs:
            console.print(
                f"[yellow]No Neuropixels sessions found for "
                f"[bold]{animal}[/bold] under {cfg.raw_for(animal)}[/yellow]"
            )
        all_jobs.extend(animal_jobs)

    if not all_jobs:
        console.print(
            f"[red]No Neuropixels sessions found for any animal in {cfg.config_path}[/red]"
        )
        sys.exit(1)

    # Logs go under the first selected animal's output_path/logs.  The log
    # captures the entire multi-animal run; pinning to the first animal is
    # an arbitrary but reproducible choice that reuses the existing layout.
    first_animal = animals_to_run[0]
    logs_dir = cfg.output_for(first_animal) / "logs"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = logs_dir / f"run_kilosort4_{timestamp}.log"
    log       = setup_file_logger(log_file)

    n_shanks_total = len(all_jobs) * 4
    mode_tag = "DRY RUN — preprocessing only" if args.dry_run else "FULL SORT"
    if args.overwrite:
        mode_tag += " + overwrite"
    env_tag = "SWC HPC (slurm)" if cfg.slurm else "local"

    import spikeinterface
    from kilosort import __version__ as ks_ver

    gpu_lines = "\n".join(
        f"GPU {g['index']}: [cyan]{g['name']}[/cyan]  ·  "
        f"VRAM {g['free_gib']:.1f}/{g['total_gib']:.1f} GiB free"
        for g in gpus
    )
    pool_summary = (
        f"{gpu_pool.size} concurrent shank slot(s) across "
        f"{len(gpu_pool.gpu_indices)} GPU(s) "
        f"[{', '.join(str(i) for i in gpu_pool.gpu_indices)}]"
    )
    animals_summary = ", ".join(animals_to_run)
    console.print(Panel(
        f"[bold white]Kilosort4 Spike Sorting Pipeline[/bold white]  ·  "
        f"animals: [cyan]{animals_summary}[/cyan]  ·  env: [cyan]{env_tag}[/cyan]\n"
        f"NP2.0 (4-shank, 384 ch)  ·  SpikeInterface {spikeinterface.__version__}  ·  "
        f"Kilosort4 {ks_ver}  ·  CUDA {cuda_ver}\n"
        f"{gpu_lines}\n"
        f"Parallelism: {pool_summary}\n"
        f"[dim]{pool_policy_note}[/dim]",
        border_style="cyan",
        padding=(0, 2),
    ))
    console.print(f"  [bold]Config :[/bold]  [dim]{cfg.config_path}[/dim]")
    console.print(f"  [bold]Mode   :[/bold]  {mode_tag}")
    console.print(f"  [bold]Jobs   :[/bold]  {len(all_jobs)} session-stream(s)  ×  4 shanks  =  {n_shanks_total} sort jobs")
    console.print(f"  [bold]Log    :[/bold]  [dim]{log_file}[/dim]")

    log.info("=" * 78)
    log.info(f"Kilosort4 Pipeline  —  animals: {animals_summary}  ·  env: {env_tag}")
    log.info(f"Config  : {cfg.config_path}")
    log.info(f"Mode    : {mode_tag}")
    log.info(f"CUDA    : {cuda_ver}")
    for g in gpus:
        log.info(f"GPU {g['index']}  : {g['name']} | VRAM {g['free_gib']:.1f}/{g['total_gib']:.1f} GiB free")
    log.info(f"Pool    : {pool_summary}")
    log.info(f"Policy  : {pool_policy_note}")
    log.info(f"Jobs    : {len(all_jobs)} session-stream(s), {n_shanks_total} sort jobs")
    log.info(f"Log     : {log_file}")
    log.info("=" * 78)

    for j in all_jobs:
        console.print(
            f"         [dim]·[/dim] [cyan]{j['animal']}[/cyan]  /  "
            f"{j['session_name']}  /  {j['stream_name']}"
        )
        log.info(f"  {j['animal']}  /  {j['session_name']}  /  {j['stream_name']}")

    all_results: list[dict] = []
    for idx, job in enumerate(all_jobs, 1):
        short = job["session_name"].replace(f"{job['animal']}_", "")
        console.print()
        console.rule(
            f"[bold cyan]Job {idx}/{len(all_jobs)}  ·  "
            f"{job['animal']}  ·  {short}[/bold cyan]"
        )
        log.info("")
        log.info(f"{'─' * 78}")
        log.info(f"Job {idx}/{len(all_jobs)}: {job['animal']} / {job['session_name']}")
        log.info(f"{'─' * 78}")

        try:
            results = run_session(
                job,
                output_root=cfg.output_for(job["animal"]),
                dry_run=args.dry_run,
                overwrite=args.overwrite,
                log=log,
                gpu_pool=gpu_pool,
            )
            all_results.extend(results)
        except Exception as exc:
            console.print(f"  [bold red]SESSION FAILED:[/bold red] {exc}")
            log.exception(f"Session {job['session_name']} failed with unhandled exception")

    # Final cross-session OOM retry pass: every other shank in the run is
    # now done, every sort subprocess has exited, and free VRAM is at its
    # absolute maximum.  Any shank still marked `oom_deferred` gets one
    # last serial attempt at quality defaults on whichever GPU has the
    # most free VRAM (after waiting up to CROSS_SESSION_VRAM_WAIT_S for
    # the card to free up).
    cross_session_oom_retry(all_results, log, gpu_free_baseline_gib)

    # Drop transient retry contexts (still present on entries that never
    # OOMed but had their _retry_ctx set, or in case some path missed it).
    for r in all_results:
        r.pop("_retry_ctx", None)

    console.print()
    console.rule("[bold]Done[/bold]")
    print_summary(all_results, log)
    print_failure_guidance(all_results, cfg, log)
    console.print(f"\n  [dim]Log saved → {log_file}[/dim]")
    log.info(f"Log saved: {log_file}")


if __name__ == "__main__":
    main()
