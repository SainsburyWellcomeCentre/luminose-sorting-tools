#!/usr/bin/env python3
"""
Kilosort4 spike sorting for multi-shank Neuropixels Open Ephys recordings.

Per session: load → phase_shift → per-shank bad-channel detection → one
Kilosort4 sort per shank, each in a freshly spawned subprocess pinned to one
GPU. Design and invariants: docs/architecture.md, docs/development.md.
Usage: README.md, or `python 01_run_kilosort4.py --help`.

Exit codes: 0 ok · 1 setup error · 3 at least one shank ended `failed`.
"""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import logging
import math
import multiprocessing as mp
import pickle
import queue as _queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import pipeline_config as pc
from pipeline_config import GIB, PipelineConfig, fmt_gib, load_config

# Heavy modules (torch, numpy, spikeinterface) are imported by
# _import_heavy() so --list-tasks / --estimate-disk stay fast.
torch = np = si = se = sp = ss = None


def _import_heavy() -> None:
    global torch, np, si, se, sp, ss
    import numpy as _np
    import spikeinterface.core as _si
    import spikeinterface.extractors as _se
    import spikeinterface.preprocessing as _sp
    import spikeinterface.sorters as _ss
    import torch as _torch
    torch, np, si, se, sp, ss = _torch, _np, _si, _se, _sp, _ss


# Cross-session OOM retry (Layer 2): wait up to this long for the GPU to get
# back within CROSS_SESSION_VRAM_TOLERANCE_GIB of its startup free VRAM.
CROSS_SESSION_VRAM_WAIT_S = 1800.0
CROSS_SESSION_VRAM_TOLERANCE_GIB = 0.3

console = Console()


# ── Logging ────────────────────────────────────────────────────────────────────

_LOG_FMT = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s", "%Y-%m-%d %H:%M:%S")


def setup_file_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ks4_pipeline")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(_LOG_FMT)
    logger.addHandler(fh)
    return logger


class session_log:
    """Context manager: also write the logger's output to a per-session file."""

    def __init__(self, log: logging.Logger, path: Path):
        self.log, self.path = log, path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handler = logging.FileHandler(self.path, mode="a", encoding="utf-8")
        self.handler.setFormatter(_LOG_FMT)
        self.log.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        self.log.removeHandler(self.handler)
        self.handler.close()


def clog(console_msg: str, log: logging.Logger, file_msg: str = None, level: str = "info") -> None:
    """Rich markup to the terminal, plain text to the log file."""
    getattr(log, level)(file_msg if file_msg is not None else console_msg)
    console.print(console_msg)


def run_tag() -> str:
    """Unique per process: simultaneous array tasks never share a log file."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        return f"{ts}_job{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    if os.environ.get("SLURM_JOB_ID"):
        return f"{ts}_job{os.environ['SLURM_JOB_ID']}"
    return f"{ts}_pid{os.getpid()}"


# ── Shutdown (SIGTERM, e.g. the SLURM time limit) ──────────────────────────────

# Set by the SIGTERM/SIGINT handler: no new write, wait or sort starts, and
# live sort processes are terminated so the session lock can be removed.
_SHUTDOWN = threading.Event()
_LIVE_PROCS: set = set()
_LIVE_LOCK = threading.Lock()


class ShutdownRequested(SystemExit):
    """Raised in the main thread by the signal handler, and in workers that
    notice the shutdown flag. Exit code 128 + signal (143 for SIGTERM)."""


def _terminate_live_sorts() -> None:
    with _LIVE_LOCK:
        procs = list(_LIVE_PROCS)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()


def _handle_signal(signum, _frame) -> None:
    if _SHUTDOWN.is_set():
        return
    _SHUTDOWN.set()
    _terminate_live_sorts()
    raise ShutdownRequested(128 + signum)


def _check_shutdown() -> None:
    if _SHUTDOWN.is_set():
        raise ShutdownRequested(143)


# ── GPU helpers ────────────────────────────────────────────────────────────────

# CUDA UUID per torch device index, filled by detect_gpus(). With it, free
# memory is read with nvidia-smi, so the main process never opens a CUDA
# context (that would hold ~0.3 GiB on every GPU for the whole run).
_GPU_UUIDS: dict[int, str] = {}


def _nvidia_smi_memory() -> dict[str, tuple[float, float]] | None:
    """{uuid: (free GiB, total GiB)} from nvidia-smi, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    mem = {}
    for line in out.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            mem[parts[0].lower().removeprefix("gpu-")] = (float(parts[1]) / 1024, float(parts[2]) / 1024)
        except ValueError:
            continue
    return mem


def gpu_free_total_gib(gpu_idx: int) -> tuple[float, float]:
    """Free and total memory of torch device `gpu_idx`, in GiB."""
    uuid = _GPU_UUIDS.get(gpu_idx)
    if uuid:
        mem = _nvidia_smi_memory()
        if mem and uuid in mem:
            return mem[uuid]
    free, total = torch.cuda.mem_get_info(device=gpu_idx)   # fallback: opens a context
    return free / GIB, total / GIB


def detect_gpus() -> list[dict]:
    """One dict per visible CUDA device: {index, name, total_gib, free_gib}."""
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)    # no CUDA context needed
        uuid = str(getattr(props, "uuid", "") or "").lower().removeprefix("gpu-")
        if uuid:
            _GPU_UUIDS[i] = uuid
        free, total = gpu_free_total_gib(i)
        out.append({"index": i, "name": props.name, "total_gib": total, "free_gib": free})
    return out


def child_visible_device(gpu_idx: int) -> str:
    """CUDA_VISIBLE_DEVICES value that shows a sort process our device
    `gpu_idx`. Device indices are relative to our own CUDA_VISIBLE_DEVICES
    (e.g. SLURM may set "2,3"), so map through it."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [x.strip() for x in visible.split(",") if x.strip()]
        if 0 <= gpu_idx < len(ids):
            return ids[gpu_idx]
    return str(gpu_idx)


def wait_for_vram(gpu_idx: int, min_free_gib: float, log: logging.Logger,
                  timeout_s: float, poll_interval_s: float = 15.0, free_fn=None) -> float:
    """Poll until `gpu_idx` has ≥ `min_free_gib` free or timeout; return free GiB."""
    free_fn = free_fn or (lambda i: gpu_free_total_gib(i)[0])
    deadline = time.monotonic() + timeout_s
    last_logged = -1.0
    while True:
        _check_shutdown()
        free_gib = free_fn(gpu_idx)
        if free_gib >= min_free_gib:
            return free_gib
        if time.monotonic() >= deadline:
            log.warning(f"  VRAM wait timeout on GPU {gpu_idx}: {free_gib:.1f} GiB free "
                        f"(target {min_free_gib:.1f} GiB); proceeding anyway")
            return free_gib
        if abs(free_gib - last_logged) >= 0.1:
            log.info(f"  Waiting for VRAM on GPU {gpu_idx}: {free_gib:.1f} GiB free, "
                     f"target {min_free_gib:.1f} GiB; sleeping {poll_interval_s:.0f}s")
            last_logged = free_gib
        _SHUTDOWN.wait(poll_interval_s)


class GpuBudgetPool:
    """Thread-safe GPU memory budget: GPU g runs at most `per_gpu[g]` sorts at
    once (each budgeted `vram_per_sort_gib`, see pc.plan_capacity).

    `acquire()` reserves a slot on the GPU with the most slots left. Kilosort4
    peaks late, so a live free-memory check at launch cannot see a running
    sibling's future peak: the budget is the admission rule. Only when none
    of our sorts is on that GPU is live memory checked too, and the sort waits
    (`wait_timeout_s`) while another program holds memory, instead of
    starting into an out-of-memory error.
    """

    def __init__(self, per_gpu: dict[int, int], log: logging.Logger | None = None,
                 vram_per_sort_gib: float = 0.0, baseline_gib: dict[int, float] | None = None,
                 wait_timeout_s: float = 0.0, poll_s: float = 15.0, free_fn=None):
        per_gpu = {g: n for g, n in per_gpu.items() if n > 0}
        if not per_gpu:
            raise ValueError("GpuBudgetPool needs at least one slot")
        self._cap = dict(per_gpu)
        self._used = {g: 0 for g in per_gpu}
        self._cv = threading.Condition()
        self._log = log or logging.getLogger("ks4_pipeline")
        self._budget = vram_per_sort_gib
        self._baseline = dict(baseline_gib or {})
        self._wait_timeout_s = wait_timeout_s
        self._poll_s = poll_s
        self._free_fn = free_fn

    @property
    def size(self) -> int:
        return sum(self._cap.values())

    @property
    def gpu_indices(self) -> list[int]:
        return list(self._cap)

    def capacity(self, gpu_idx: int) -> int:
        return self._cap.get(gpu_idx, 0)

    def in_use(self, gpu_idx: int) -> int:
        with self._cv:
            return self._used.get(gpu_idx, 0)

    def idle_target_gib(self, gpu_idx: int) -> float:
        """Live free memory an idle GPU needs before a sort starts: the
        budget, but never more than the GPU had free at start-up (a small GPU
        would otherwise wait forever)."""
        base = self._baseline.get(gpu_idx)
        if base is None:
            return self._budget
        return max(0.0, min(self._budget, base - CROSS_SESSION_VRAM_TOLERANCE_GIB))

    def acquire(self) -> int:
        with self._cv:
            while True:
                _check_shutdown()
                free_slots = {g: self._cap[g] - self._used[g] for g in self._cap
                              if self._used[g] < self._cap[g]}
                if free_slots:
                    g = max(free_slots, key=lambda i: (free_slots[i], -i))
                    was_idle = self._used[g] == 0
                    self._used[g] += 1
                    break
                self._cv.wait(timeout=1.0)
        if was_idle and self._free_fn is not None and self._budget > 0:
            try:
                wait_for_vram(g, self.idle_target_gib(g), self._log, self._wait_timeout_s,
                              self._poll_s, free_fn=self._free_fn)
            except BaseException:
                self.release(g)
                raise
        return g

    def release(self, gpu_idx: int) -> None:
        with self._cv:
            self._used[gpu_idx] -= 1
            self._cv.notify_all()


class GpuActivity:
    """Tracks overlapping sorts per GPU so an OOM can be classified as 'had a
    sibling on this GPU' (a serial retry can help) or not (decision 1)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active: dict[int, list[dict]] = {}

    def start(self, gpu_idx: int) -> dict:
        token = {"gpu": gpu_idx, "shared": False}
        with self._lock:
            peers = self._active.setdefault(gpu_idx, [])
            if peers:
                token["shared"] = True
                for t in peers:
                    t["shared"] = True
            peers.append(token)
        return token

    def stop(self, token: dict) -> None:
        with self._lock:
            peers = self._active.get(token["gpu"], [])
            self._active[token["gpu"]] = [t for t in peers if t is not token]


# Serializes Process.start() so the per-spawn CUDA_VISIBLE_DEVICES change is
# atomic with respect to peer threads spawning their own sorts.
_SPAWN_LOCK = threading.Lock()


def _pick_gpu_with_most_free_vram(gpu_indices: list[int] | None = None) -> tuple[int, float, float]:
    cands = gpu_indices or list(range(torch.cuda.device_count()))
    best = max(cands, key=lambda i: gpu_free_total_gib(i)[0])
    return (best, *gpu_free_total_gib(best))


# ── Run context ────────────────────────────────────────────────────────────────

@dataclass
class RunContext:
    cfg:          PipelineConfig
    log:          logging.Logger
    params:       dict                    # effective merged sorting params
    ks4_params:   dict                    # what is passed to run_sorter
    gpu_pool:     GpuBudgetPool
    baseline_gib: dict[int, float]        # startup free VRAM per GPU
    dry_run:      bool
    overwrite:    bool
    tag:          str
    provenance:   dict
    activity:     GpuActivity = field(default_factory=GpuActivity)
    cpus:         int = 1                 # CPUs this process may use
    threads_per_sort: int = 2             # torch CPU threads per sort process

    @property
    def min_good_channels(self) -> int:
        return int(self.params["preprocessing"].get("min_good_channels", 10))

    @property
    def chunk_duration(self) -> str:
        return self.params["spikeinterface"].get("chunk_duration", "1s")

    @property
    def stage_recording(self) -> bool:
        """Write recording.dat before taking a GPU slot (decision D9). Off when
        the user set `use_binary_file: false`: Kilosort4 then reads no file."""
        return self.ks4_params.get("use_binary_file", True) is not False


# ── Bad channel detection ──────────────────────────────────────────────────────

def detect_bad_channels_per_shank(rec_ps, ctx: RunContext) -> dict[str, dict]:
    """Per-shank detection on a band-passed copy; `rec_ps` itself goes to KS4
    unfiltered. Returns {shank_id: {n_total, n_bad, method, channels}}."""
    pp = ctx.params["preprocessing"]
    filt = pp.get("bad_channel_filter") or {}
    bc_kwargs = dict(pp.get("bad_channels") or {})
    method = bc_kwargs.get("method", "coherence+psd")
    rec_hpf = sp.bandpass_filter(rec_ps, freq_min=filt.get("freq_min", 300),
                                 freq_max=filt.get("freq_max", 9000))
    result = {}
    for shank_id, shank_rec in rec_hpf.split_by("group").items():
        ch_ids = shank_rec.get_channel_ids()
        n_total = len(ch_ids)
        bad_ids, labels = sp.detect_bad_channels(shank_rec, **bc_kwargs)
        label_by_id = dict(zip(ch_ids, labels))
        result[str(shank_id)] = {
            "n_total":  n_total,
            "n_bad":    len(bad_ids),
            "method":   method,
            "channels": {str(ch): str(label_by_id[ch]) for ch in bad_ids},
        }
        n_bad = len(bad_ids)
        ids_str = ", ".join(str(x) for x in bad_ids[:6])
        if n_bad > 6:
            ids_str += f"  [dim](+{n_bad - 6} more)[/dim]"
        filled = round(n_bad / n_total * 20)
        bar = "[red]" + "■" * filled + "[/red][dim]" + "□" * (20 - filled) + "[/dim]"
        clog(
            f"      Shank [bold]{shank_id}[/bold]  [{bar}] {n_bad:2d}/{n_total} "
            f"({n_bad / n_total * 100:>3.0f}%) bad"
            + (f"  ···  [dim]{ids_str}[/dim]" if n_bad else "  ···  [green]all good[/green]"),
            ctx.log,
            file_msg=f"    Shank {shank_id}: {n_bad}/{n_total} bad channels"
            + (f" — {', '.join(str(x) for x in bad_ids)}" if n_bad else " — none"),
        )
    return result


# ── Sorting subprocess ─────────────────────────────────────────────────────────

_OOM_MARKERS = ("out of memory", "outofmemoryerror", "cuda oom", "cudamalloc")


def _looks_like_oom(text: str) -> bool:
    text = (text or "").lower()
    return any(m in text for m in _OOM_MARKERS)


class _VramSampler(threading.Thread):
    """Samples this process's GPU memory every `interval_s`: with nvidia-smi
    (includes the CUDA context, so it is what a GPU must really have free)
    and torch's current reservation. Sampling is needed because Kilosort4
    resets torch's peak-memory statistics between its stages."""

    def __init__(self, interval_s: float = 2.0):
        super().__init__(daemon=True)
        self.interval_s, self._stop_evt = interval_s, threading.Event()
        self.peak_mib: float | None = None          # nvidia-smi, whole process
        self.peak_torch_gib: float | None = None    # torch.cuda.memory_reserved()
        self._pid = str(os.getpid())
        self._smi = True

    def _sample_torch(self) -> None:
        torch_mod = sys.modules.get("torch")
        try:
            if torch_mod is not None and torch_mod.cuda.is_initialized():
                gib = torch_mod.cuda.memory_reserved() / GIB
                self.peak_torch_gib = gib if self.peak_torch_gib is None else max(self.peak_torch_gib, gib)
        except Exception:
            pass

    def run(self) -> None:
        while not self._stop_evt.wait(self.interval_s):
            self._sample_torch()
            if self._smi:
                self._sample_smi()

    def _sample_smi(self) -> None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
        except (OSError, subprocess.SubprocessError):
            self._smi = False
            return
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == self._pid:
                try:
                    mib = float(parts[1])
                except ValueError:
                    continue
                self.peak_mib = mib if self.peak_mib is None else max(self.peak_mib, mib)

    def stop(self) -> None:
        self._stop_evt.set()


# CUDA context + allocator overhead added to torch's own peak when nvidia-smi
# per-process numbers are unavailable (measured ≈ 0.5 GiB, docs/benchmarks.md).
CUDA_CONTEXT_EST_GIB = 0.5


def _sort_subprocess_target(rec_pickle: bytes, ks_out_str: str, params: dict,
                            chunk_duration: str, n_threads: int, q) -> None:
    """Run Kilosort4 in a spawned child; its CUDA context dies with it."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import resource
    import traceback as _tb
    sampler = _VramSampler()
    sampler.start()
    t0 = time.monotonic()
    result: dict
    try:
        import torch as _torch
        # One Kilosort4 process is mostly single-threaded Python; cap torch's
        # CPU threads so concurrent sorts don't oversubscribe the CPUs.
        _torch.set_num_threads(max(1, int(n_threads)))
        import spikeinterface.core as _si
        import spikeinterface.sorters as _ss
        # n_jobs=1: extra workers would each open a CUDA context and steal VRAM.
        _si.set_global_job_kwargs(n_jobs=1, chunk_duration=chunk_duration, progress_bar=True)
        rec = pickle.loads(rec_pickle)
        sorting = _ss.run_sorter("kilosort4", rec, folder=ks_out_str,
                                 remove_existing_folder=True, verbose=True, **params)
        result = {"status": "ok", "n_units": len(sorting.get_unit_ids())}
    except BaseException as exc:
        tb_str = _tb.format_exc()
        result = {
            "status":    "oom" if _looks_like_oom(f"{type(exc).__name__} {exc} {tb_str}") else "fail",
            "error":     f"{type(exc).__name__}: {exc}",
            "traceback": tb_str,
        }
    sampler.stop()
    result["sort_s"] = round(time.monotonic() - t0, 1)
    result["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 2)
    sampler._sample_torch()
    torch_peak = sampler.peak_torch_gib
    if torch_peak is not None:
        result["peak_torch_reserved_gib"] = round(torch_peak, 2)
    if sampler.peak_mib is not None:
        result["peak_vram_gib"] = round(sampler.peak_mib / 1024, 2)
        result["peak_vram_source"] = "nvidia-smi"
    elif torch_peak is not None:
        result["peak_vram_gib"] = round(torch_peak + CUDA_CONTEXT_EST_GIB, 2)
        result["peak_vram_source"] = f"torch reserved (sampled) + {CUDA_CONTEXT_EST_GIB} GiB estimate"
    q.put(result)


def _run_sorter_isolated(rec, ks_out: Path, params: dict, gpu_idx: int, chunk_duration: str,
                         n_threads: int = 2) -> dict:
    """Spawn a child that sees only `gpu_idx` (as cuda:0) and sort in it."""
    _check_shutdown()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_sort_subprocess_target,
                       args=(pickle.dumps(rec), str(ks_out), params, chunk_duration, n_threads, q))
    with _SPAWN_LOCK:
        _check_shutdown()
        prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = child_visible_device(gpu_idx)
        try:
            proc.start()
        finally:
            if prev is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev
        with _LIVE_LOCK:
            _LIVE_PROCS.add(proc)
    try:
        # Read the result before join(): a large queued item blocks the child's exit.
        while True:
            try:
                return q.get(timeout=1.0)
            except _queue.Empty:
                if not proc.is_alive():
                    try:
                        return q.get(timeout=2.0)
                    except _queue.Empty:
                        return {"status": "fail", "traceback": "",
                                "error": f"sort subprocess exited (code={proc.exitcode}) without a result"}
    except BaseException:
        # Signal or other interruption: never leave a sort running behind us.
        if proc.is_alive():
            proc.terminate()
            proc.join(10)
            if proc.is_alive():
                proc.kill()
        raise
    finally:
        proc.join(30)
        with _LIVE_LOCK:
            _LIVE_PROCS.discard(proc)


_DAT_PATH_RE = re.compile(r"^dat_path\s*=.*$", re.MULTILINE)


def make_dat_path_relative(sorter_output: Path) -> bool:
    """Point params.py at the sibling recording.dat by relative path, so the
    folder stays openable in Phy after it is moved or mounted elsewhere
    (phylib resolves dat_path relative to params.py)."""
    params_py = sorter_output / "params.py"
    if not (params_py.is_file() and (sorter_output / "recording.dat").is_file()):
        return False
    text = params_py.read_text()
    new = _DAT_PATH_RE.sub("dat_path = 'recording.dat'", text, count=1)
    if new != text:
        params_py.write_text(new)
    return True


# ── Per-shank sorting ──────────────────────────────────────────────────────────

STAGING_DIRNAME = "kilosort4_staging"
_STAGED_RAW = "traces_cached_seg0.raw"      # file name SpikeInterface's save() writes


def staging_dir(output_dir: Path) -> Path:
    """`shank<N>/kilosort4_staging/`: next to `kilosort4/`, because run_sorter
    deletes `kilosort4/` when it starts."""
    return output_dir / STAGING_DIRNAME


def remove_staging(output_dir: Path) -> None:
    shutil.rmtree(staging_dir(output_dir), ignore_errors=True)


def write_staged_recording(ctx: RunContext, rec, output_dir: Path, n_jobs: int):
    """Write `rec` as the binary Kilosort4 will read, before a GPU slot is
    taken (decision D9). Thread workers give the same bytes as the wrapper's
    one-worker write (docs/benchmarks.md) and are several times faster.
    Returns (binary recording, seconds)."""
    folder = staging_dir(output_dir)
    shutil.rmtree(folder, ignore_errors=True)          # never reuse a partial write
    t0 = time.monotonic()
    staged = rec.save(format="binary", folder=folder, n_jobs=max(1, n_jobs), pool_engine="thread",
                      chunk_duration=ctx.chunk_duration, progress_bar=False, verbose=False)
    return staged, time.monotonic() - t0


def finalize_staged_recording(ctx: RunContext, output_dir: Path, provenance_rec) -> None:
    """After a successful sort: move the staged binary to
    `sorter_output/recording.dat` (or delete it), and make
    `spikeinterface_recording.json` describe the raw-based recording, so
    curation.load_shank can rebuild it without the .dat."""
    ks_out = output_dir / "kilosort4"
    so = ks_out / "sorter_output"
    staged = staging_dir(output_dir) / _STAGED_RAW
    if ctx.cfg.keep_recording_dat and staged.is_file():
        os.replace(staged, so / "recording.dat")
        make_dat_path_relative(so)
    try:
        if provenance_rec.check_serializability("json"):
            provenance_rec.dump(ks_out / "spikeinterface_recording.json")
    except Exception as exc:                            # provenance only; keep the sort
        ctx.log.warning(f"    Could not rewrite spikeinterface_recording.json: {exc}")
    remove_staging(output_dir)


def prepare_shank(ctx: RunContext, shank_id: str, shank_rec, bad_info: dict, output_dir: Path,
                  session_name: str, overwrite: bool, write_n_jobs: int = 1) -> dict:
    """Everything before the GPU: skip checks, bad-channel removal and the
    staged recording.dat write. Returns the shank summary; `status` is set
    when nothing is left to sort, otherwise `summary["_prep"]` holds the
    recording to sort."""
    log = ctx.log
    ks_out = output_dir / "kilosort4"
    n_bad, n_total = bad_info["n_bad"], bad_info["n_total"]
    n_good = n_total - n_bad
    summary = {
        "session_name": session_name, "shank": shank_id, "n_total_ch": n_total,
        "n_bad_ch": n_bad, "n_good_ch": n_good, "status": None, "n_units": None,
        "ks4_output": str(ks_out), "attempts": [],
    }

    if pc.shank_complete(output_dir) and not overwrite:
        clog(f"      [yellow]SKIP[/yellow] Shank {shank_id} — output exists (use --overwrite to redo)",
             log, file_msg=f"    Shank {shank_id}: skipped — output already exists")
        if ctx.cfg.keep_recording_dat:
            make_dat_path_relative(ks_out / "sorter_output")   # idempotent
        if not ctx.dry_run:
            remove_staging(output_dir)                          # left by a killed run
        summary["status"] = "skipped_existing"
        return summary

    bad_set = set(bad_info["channels"])
    good_ch_ids = [ch for ch in shank_rec.get_channel_ids() if str(ch) not in bad_set]

    if len(good_ch_ids) < ctx.min_good_channels:
        clog(f"      [red]SKIP[/red] Shank {shank_id} — only {len(good_ch_ids)} good channels",
             log, level="warning",
             file_msg=f"    Shank {shank_id}: skipped — too few good channels ({len(good_ch_ids)})")
        summary["status"] = "skipped_too_few_channels"
        return summary

    if ctx.dry_run:
        clog(f"      [dim]Shank {shank_id}  →  {n_good}/{n_total} channels  [DRY RUN][/dim]",
             log, file_msg=f"    Shank {shank_id}: {n_good}/{n_total} channels ready — dry-run")
        summary["status"] = "dry_run"
        return summary

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bad_channels.json").write_text(json.dumps(bad_info, indent=2))
    shank_clean = shank_rec.select_channels(good_ch_ids) if n_bad else shank_rec
    prep = {"sort_rec": shank_clean, "provenance_rec": shank_clean, "staged": False,
            "bad_info": bad_info, "output_dir": output_dir, "shank_rec": shank_rec}
    if ctx.stage_recording:
        _check_shutdown()
        clog(f"      [cyan]WRITE[/cyan] Shank {shank_id}  →  recording.dat  "
             f"[dim]({write_n_jobs} thread(s))[/dim]",
             log, file_msg=f"    Shank {shank_id}: writing recording.dat ({write_n_jobs} threads)")
        try:
            staged, secs = write_staged_recording(ctx, shank_clean, output_dir, write_n_jobs)
        except Exception as exc:
            remove_staging(output_dir)
            clog(f"      [red]FAIL[/red] Shank {shank_id}  →  writing recording.dat failed: {exc}",
                 log, level="error", file_msg=f"    Shank {shank_id}: FAILED — writing recording.dat: {exc}")
            log.exception("recording.dat write failed")
            summary.update(status="failed", error=f"writing recording.dat failed: {exc}")
            return summary
        size = (staging_dir(output_dir) / _STAGED_RAW).stat().st_size
        rate = size / max(secs, 1e-6) / 1e6
        clog(f"      [green]✓[/green] Shank {shank_id}  →  recording.dat written in "
             f"{secs / 60:.1f} min [dim]({fmt_gib(size)}, {rate:.0f} MB/s)[/dim]",
             log, file_msg=f"    Shank {shank_id}: recording.dat written in {secs:.0f} s "
             f"({fmt_gib(size)}, {rate:.0f} MB/s)")
        prep.update(sort_rec=staged, staged=True)
        summary["dat_write_s"] = round(secs, 1)
    summary["_prep"] = prep
    return summary


_MEASURE_KEYS = ("sort_s", "peak_vram_gib", "peak_vram_source", "peak_torch_reserved_gib",
                 "peak_rss_gib")


def sort_shank(ctx: RunContext, summary: dict, gpu_idx: int, final_attempt: bool = False) -> dict:
    """Sort one prepared shank on `gpu_idx` at the configured (quality-default)
    params. `summary` comes from prepare_shank (or a deferred earlier attempt).

    OOM handling (decision 1; never lowers quality):
      * shared GPU at the time       → `oom_deferred`, Layer 1 (serial retry) eligible
      * alone, free VRAM ≈ baseline  → `failed` (a retry cannot have more VRAM)
      * alone, free VRAM < baseline  → `oom_deferred`, Layer 2 only
      * final_attempt                → `failed`
    """
    log = ctx.log
    summary = dict(summary)
    summary.pop("_retry", None)
    summary["attempts"] = list(summary.get("attempts", []))
    prep = summary["_prep"]
    shank_id, output_dir = summary["shank"], prep["output_dir"]
    ks_out = output_dir / "kilosort4"
    n_good = summary["n_good_ch"]

    token = ctx.activity.start(gpu_idx)
    free_gib, total_gib = gpu_free_total_gib(gpu_idx)
    budget = ctx.cfg.vram_per_sort_gib
    if free_gib < budget and not token["shared"]:
        clog(f"      [yellow]WARN[/yellow] Shank {shank_id} (GPU {gpu_idx})  →  only "
             f"{free_gib:.1f} GiB free (< vram_per_sort_gib {budget:g})",
             log, level="warning",
             file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): WARNING — {free_gib:.1f} GiB free before sort")
    clog(f"      [cyan]RUN[/cyan]  Shank {shank_id} on GPU {gpu_idx}  →  {n_good} channels  "
         f"[dim](VRAM {free_gib:.1f}/{total_gib:.1f} GiB free)[/dim]",
         log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): starting Kilosort4 on {n_good} channels "
         f"(VRAM {free_gib:.1f}/{total_gib:.1f} GiB free)")

    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.monotonic()
    try:
        result = _run_sorter_isolated(prep["sort_rec"], ks_out, ctx.ks4_params, gpu_idx,
                                      ctx.chunk_duration, ctx.threads_per_sort)
    finally:
        ctx.activity.stop(token)
    attempt = {
        "gpu": gpu_idx, "free_vram_gib_at_start": round(free_gib, 2),
        "shared_gpu": token["shared"], "result": result["status"],
        "duration_s": round(time.monotonic() - t0, 1),
        "started": started,
    }
    if len(summary["attempts"]) == 0 and summary.get("dat_write_s") is not None:
        attempt["dat_write_s"] = summary["dat_write_s"]
    attempt.update({k: result[k] for k in _MEASURE_KEYS if k in result})
    summary["attempts"].append(attempt)
    tb = result.get("traceback")

    if result["status"] == "ok":
        if prep["staged"]:
            finalize_staged_recording(ctx, output_dir, prep["provenance_rec"])
        elif ctx.cfg.keep_recording_dat:
            make_dat_path_relative(ks_out / "sorter_output")
        summary.pop("_prep", None)
        summary.pop("error", None)
        summary["status"], summary["n_units"] = "completed", result["n_units"]
        summary["completed_at"] = datetime.now().isoformat(timespec="seconds")
        peak = (f", peak {result['peak_vram_gib']:.1f} GiB GPU" if "peak_vram_gib" in result else "")
        clog(f"      [green]DONE[/green] Shank {shank_id} (GPU {gpu_idx})  →  [bold]{result['n_units']} units[/bold]"
             f"  [dim]({attempt['duration_s'] / 60:.0f} min{peak})[/dim]",
             log, file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): completed — {result['n_units']} units "
             f"in {attempt['duration_s']:.0f} s{peak}")
        return summary

    summary["error"] = result.get("error", "unknown error")
    if result["status"] == "oom" and not final_attempt:
        baseline = ctx.baseline_gib.get(gpu_idx, total_gib)
        at_baseline = free_gib >= baseline - CROSS_SESSION_VRAM_TOLERANCE_GIB
        if token["shared"] or not at_baseline:
            layer = "serial retry" if token["shared"] else "end-of-run retry"
            clog(f"      [yellow]DEFER[/yellow] Shank {shank_id} (GPU {gpu_idx})  →  OOM at "
                 f"quality defaults; queued for {layer}",
                 log, level="warning",
                 file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): DEFERRED — CUDA OOM "
                 f"(shared GPU={token['shared']}, free {free_gib:.1f} GiB vs baseline "
                 f"{baseline:.1f} GiB); queued for {layer}")
            if tb:
                log.warning("Full traceback (deferred):\n%s", tb)
            summary["status"] = "oom_deferred"
            summary["_retry"] = {"layer1": token["shared"]}
            return summary
        reason = (f"OOM with the GPU to itself at its startup free VRAM "
                  f"({free_gib:.1f} GiB); a retry cannot get more VRAM")
    elif result["status"] == "oom":
        reason = "OOM persists after waiting for free VRAM"
    else:
        reason = summary["error"]

    clog(f"      [red]FAIL[/red] Shank {shank_id} (GPU {gpu_idx})  →  {reason}",
         log, level="error", file_msg=f"    Shank {shank_id} (GPU {gpu_idx}): FAILED — {reason}")
    if tb:
        log.error("Full traceback:\n%s", tb)
    summary["status"] = "failed"
    if result["status"] == "oom":
        summary["error"] = f"CUDA OOM at quality defaults: {reason}"
    return summary


def release_prep(summary: dict) -> None:
    """Drop the in-memory sort state of a shank that will not be retried,
    and delete its staged recording.dat."""
    prep = summary.pop("_prep", None)
    summary.pop("_retry", None)
    if prep and prep.get("staged"):
        remove_staging(prep["output_dir"])


# ── Session lock ───────────────────────────────────────────────────────────────

def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def slurm_job_gone(job_id: str) -> bool:
    """True only when SLURM says job `job_id` no longer exists. Any doubt
    (no squeue, controller unreachable) → False, so the lock is kept."""
    if not job_id or not shutil.which("squeue"):
        return False
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    if out.returncode == 0:
        return not out.stdout.strip()
    # Finished jobs drop out of slurmctld after MinJobAge and squeue then errors.
    return "invalid job id" in (out.stderr or "").lower()


def _lock_is_stale(other: dict, me: dict) -> str | None:
    """Why a lock left by `other` can be taken over, or None if it can't."""
    if other.get("host") == me["host"] and not _pid_alive(int(other.get("pid", -1))):
        return "its process on this host is gone"
    job = other.get("slurm_job_id")
    if job:
        if me.get("slurm_job_id") and str(job) == str(me["slurm_job_id"]) and (
                other.get("host") != me["host"] or int(other.get("pid", -1)) != me["pid"]):
            return "it is from an earlier run of this same SLURM job (requeued)"
        if other.get("host") != me["host"] and slurm_job_gone(str(job)):
            return f"SLURM job {job} has ended"
    return None


def acquire_session_lock(lock_file: Path, log: logging.Logger | None = None) -> tuple[bool, str]:
    """Atomically create `lock_file`. Returns (acquired, reason if not).

    A lock is stale, and taken over, when its process on this host is dead,
    when it is from an earlier run of this SLURM job (requeue), or when it
    came from another host for a SLURM job that squeue says has ended.
    Otherwise a lock from another host is never auto-removed.
    """
    me = {"host": socket.gethostname(), "pid": os.getpid(),
          "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
          "started": datetime.now().isoformat(timespec="seconds")}
    for _ in range(2):
        try:
            fd = os.open(lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                other = json.loads(lock_file.read_text())
            except Exception:
                other = None
            why = _lock_is_stale(other, me) if isinstance(other, dict) else None
            if why:
                if log is not None:
                    log.warning(f"  Removing stale lock {lock_file} ({why})")
                lock_file.unlink(missing_ok=True)
                continue
            who = (f"host {other.get('host')} PID {other.get('pid')}"
                   + (f" (SLURM job {other['slurm_job_id']})" if other.get("slurm_job_id") else "")
                   + f" since {other.get('started')}") if isinstance(other, dict) else "an unknown process"
            return False, (f"locked by {who}. If that process is gone, remove the lock: "
                           f"rm '{lock_file}'")
        with os.fdopen(fd, "w") as fh:
            json.dump(me, fh)
        return True, ""
    return False, f"could not acquire {lock_file}"


# ── Per-session pipeline ───────────────────────────────────────────────────────

def run_session(ctx: RunContext, job: dict, output_root: Path) -> list[dict]:
    """Lock the `<session>/<stream>/` folder, then sort its shanks."""
    session_out = pc.session_out_dir(output_root, job)
    session_out.mkdir(parents=True, exist_ok=True)
    lock_file = session_out / ".sort.lock"
    ok, reason = acquire_session_lock(lock_file, ctx.log)
    if not ok:
        clog(f"  [red]SKIP[/red] {job['session_name']}: {reason}", ctx.log, level="warning",
             file_msg=f"  Session {job['session_name']}: skipped — {reason}")
        return []
    try:
        with session_log(ctx.log, session_out / "logs" / f"sort_{ctx.tag}.log"):
            return _sort_session(ctx, job, session_out)
    finally:
        lock_file.unlink(missing_ok=True)


def _read_report(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _bad_info_default(n_total: int, method: str) -> dict:
    return {"n_total": n_total, "n_bad": 0, "method": method, "channels": {}}


def _sort_session(ctx: RunContext, job: dict, session_out: Path) -> list[dict]:
    log = ctx.log
    session_name, stream_name = job["session_name"], job["stream_name"]
    report_path = session_out / "preprocessing_report.json"
    old_report = _read_report(report_path)
    old_shanks = {str(s["shank"]): s for s in old_report.get("shanks", [])}

    log.info(f"  Session : {session_name}")
    log.info(f"  Stream  : {stream_name}")
    log.info(f"  Output  : {session_out}")

    clog("    [dim]Loading recording …[/dim]", log, file_msg="  Loading recording")
    rec = se.read_openephys(job["record_node_dir"], stream_name=stream_name)
    n_ch, fs = rec.get_num_channels(), rec.get_sampling_frequency()
    dur_s = rec.get_num_samples() / fs
    h, m = divmod(int(dur_s) // 60, 60)
    probe = rec.get_probe()
    probe_model = getattr(probe, "model_name", "") or "unknown"
    groups = rec.get_channel_groups()
    shank_ids = sorted({str(g) for g in groups}, key=int)
    clog(f"    [green]✓[/green] {probe_model}  ·  {n_ch} ch  ·  {len(shank_ids)} shank(s)  ·  "
         f"{fs/1e3:.0f} kHz  ·  {h}h {m:02d}m",
         log, file_msg=f"  Recording: {probe_model}, {n_ch} ch, {len(shank_ids)} shanks, "
         f"{fs/1e3:.0f} kHz, {h}h {m:02d}m")

    # A shank the last run recorded as failed is re-sorted even if files exist.
    redo = {s for s, e in old_shanks.items() if e.get("status") == "failed"}

    # Everything already sorted → leave the folder (and its report) untouched.
    if not ctx.overwrite and all(pc.shank_complete(session_out / f"shank{s}") and s not in redo
                                 for s in shank_ids):
        clog("    [yellow]SKIP[/yellow] all shanks already sorted (use --overwrite to redo)",
             log, file_msg="  All shanks already sorted — session skipped")
        out = []
        for s in shank_ids:
            old = old_shanks.get(s, {})
            out.append({"session_name": session_name, "shank": s,
                        "n_total_ch": old.get("n_total_ch", int((groups.astype(str) == s).sum())),
                        "n_bad_ch": old.get("n_bad_ch", 0),
                        "n_good_ch": old.get("n_good_ch", int((groups.astype(str) == s).sum())),
                        "status": "skipped_existing", "n_units": old.get("n_units")})
        return out

    pp = ctx.params["preprocessing"]
    steps = []
    rec_ps = rec
    if pp.get("phase_shift", True):
        rec_ps = sp.phase_shift(rec)
        steps.append("phase_shift")
        clog("    [green]✓[/green] Phase shift applied", log, file_msg="  Phase shift applied")

    method = (pp.get("bad_channels") or {}).get("method", "coherence+psd")
    clog(f"    [dim]Detecting bad channels per shank ({method}) …[/dim]",
         log, file_msg="  Detecting bad channels per shank")
    bad_by_shank = detect_bad_channels_per_shank(rec_ps, ctx)
    steps.append("detect_bad_channels_per_shank")

    shank_recs = {str(k): v for k, v in rec_ps.split_by("group").items()}

    def _bad(sid: str) -> dict:
        return bad_by_shank.get(sid, _bad_info_default(shank_recs[sid].get_num_channels(), method))

    # One worker per running sort plus one: the extra worker writes the next
    # shank's recording.dat while the sorts run, then waits for a GPU slot.
    n_workers = min(len(shank_ids), ctx.gpu_pool.size + (1 if ctx.stage_recording else 0))
    write_n_jobs = max(1, ctx.cpus // max(1, n_workers))

    def _run_one(sid: str) -> dict:
        summary = prepare_shank(ctx, sid, shank_recs[sid], _bad(sid), session_out / f"shank{sid}",
                                session_name, ctx.overwrite or sid in redo, write_n_jobs)
        if summary["status"] is not None:
            return summary
        gpu_idx = ctx.gpu_pool.acquire()
        try:
            return sort_shank(ctx, summary, gpu_idx)
        finally:
            ctx.gpu_pool.release(gpu_idx)

    summaries: list[dict] = []
    exe = ThreadPoolExecutor(max_workers=max(1, n_workers), thread_name_prefix="shank")
    try:
        for fut in as_completed([exe.submit(_run_one, s) for s in shank_ids]):
            summaries.append(fut.result())
    except ShutdownRequested:
        # Sorts are already terminated; don't wait for running writes (the
        # caller removes the lock and exits).
        exe.shutdown(wait=False, cancel_futures=True)
        raise
    except BaseException:
        # A worker crashed: start no queued shank, but let running sorts end
        # before the caller releases the session lock.
        exe.shutdown(wait=True, cancel_futures=True)
        raise
    exe.shutdown(wait=True)

    # Layer 1: serial retry of shanks that OOMed while sharing a GPU. Same
    # settings; the staged recording.dat is reused.
    layer1 = [r for r in summaries if r.get("status") == "oom_deferred" and r["_retry"]["layer1"]]
    if layer1:
        ids = ", ".join(r["shank"] for r in layer1)
        clog(f"    [yellow]Serial retry:[/yellow] shank(s) [{ids}] OOMed while sharing a GPU — "
             f"retrying one at a time", log, file_msg=f"  Layer 1 serial retry: shanks [{ids}]")
        for r in layer1:
            gpu_idx = ctx.gpu_pool.acquire()
            try:
                new = sort_shank(ctx, r, gpu_idx)
            finally:
                ctx.gpu_pool.release(gpu_idx)
            summaries[next(i for i, x in enumerate(summaries) if x is r)] = new

    summaries.sort(key=lambda r: int(r["shank"]))
    for r in summaries:
        if r.get("status") == "oom_deferred":
            r["_retry"]["job"] = job          # for the end-of-run retry
        else:
            release_prep(r)                   # failed: delete its staged recording.dat
        if r["status"] == "skipped_existing" and r["shank"] in old_shanks:
            r["n_units"] = old_shanks[r["shank"]].get("n_units")

    write_report(ctx, report_path, old_report, job, summaries, {
        "n_channels": n_ch, "sample_rate_hz": fs, "duration_s": round(dur_s, 1),
        "probe_model": probe_model, "n_shanks": len(shank_ids), "preprocessing_steps": steps,
    })
    return summaries


def write_report(ctx: RunContext, path: Path, old: dict, job: dict, summaries: list[dict],
                 recording_meta: dict | None = None) -> None:
    """Write preprocessing_report.json, keeping entries of shanks this run skipped."""
    if ctx.dry_run:
        return
    shanks = {str(s["shank"]): s for s in old.get("shanks", [])}
    for r in summaries:
        if r["status"] == "skipped_existing" and r["shank"] in shanks:
            continue
        shanks[r["shank"]] = {k: r.get(k) for k in (
            "shank", "n_total_ch", "n_bad_ch", "n_good_ch", "status", "n_units",
            "attempts", "completed_at", "error") if r.get(k) is not None or k in ("n_units",)}
    report = dict(old)
    report.update({"session": job["session_name"], "stream": job["stream_name"]})
    if recording_meta:
        report.update(recording_meta)
    report["shanks"] = [shanks[k] for k in sorted(shanks, key=int)]
    report["runs"] = list(old.get("runs", [])) + [dict(ctx.provenance, run_tag=ctx.tag)]
    report["generated_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(report, indent=2, default=str))
    clog(f"    [green]✓[/green] Report saved → [dim]{path}[/dim]", ctx.log,
         file_msg=f"  Report saved: {path}")


# ── Layer 2: end-of-run retry ──────────────────────────────────────────────────

def cross_session_oom_retry(ctx: RunContext, all_results: list[dict]) -> None:
    """Retry each still-deferred shank once, serially, after everything else
    finished, on the GPU with most free VRAM once it is back near baseline."""
    log = ctx.log
    deferred = [i for i, r in enumerate(all_results) if r.get("status") == "oom_deferred"]
    if not deferred:
        return
    console.print()
    console.rule("[bold yellow]End-of-run OOM retry[/bold yellow]")
    log.info("─" * 78)
    log.info(f"End-of-run OOM retry — {len(deferred)} shank(s)")

    for n, idx in enumerate(deferred, 1):
        r = all_results[idx]
        job = r["_retry"]["job"]
        output_dir = r["_prep"]["output_dir"]
        gpu_idx, free_gib, total_gib = _pick_gpu_with_most_free_vram(ctx.gpu_pool.gpu_indices)
        target = max(0.0, ctx.baseline_gib.get(gpu_idx, total_gib) - CROSS_SESSION_VRAM_TOLERANCE_GIB)
        clog(f"  [cyan]Retry {n}/{len(deferred)}[/cyan]  ·  "
             f"{pc.short_session(r['session_name'], job['animal'])} / shank {r['shank']}  →  GPU {gpu_idx} "
             f"[dim]({free_gib:.1f}/{total_gib:.1f} GiB free, target ≥ {target:.1f} GiB)[/dim]",
             log, file_msg=f"  Retry {n}: {r['session_name']} / shank {r['shank']} on GPU {gpu_idx} "
             f"({free_gib:.1f} GiB free, target {target:.1f} GiB)")
        wait_for_vram(gpu_idx, target, log, timeout_s=CROSS_SESSION_VRAM_WAIT_S)
        session_out = output_dir.parent
        with session_log(log, session_out / "logs" / f"sort_{ctx.tag}.log"):
            new = sort_shank(ctx, r, gpu_idx, final_attempt=True)
            release_prep(new)
            report_path = session_out / "preprocessing_report.json"
            write_report(ctx, report_path, _read_report(report_path), job, [new])
        all_results[idx] = new


# ── Summary and guidance ───────────────────────────────────────────────────────

STATUS_DISPLAY = {
    "completed":                ("[bold green]DONE[/bold green]", "DONE"),
    "dry_run":                  ("[dim]DRY RUN[/dim]", "DRY RUN"),
    "skipped_existing":         ("[yellow]SKIPPED[/yellow]", "SKIPPED (exists)"),
    "skipped_too_few_channels": ("[red]TOO FEW CH[/red]", "SKIPPED (too few ch)"),
    "failed":                   ("[bold red]FAILED[/bold red]", "FAILED"),
    "oom_deferred":             ("[bold red]OOM (deferred)[/bold red]", "OOM (deferred)"),
}


def print_summary(all_results: list[dict], log: logging.Logger) -> None:
    table = Table(title="[bold]Pipeline Summary[/bold]", box=box.ROUNDED, show_lines=True,
                  border_style="cyan", title_style="bold white")
    for col, just in (("Session", "left"), ("Shank", "center"), ("Channels", "center"),
                      ("Bad ch", "center"), ("Status", "left"), ("Units", "center")):
        table.add_column(col, justify=just, no_wrap=(col == "Session"))
    log.info("─" * 78)
    log.info("SUMMARY")
    prev = None
    for r in all_results:
        label = r["session_name"] if r["session_name"] != prev else ""
        prev = r["session_name"]
        rich_s, plain_s = STATUS_DISPLAY.get(r["status"], (r["status"], r["status"]))
        units = str(r["n_units"]) if r.get("n_units") is not None else "—"
        table.add_row(label, str(r["shank"]), f"{r['n_good_ch']}/{r['n_total_ch']}",
                      str(r["n_bad_ch"]), rich_s, units)
        log.info(f"  {label:<46}  {r['shank']:>5}  {r['n_good_ch']:>3}/{r['n_total_ch']:<3}  "
                 f"{r['n_bad_ch']:>4}  {plain_s:<20}  {units:>5}")
    console.print()
    console.print(table)
    n_done = sum(r["status"] == "completed" for r in all_results)
    n_failed = sum(r["status"] == "failed" for r in all_results)
    console.print(f"  [bold]Sorted:[/bold] {n_done}/{len(all_results)} shanks completed"
                  + (f"   [red]Failed: {n_failed}[/red]" if n_failed else ""))
    log.info(f"Sorted: {n_done}/{len(all_results)} shanks  |  Failed: {n_failed}")


def suggest_vram_per_sort(peak_gib: float) -> int:
    """Twice the measured peak, rounded up to a whole GiB (decision D8)."""
    return max(1, math.ceil(2 * peak_gib))


def print_resource_summary(all_results: list[dict], cfg: PipelineConfig, log: logging.Logger) -> None:
    """Largest measured peaks of this run and the budget they suggest. Advice
    only: the pipeline never changes its own settings from it."""
    attempts = [a for r in all_results for a in (r.get("attempts") or [])]
    vram = [a["peak_vram_gib"] for a in attempts if a.get("peak_vram_gib") is not None]
    rss = [a["peak_rss_gib"] for a in attempts if a.get("peak_rss_gib") is not None]
    writes = [a["dat_write_s"] for a in attempts if a.get("dat_write_s") is not None]
    if not (vram or rss):
        return
    parts = []
    if vram:
        parts.append(f"peak GPU memory per sort {max(vram):.1f} GiB")
    if rss:
        parts.append(f"peak RAM per sort {max(rss):.1f} GiB")
    if writes:
        parts.append(f"recording.dat write ≤ {max(writes) / 60:.1f} min")
    line = "Measured: " + ", ".join(parts)
    hint = ""
    if vram:
        sug = suggest_vram_per_sort(max(vram))
        if sug > cfg.vram_per_sort_gib:
            hint = (f"Peak × 2 = {sug} GiB is above vram_per_sort_gib={cfg.vram_per_sort_gib:g}; "
                    f"consider vram_per_sort_gib: {sug}.")
        else:
            hint = f"vram_per_sort_gib={cfg.vram_per_sort_gib:g} covers peak × 2 ({sug} GiB)."
    console.print(f"  [bold]{line}[/bold]" + (f"\n  [dim]{hint}[/dim]" if hint else ""))
    log.info(line + (f" — {hint}" if hint else ""))


def print_failure_guidance(all_results: list[dict], log: logging.Logger) -> None:
    failed = [r for r in all_results if r["status"] == "failed"]
    if not failed:
        return
    lines = "\n".join(
        f"  • [dim]{r['session_name']}[/dim] / shank [bold]{r['shank']}[/bold]: "
        f"{((r.get('error') or 'failed').splitlines() or ['failed'])[0][:140]}" for r in failed)
    oom = any("OOM" in (r.get("error") or "") for r in failed)
    if pc.running_under_slurm():
        fix = ("Re-submit on a GPU with more memory, e.g.\n"
               "  [cyan]slurm/submit.sh --gres gpu:<type>:1 <config> -- --session <name>[/cyan]")
    else:
        fix = ("Check [dim]nvidia-smi[/dim] for other processes holding VRAM and re-run, or run on a "
               "larger GPU / the cluster (README: Running on the HPC).")
    body = (f"[bold red]{len(failed)} shank(s) failed.[/bold red] Quality settings are never lowered "
            f"to make a shank fit.\n\n{lines}\n\n"
            + (f"[bold]Next step:[/bold] {fix}\n" if oom else "")
            + "Details: per-session log and README: Troubleshooting.")
    console.print()
    console.print(Panel(body, title="[bold]Failed shanks[/bold]", border_style="red", padding=(0, 2)))
    for r in failed:
        log.warning(f"FAILED  {r['session_name']} / shank {r['shank']}: {r.get('error') or 'failed'}")


# ── Provenance ─────────────────────────────────────────────────────────────────

def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(pc.REPO_DIR), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(pc.REPO_DIR), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def build_provenance(cfg: PipelineConfig, sparams: pc.SortingParams, ks4_params: dict,
                     gpus: list[dict]) -> dict:
    import kilosort
    import spikeinterface
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "versions": {"spikeinterface": spikeinterface.__version__,
                     "kilosort": kilosort.__version__, "torch": torch.__version__,
                     "cuda": torch.version.cuda},
        "git_commit": git_commit(),
        "run_config": str(cfg.config_path),
        "params_files": [str(p) for p in sparams.sources],
        "effective_params": dict(sparams.params, kilosort4=ks4_params),
        "user_quality_overrides": sparams.user_quality_overrides,
        "gpus": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()} for g in gpus],
    }


# ── Disk preflight (decision 9) ────────────────────────────────────────────────

def report_disk(estimates: list[dict]) -> None:
    total = sum(e["need_bytes"] for e in estimates)
    console.print(f"  [bold]Disk   :[/bold]  needs ~{fmt_gib(total)}")
    for path, need, free in pc.disk_by_filesystem(estimates):
        style = "red" if need > free else "dim"
        console.print(f"            [{style}]{path}: needs ~{fmt_gib(need)}, {fmt_gib(free)} free[/{style}]")


def disk_preflight(cfg: PipelineConfig, jobs: list[dict], overwrite: bool, slots: int,
                   block: bool) -> list[dict]:
    """Estimate and, on a workstation, stop or re-route when space is short.
    May change cfg.output_path (this run only). Returns the estimates."""
    while True:
        est = pc.estimate_jobs(cfg, jobs, cfg.output_for, overwrite, slots)
        report_disk(est)
        short = [row for row in pc.disk_by_filesystem(est) if row[1] > row[2]]
        if not short or not block:
            if short:
                console.print("  [yellow]WARN[/yellow] estimated disk need exceeds free space (not blocking)")
            return est
        for path, need, free in short:
            console.print(f"  [red]Not enough disk space[/red] under {path}: needs ~{fmt_gib(need)}, "
                          f"{fmt_gib(free)} free (short by {fmt_gib(need - free)})")
        if not sys.stdin.isatty():
            raise SystemExit(1)
        answer = console.input(
            "  Alternative output_path for this run (may contain {animal}); empty to quit: ").strip()
        if not answer:
            raise SystemExit(1)
        cfg.output_path = answer
        console.print(f"  [dim]To make this permanent, set in {cfg.config_path}:[/dim]\n"
                      f"    output_path: {answer}")


# ── Entry point ────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kilosort4 spike sorting pipeline (config-driven, multi-animal).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  python 01_run_kilosort4.py -f config.yml --dry-run\n"
                "  python 01_run_kilosort4.py -f config.yml\n"
                "  python 01_run_kilosort4.py -f config.yml --session ANIMAL01_task_2026-04-28_11-32-31\n"
                "  python 01_run_kilosort4.py -f config.yml --list-tasks\n"))
    p.add_argument("-f", "--file", "--config", required=True, dest="config_file", metavar="PATH",
                   help="Run config (YAML/JSON). See config.example.yml.")
    p.add_argument("--params", metavar="PATH", default=None,
                   help="Sorting-params override file; replaces the run config's params_file.")
    p.add_argument("--dry-run", action="store_true",
                   help="Preprocess and detect bad channels only; no Kilosort4, no CUDA needed.")
    p.add_argument("--overwrite", action="store_true", help="Re-sort shanks that already have output.")
    p.add_argument("--animal", metavar="ID", help="Only this animal (must be in the config).")
    p.add_argument("--session", metavar="NAME",
                   help="Only this exact session folder; replaces the config's sessions list.")
    p.add_argument("--stream", metavar="NAME",
                   help="Only this probe stream (folder name, e.g. Neuropix-PXI-100.ProbeA "
                        "or OneBox-100.ProbeA).")
    p.add_argument("--max-parallel", type=int, metavar="N",
                   help="Shanks sorted at once (0 = auto from GPU memory). Overrides max_parallel.")
    p.add_argument("--vram-per-sort", type=float, metavar="GIB",
                   help="GPU memory budgeted per sort in auto mode. Overrides vram_per_sort_gib.")
    p.add_argument("--min-free-vram", type=float, metavar="GIB", dest="min_free_vram",
                   help=argparse.SUPPRESS)   # old name of --vram-per-sort
    p.add_argument("--list-tasks", action="store_true",
                   help="Print '<animal>/<session>/<stream>' per line and exit (SLURM task manifest).")
    p.add_argument("--estimate-disk", action="store_true",
                   help="Print the disk-space estimate for all tasks and exit.")
    return p


def main() -> int:
    args = _build_arg_parser().parse_args()
    cfg = load_config(args.config_file)
    if args.animal and args.animal not in cfg.animals:
        raise SystemExit(f"--animal {args.animal!r} not in config animals ({', '.join(cfg.animals)})")
    animals = [args.animal] if args.animal else list(cfg.animals)
    if args.max_parallel is not None:
        if args.max_parallel < 0:
            raise SystemExit("--max-parallel must be ≥ 0")
        cfg.max_parallel = args.max_parallel
    if args.min_free_vram is not None:
        if args.vram_per_sort is not None:
            raise SystemExit("Use --vram-per-sort only; --min-free-vram is its old name")
        pc.warn("--min-free-vram is renamed to --vram-per-sort; please use the new name.")
        args.vram_per_sort = args.min_free_vram
    if args.vram_per_sort is not None:
        if args.vram_per_sort < 0.5:
            raise SystemExit("--vram-per-sort must be ≥ 0.5")
        cfg.vram_per_sort_gib = args.vram_per_sort
    filters = [args.session] if args.session else list(cfg.sessions)

    jobs: list[dict] = []
    for animal in animals:
        found = pc.discover_jobs(cfg, animal, filters)
        if not found and not args.list_tasks:
            pc.warn(f"No Neuropixels sessions for {animal} under {cfg.raw_for(animal)}")
        jobs.extend(found)
    if args.stream:
        jobs = [j for j in jobs if pc.stream_matches(j, args.stream)]
        if not jobs and not args.list_tasks:
            pc.warn(f"No stream {args.stream!r} in the selected sessions")

    if args.list_tasks:
        for key in dict.fromkeys(pc.task_key(j) for j in jobs):
            print(key)
        return 0

    if args.estimate_disk:
        est = pc.estimate_jobs(cfg, jobs, cfg.output_for, args.overwrite, 1)
        for e in est:
            print(f"  {fmt_gib(e['need_bytes']):>12}  {pc.task_key(e['job'])}"
                  f"  ({e['pending']}/{e['n_shanks']} shanks pending)")
        print(f"  {fmt_gib(sum(e['need_bytes'] for e in est)):>12}  total"
              f"  (keep_recording_dat={cfg.keep_recording_dat})")
        for path, need, free in pc.disk_by_filesystem(est):
            print(f"  {path}: needs ~{fmt_gib(need)}, {fmt_gib(free)} free"
                  + ("  ← NOT ENOUGH" if need > free else ""))
        return 0

    if not jobs:
        console.print(f"[red]No Neuropixels sessions found for any animal in {cfg.config_path}[/red]")
        return 1

    _import_heavy()
    sparams = pc.load_sorting_params(cfg, args.params, pc.si_kilosort4_keys())
    ks4_params = dict(sparams.params["kilosort4"])
    ks4_params["delete_recording_dat"] = not cfg.keep_recording_dat
    cpus = pc.available_cpus()
    n_jobs = sparams.params["spikeinterface"].get("n_jobs") or min(8, cpus)
    si.set_global_job_kwargs(n_jobs=n_jobs, progress_bar=True,
                             chunk_duration=sparams.params["spikeinterface"].get("chunk_duration", "1s"))

    gpus = detect_gpus()
    ram_gib = pc.available_ram_gib()
    if gpus:
        try:
            plan = pc.plan_capacity(gpus, cpus, ram_gib, cfg)
        except pc.CapacityError as exc:
            if not args.dry_run:
                console.print(Panel(f"[bold red]{exc}[/bold red]", border_style="red"))
                return 1
            plan = pc.CapacityPlan({0: 1}, "user", f"dry run ({exc})", [], 2)
    elif args.dry_run:
        plan = pc.CapacityPlan({0: 1}, "user", "no CUDA device (dry run)", [], 2)
    else:
        console.print(Panel("[bold red]CUDA not available — aborting.[/bold red]\n"
                            "Kilosort4 needs an NVIDIA GPU. Run 00_check_environment.py to diagnose.\n"
                            "(--dry-run works without CUDA.)", border_style="red"))
        return 1
    baseline = {g["index"]: g["free_gib"] for g in gpus}

    under_slurm = pc.running_under_slurm()
    block_disk = not (args.dry_run or under_slurm)
    console.print(f"  [bold]Config :[/bold]  [dim]{cfg.config_path}[/dim]")
    disk_preflight(cfg, jobs, args.overwrite, pc.staged_files_at_once(plan.total), block=block_disk)

    tag = run_tag()
    log_file = cfg.output_for(animals[0]) / "logs" / f"run_kilosort4_{tag}.log"
    log = setup_file_logger(log_file)
    gpu_pool = GpuBudgetPool(plan.per_gpu, log=log, vram_per_sort_gib=cfg.vram_per_sort_gib,
                             baseline_gib=baseline, wait_timeout_s=cfg.gpu_wait_timeout_s,
                             free_fn=(lambda i: gpu_free_total_gib(i)[0]) if gpus else None)
    provenance = build_provenance(cfg, sparams, ks4_params, gpus)
    provenance["scheduling"] = {
        "per_gpu": plan.per_gpu, "binding": plan.binding, "cpus": cpus,
        "ram_gib": round(ram_gib, 1) if ram_gib is not None else None,
        "threads_per_sort": plan.threads_per_sort, "vram_per_sort_gib": cfg.vram_per_sort_gib,
        "max_sorts_per_gpu": cfg.max_sorts_per_gpu, "max_parallel": cfg.max_parallel,
    }
    ctx = RunContext(cfg=cfg, log=log, params=sparams.params, ks4_params=ks4_params,
                     gpu_pool=gpu_pool, baseline_gib=baseline, dry_run=args.dry_run,
                     overwrite=args.overwrite, tag=tag, provenance=provenance,
                     cpus=cpus, threads_per_sort=plan.threads_per_sort)

    mode = "DRY RUN — preprocessing only" if args.dry_run else "FULL SORT"
    if args.overwrite:
        mode += " + overwrite"
    env_tag = "SLURM" if under_slurm else "workstation"
    v = provenance["versions"]
    gpu_lines = "\n".join(
        f"GPU {g['index']}: [cyan]{g['name']}[/cyan]  ·  VRAM {g['free_gib']:.1f}/{g['total_gib']:.1f} "
        f"GiB free  ·  [bold]{plan.per_gpu.get(g['index'], 0)}[/bold] shank(s) at a time" for g in gpus)
    ram_txt = f"{ram_gib:.0f} GiB RAM" if ram_gib is not None else "RAM unknown"
    pool_summary = (f"{plan.total} shank(s) at a time  ·  {cpus} CPU(s), {ram_txt}  ·  "
                    f"{plan.threads_per_sort} torch thread(s) per sort")
    console.print(Panel(
        f"[bold white]Kilosort4 Spike Sorting[/bold white]  ·  animals: [cyan]{', '.join(animals)}[/cyan]"
        f"  ·  env: [cyan]{env_tag}[/cyan]\n"
        f"SpikeInterface {v['spikeinterface']}  ·  Kilosort4 {v['kilosort']}  ·  "
        f"torch {v['torch']}  ·  CUDA {v['cuda']}\n"
        + (gpu_lines + "\n" if gpu_lines else "")
        + f"Parallelism: {pool_summary}\n[dim]{plan.note}[/dim]",
        border_style="cyan", padding=(0, 2)))
    for w in plan.warnings:
        console.print(f"  [yellow]WARN[/yellow] {w}")
    if sparams.user_quality_overrides:
        console.print(f"  [yellow]NOTE[/yellow] user override of KS4 quality defaults: "
                      f"{sparams.user_quality_overrides}")
    console.print(f"  [bold]Params :[/bold]  [dim]{', '.join(str(p) for p in sparams.sources)}[/dim]")
    console.print(f"  [bold]Mode   :[/bold]  {mode}")
    console.print(f"  [bold]Jobs   :[/bold]  {len(jobs)} session-stream(s)")
    console.print(f"  [bold]Log    :[/bold]  [dim]{log_file}[/dim]")

    log.info("=" * 78)
    log.info(f"Kilosort4 pipeline — animals: {', '.join(animals)} · env: {env_tag} · mode: {mode}")
    log.info(f"Config  : {cfg.config_path}")
    for g in gpus:
        log.info(f"GPU {g['index']}   : {g['name']} | VRAM {g['free_gib']:.1f}/{g['total_gib']:.1f} GiB free"
                 f" | {plan.per_gpu.get(g['index'], 0)} at a time")
    log.info(f"Pool    : {pool_summary} — {plan.note}")
    for w in plan.warnings:
        log.warning(w)
    if sparams.user_quality_overrides:
        log.warning(f"User override of KS4 quality defaults: {sparams.user_quality_overrides}")
    log.info("Provenance / effective params:\n" + json.dumps(provenance, indent=2, default=str))
    log.info("=" * 78)
    for j in jobs:
        console.print(f"         [dim]·[/dim] [cyan]{j['animal']}[/cyan]  /  {j['session_name']}  /  {j['stream_name']}")
        log.info(f"  {j['animal']} / {j['session_name']} / {j['stream_name']}")

    # SIGTERM (SLURM time limit, scancel) and Ctrl-C: stop sorts, remove locks.
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    all_results: list[dict] = []
    try:
        for idx, job in enumerate(jobs, 1):
            console.print()
            console.rule(f"[bold cyan]Job {idx}/{len(jobs)}  ·  {job['animal']}  ·  "
                         f"{pc.short_session(job['session_name'], job['animal'])}[/bold cyan]")
            log.info("─" * 78)
            log.info(f"Job {idx}/{len(jobs)}: {job['animal']} / {job['session_name']}")
            try:
                all_results.extend(run_session(ctx, job, cfg.output_for(job["animal"])))
            except Exception as exc:
                console.print(f"  [bold red]SESSION FAILED:[/bold red] {exc}")
                log.exception(f"Session {job['session_name']} failed with an unhandled exception")
                all_results.append({"session_name": job["session_name"], "shank": "-", "n_total_ch": 0,
                                    "n_bad_ch": 0, "n_good_ch": 0, "status": "failed", "n_units": None,
                                    "error": f"session error: {exc}"})

        cross_session_oom_retry(ctx, all_results)
    except ShutdownRequested as exc:
        # Locks were removed by run_session's finally. Staged files of
        # unfinished shanks are removed by the next run.
        _terminate_live_sorts()
        msg = f"Stopped by signal (exit {exc.code}); session locks removed. Re-run to continue."
        console.print(f"\n  [bold red]{msg}[/bold red]")
        log.error(msg)
        logging.shutdown()
        sys.stdout.flush()
        os._exit(int(exc.code or 143))   # don't wait for in-flight recording.dat writes
    for r in all_results:
        release_prep(r)

    console.print()
    console.rule("[bold]Done[/bold]")
    print_summary(all_results, log)
    print_resource_summary(all_results, cfg, log)
    print_failure_guidance(all_results, log)
    console.print(f"\n  [dim]Log saved → {log_file}[/dim]")
    return 3 if any(r["status"] == "failed" for r in all_results) else 0


if __name__ == "__main__":
    sys.exit(main())
