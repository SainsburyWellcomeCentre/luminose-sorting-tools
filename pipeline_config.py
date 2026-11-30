"""
Run-config, sorting-params, discovery and planning helpers.

Shared by `00_check_environment.py`, `01_run_kilosort4.py` and `curation.py`.
Lightweight on purpose: no torch import, and spikeinterface is imported
lazily only where Open Ephys metadata must be read. `--list-tasks` on a
login node therefore stays fast.

Two config files (README: Configuration, Reference):

* **Run config** (user copy of `config.example.yml`): what to sort and where.
* **Sorting params** (`sorting_params.default.yml`, optionally overridden by
  a user params file): how to sort.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_PARAMS_FILE = REPO_DIR / "sorting_params.default.yml"

GIB = 2 ** 30

# Disk estimate safety margin (decision 9).
DISK_MARGIN = 0.10

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def warn(msg: str) -> None:
    """Warnings go to stderr so stdout stays machine-readable (--list-tasks)."""
    print(msg, file=sys.stderr)


def running_under_slurm() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


# ── Session filter ─────────────────────────────────────────────────────────────

def session_matches(session_name: str, filters: list[str]) -> bool:
    """True if `session_name` passes `filters`.

    A `YYYY-MM-DD` rule matches as a substring (every session recorded that
    day); any other rule must equal the folder name. Rules combine with OR.
    An empty list matches everything.
    """
    if not filters:
        return True
    for rule in filters:
        if _DATE_RE.match(rule):
            if rule in session_name:
                return True
        elif rule == session_name:
            return True
    return False


# ── Run config ─────────────────────────────────────────────────────────────────

RUN_CONFIG_KEYS = {
    "animals", "raw_data_path", "output_path", "sessions", "max_parallel",
    "min_free_vram_gib", "keep_recording_dat", "params_file",
}
_REMOVED_KEYS = {
    "slurm": "'slurm' is ignored: SLURM is detected from SLURM_JOB_ID.",
}


@dataclass
class PipelineConfig:
    animals:            list[str]
    raw_data_path:      str
    output_path:        str
    max_parallel:       int = 0
    min_free_vram_gib:  float = 10.0
    keep_recording_dat: bool = True
    params_file:        Path | None = None
    sessions:           list[str] = field(default_factory=list)
    config_path:        Path | None = None

    def raw_for(self, animal: str) -> Path:
        return Path(self.raw_data_path.format(animal=animal)).expanduser()

    def output_for(self, animal: str) -> Path:
        return Path(self.output_path.format(animal=animal)).expanduser()

    @property
    def path_is_shared(self) -> bool:
        """Raw path has no `{animal}`: restrict discovery to `<animal>_*` folders."""
        return "{animal}" not in self.raw_data_path


def _read_mapping(path: Path) -> dict:
    text = path.read_text()
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text)
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: top level must be a mapping")
    return data


def _coerce_sessions(raw, path: Path) -> list[str]:
    raw = raw or []
    if isinstance(raw, (str, _dt.date)):
        raw = [raw]
    if not isinstance(raw, list):
        raise SystemExit(f"{path}: 'sessions' must be a string or a list")
    out: list[str] = []
    for s in raw:
        # YAML parses bare YYYY-MM-DD as a date; turn it back into a string.
        if isinstance(s, _dt.datetime):
            out.append(s.date().isoformat())
        elif isinstance(s, _dt.date):
            out.append(s.isoformat())
        elif isinstance(s, str) and s:
            out.append(s)
        else:
            raise SystemExit(f"{path}: invalid 'sessions' entry {s!r}")
    return out


def load_config(path_str: str | os.PathLike) -> PipelineConfig:
    path = Path(path_str).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"Config file not found: {path}")
    raw = _read_mapping(path)

    for key, notice in _REMOVED_KEYS.items():
        if key in raw:
            warn(f"{path.name}: {notice}")
            raw.pop(key)
    unknown = sorted(set(raw) - RUN_CONFIG_KEYS)
    if unknown:
        raise SystemExit(
            f"{path}: unknown keys {unknown}. Valid keys: {sorted(RUN_CONFIG_KEYS)}"
        )
    missing = [k for k in ("animals", "raw_data_path", "output_path") if k not in raw]
    if missing:
        raise SystemExit(f"{path}: missing required keys: {missing}")

    animals = raw["animals"]
    if isinstance(animals, str):
        animals = [animals]
    if (not isinstance(animals, list) or not animals
            or not all(isinstance(a, str) and a for a in animals)):
        raise SystemExit(f"{path}: 'animals' must be a non-empty string or list of strings")

    params_file = raw.get("params_file")
    if params_file:
        params_file = Path(str(params_file)).expanduser()
        if not params_file.is_absolute():
            params_file = (path.parent / params_file).resolve()

    return PipelineConfig(
        animals            = list(animals),
        raw_data_path      = str(raw["raw_data_path"]),
        output_path        = str(raw["output_path"]),
        max_parallel       = int(raw.get("max_parallel", 0) or 0),
        min_free_vram_gib  = float(raw.get("min_free_vram_gib", 10.0)),
        keep_recording_dat = bool(raw.get("keep_recording_dat", True)),
        params_file        = params_file,
        sessions           = _coerce_sessions(raw.get("sessions"), path),
        config_path        = path,
    )


# ── Sorting params ─────────────────────────────────────────────────────────────

PARAM_SECTIONS = {"kilosort4", "preprocessing", "spikeinterface"}
PREPROCESSING_KEYS = {"phase_shift", "bad_channels", "bad_channel_filter", "min_good_channels"}
BAD_CHANNEL_FILTER_KEYS = {"freq_min", "freq_max"}
SPIKEINTERFACE_KEYS = {"n_jobs", "chunk_duration"}
# KS4 keys owned by the pipeline, not by the params file.
PIPELINE_OWNED_KS4_KEYS = {
    "delete_recording_dat": "set 'keep_recording_dat' in the run config instead",
    "n_jobs": "the sort subprocess always uses n_jobs=1 (VRAM isolation)",
}
QUALITY_KEYS = ("cluster_downsampling", "max_cluster_subset")


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_params(params: dict, valid_ks4_keys: Iterable[str] | None, source: str) -> None:
    """Raise SystemExit on unknown sections/keys. `valid_ks4_keys=None` skips
    the kilosort4 key check (used when spikeinterface is not importable)."""
    bad = sorted(set(params) - PARAM_SECTIONS)
    if bad:
        raise SystemExit(f"{source}: unknown sections {bad}. Valid: {sorted(PARAM_SECTIONS)}")
    ks = params.get("kilosort4") or {}
    for k, why in PIPELINE_OWNED_KS4_KEYS.items():
        if k in ks:
            raise SystemExit(f"{source}: kilosort4.{k} cannot be set here: {why}")
    if valid_ks4_keys is not None:
        valid = set(valid_ks4_keys)
        unknown = sorted(set(ks) - valid)
        if unknown:
            raise SystemExit(
                f"{source}: unknown kilosort4 keys {unknown}.\n"
                f"Valid keys (SpikeInterface Kilosort4Sorter defaults): "
                f"{', '.join(sorted(valid - set(PIPELINE_OWNED_KS4_KEYS)))}"
            )
    pp = params.get("preprocessing") or {}
    unknown = sorted(set(pp) - PREPROCESSING_KEYS)
    if unknown:
        raise SystemExit(f"{source}: unknown preprocessing keys {unknown}. Valid: {sorted(PREPROCESSING_KEYS)}")
    unknown = sorted(set(pp.get("bad_channel_filter") or {}) - BAD_CHANNEL_FILTER_KEYS)
    if unknown:
        raise SystemExit(f"{source}: unknown bad_channel_filter keys {unknown}. Valid: {sorted(BAD_CHANNEL_FILTER_KEYS)}")
    if "bad_channels" in pp and not isinstance(pp["bad_channels"], dict):
        raise SystemExit(f"{source}: preprocessing.bad_channels must be a mapping")
    unknown = sorted(set(params.get("spikeinterface") or {}) - SPIKEINTERFACE_KEYS)
    if unknown:
        raise SystemExit(f"{source}: unknown spikeinterface keys {unknown}. Valid: {sorted(SPIKEINTERFACE_KEYS)}")


def si_kilosort4_keys() -> set[str] | None:
    """Valid KS4 keys from SpikeInterface, or None if SI is not importable."""
    try:
        from spikeinterface.sorters import Kilosort4Sorter
    except Exception:
        return None
    return set(Kilosort4Sorter.default_params())


@dataclass
class SortingParams:
    params:   dict                   # effective, merged
    sources:  list[Path]             # files merged, in order
    user_quality_overrides: dict     # QUALITY_KEYS the user set explicitly


def load_sorting_params(
    cfg: PipelineConfig | None,
    cli_params: str | os.PathLike | None = None,
    valid_ks4_keys: Iterable[str] | None = None,
    default_file: Path = DEFAULT_PARAMS_FILE,
) -> SortingParams:
    """Defaults ← run-config `params_file` ← `--params` (each optional).

    The CLI file replaces the run-config file (it does not stack on it).
    """
    base = _read_mapping(default_file)
    validate_params(base, valid_ks4_keys, str(default_file))
    sources = [default_file]

    user_file: Path | None = None
    if cli_params:
        user_file = Path(cli_params).expanduser().resolve()
    elif cfg is not None and cfg.params_file:
        user_file = cfg.params_file
    overrides: dict = {}
    if user_file is not None:
        if not user_file.is_file():
            raise SystemExit(f"Params file not found: {user_file}")
        overrides = _read_mapping(user_file)
        validate_params(overrides, valid_ks4_keys, str(user_file))
        sources.append(user_file)

    merged = deep_merge(base, overrides)
    for sec in PARAM_SECTIONS:
        merged.setdefault(sec, {})
        if merged[sec] is None:
            merged[sec] = {}
    quality = {k: overrides["kilosort4"][k]
               for k in QUALITY_KEYS if k in (overrides.get("kilosort4") or {})}
    return SortingParams(merged, sources, quality)


# ── Discovery ──────────────────────────────────────────────────────────────────

def iter_session_dirs(cfg: PipelineConfig, animal: str, filters: list[str]) -> Iterator[Path]:
    """Session folders for `animal` under its raw root that pass `filters`."""
    root = cfg.raw_for(animal)
    if not root.is_dir():
        return
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if cfg.path_is_shared and not (d.name.startswith(f"{animal}_") or d.name == animal):
            continue
        if session_matches(d.name, filters):
            yield d


def discover_jobs(cfg: PipelineConfig, animal: str, filters: list[str]) -> list[dict]:
    """One job per Neuropixels stream per session. Problems go to stderr."""
    jobs: list[dict] = []
    dirs = list(iter_session_dirs(cfg, animal, filters))
    if not dirs:
        return jobs
    import spikeinterface.extractors as se  # lazy: only when sessions exist

    for session_dir in dirs:
        record_node = next(iter(sorted(session_dir.glob("Record Node *"))), None)
        if record_node is None:
            warn(f"[{animal}] {session_dir.name}: no 'Record Node *' folder, skipped")
            continue
        try:
            streams, _ = se.get_neo_streams("openephysbinary", str(record_node))
        except Exception as exc:
            warn(f"[{animal}] {session_dir.name}: cannot read streams ({exc}), skipped")
            continue
        npx = [s for s in streams if "Neuropix" in s]
        if not npx:
            warn(f"[{animal}] {session_dir.name}: no Neuropixels stream, skipped")
        for stream_name in npx:
            jobs.append({
                "animal":          animal,
                "session_name":    session_dir.name,
                "record_node_dir": str(record_node),
                "stream_name":     stream_name,
                "stream_folder":   stream_name.split("#")[-1],
            })
    return jobs


def short_session(session_name: str, animal: str) -> str:
    """Session name without a leading `<animal>_`, for compact display."""
    prefix = f"{animal}_"
    return session_name[len(prefix):] if session_name.startswith(prefix) else session_name


# ── GPU slot selection (decision 2) ────────────────────────────────────────────

def select_gpu_slots(
    devices: list[dict], max_parallel: int, min_free_gib: float,
) -> tuple[list[int], str, str | None]:
    """Choose GPU slots from `devices` ({index, free_gib, ...} dicts).

    Returns (slots, policy note, warning or None).
    * max_parallel == 0 (auto): one slot per GPU with free >= min_free_gib;
      if none qualifies, one slot on the GPU with most free VRAM + warning.
    * max_parallel == 1: one slot on the GPU with most free VRAM.
    * max_parallel > 1: that many slots round-robined over GPUs, most free first.
    """
    if not devices:
        raise RuntimeError("No CUDA devices available")
    by_free = sorted(devices, key=lambda d: d["free_gib"], reverse=True)
    best = by_free[0]

    if max_parallel > 0:
        order = [d["index"] for d in by_free]
        slots = [order[i % len(order)] for i in range(max_parallel)]
        note = f"user override: max_parallel={max_parallel}"
        return slots, note, None

    ok = [d for d in devices if d["free_gib"] >= min_free_gib]
    if ok:
        slots = [d["index"] for d in ok]
        note = (f"auto: {len(ok)} of {len(devices)} GPU(s) have ≥ {min_free_gib:g} GiB free "
                f"→ one slot each")
        return slots, note, None

    note = f"auto: no GPU has ≥ {min_free_gib:g} GiB free → one slot on GPU {best['index']}"
    warning = (
        f"GPU {best['index']} has {best['free_gib']:.1f} GiB free, below "
        f"min_free_vram_gib={min_free_gib:g}. Sorting will run serially on it and "
        f"shanks may fail with CUDA OOM. Free VRAM, use a larger GPU, or lower "
        f"min_free_vram_gib if you know this recording fits."
    )
    return [best["index"]], note, warning


# ── Disk-space planning (decision 9) ───────────────────────────────────────────

def stream_raw_bytes(job: dict) -> int:
    """Total size of the stream's continuous.dat file(s)."""
    node = Path(job["record_node_dir"])
    return sum(p.stat().st_size
               for p in node.glob(f"experiment*/recording*/continuous/{job['stream_folder']}/continuous.dat"))


def shank_complete(shank_dir: Path) -> bool:
    return (shank_dir / "kilosort4" / "sorter_output" / "spike_times.npy").exists()


def session_out_dir(output_root: Path, job: dict) -> Path:
    return output_root / job["session_name"] / job["stream_folder"]


def estimate_job_bytes(
    raw_bytes: int,
    shank_channels: dict[str, int],
    n_channels_total: int,
    complete: set[str],
    keep_recording_dat: bool,
    concurrent_slots: int = 1,
) -> int:
    """Disk bytes a session still needs (bad channels not subtracted: upper bound).

    Each shank's `recording.dat` is raw_bytes × shank_ch / total_ch. With
    `keep_recording_dat` every pending shank keeps its file; otherwise only
    the files of shanks sorting concurrently exist at once. +10 % margin.
    """
    if n_channels_total <= 0:
        return 0
    pending = [raw_bytes * n / n_channels_total
               for sid, n in shank_channels.items() if sid not in complete]
    if not pending:
        return 0
    if keep_recording_dat:
        need = sum(pending)
    else:
        need = sum(sorted(pending, reverse=True)[:max(1, concurrent_slots)])
    return int(need * (1 + DISK_MARGIN))


def shank_channel_counts(job: dict) -> tuple[dict[str, int], int]:
    """({shank_id: n_channels}, n_channels_total) from the probe (lazy SI)."""
    import numpy as np
    import spikeinterface.extractors as se
    rec = se.read_openephys(job["record_node_dir"], stream_name=job["stream_name"])
    groups = rec.get_channel_groups()
    ids, counts = np.unique(groups, return_counts=True)
    return {str(i): int(c) for i, c in zip(ids, counts)}, int(rec.get_num_channels())


def estimate_jobs(
    cfg: PipelineConfig, jobs: list[dict], output_root_for, overwrite: bool,
    concurrent_slots: int = 1,
) -> list[dict]:
    """Per-job disk estimates: [{job, out_dir, need_bytes, pending}]."""
    out = []
    for job in jobs:
        out_dir = session_out_dir(output_root_for(job["animal"]), job)
        shank_ch, n_total = shank_channel_counts(job)
        complete = set() if overwrite else {
            sid for sid in shank_ch if shank_complete(out_dir / f"shank{sid}")}
        need = estimate_job_bytes(stream_raw_bytes(job), shank_ch, n_total, complete,
                                  cfg.keep_recording_dat, concurrent_slots)
        out.append({"job": job, "out_dir": out_dir, "need_bytes": need,
                    "pending": len(shank_ch) - len(complete), "n_shanks": len(shank_ch)})
    return out


def free_bytes(path: Path) -> int:
    """Free bytes on the filesystem that holds `path` (nearest existing parent)."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize


def disk_by_filesystem(estimates: list[dict]) -> list[tuple[Path, int, int]]:
    """Sum needs per filesystem: [(nearest existing path, need bytes, free bytes)]."""
    by_fs: dict[int, list] = {}
    for e in estimates:
        p = e["out_dir"]
        while not p.exists() and p != p.parent:
            p = p.parent
        row = by_fs.setdefault(os.stat(p).st_dev, [p, 0])
        row[1] += e["need_bytes"]
    return [(p, need, free_bytes(p)) for p, need in by_fs.values()]


def fmt_gib(n_bytes: float) -> str:
    return f"{n_bytes / GIB:,.1f} GiB"
