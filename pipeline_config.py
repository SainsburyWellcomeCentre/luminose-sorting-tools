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
    "vram_per_sort_gib", "max_sorts_per_gpu", "min_gpu_gib", "ram_per_sort_gib",
    "gpu_wait_timeout_s", "keep_recording_dat", "params_file",
}
_REMOVED_KEYS = {
    "slurm": "'slurm' is ignored: SLURM is detected from SLURM_JOB_ID.",
}
# Old key → new key. The old name still works, with a notice.
_RENAMED_KEYS = {
    "min_free_vram_gib": "vram_per_sort_gib",
}

# Scheduling defaults, from the measurements in docs/benchmarks.md.
DEFAULT_VRAM_PER_SORT_GIB = 8.0    # ≈ 2× the largest measured peak (4.1 GiB)
DEFAULT_MAX_SORTS_PER_GPU = 4      # measured scaling holds to 4; beyond is unmeasured
DEFAULT_MIN_GPU_GIB = 5.0          # a GPU with less free memory gets no slot
DEFAULT_RAM_PER_SORT_GIB = 8.0     # measured peak 7.5 GiB per sort process
DEFAULT_GPU_WAIT_TIMEOUT_S = 1800.0


@dataclass
class PipelineConfig:
    animals:            list[str]
    raw_data_path:      str
    output_path:        str
    max_parallel:       int = 0
    vram_per_sort_gib:  float = DEFAULT_VRAM_PER_SORT_GIB
    max_sorts_per_gpu:  int = DEFAULT_MAX_SORTS_PER_GPU
    min_gpu_gib:        float = DEFAULT_MIN_GPU_GIB
    ram_per_sort_gib:   float = DEFAULT_RAM_PER_SORT_GIB
    gpu_wait_timeout_s: float = DEFAULT_GPU_WAIT_TIMEOUT_S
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
    for old, new in _RENAMED_KEYS.items():
        if old in raw:
            if new in raw:
                raise SystemExit(f"{path}: set '{new}' only; '{old}' is its old name")
            warn(f"{path.name}: '{old}' is renamed to '{new}'; please rename it in your config.")
            raw[new] = raw.pop(old)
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

    def _num(key: str, default, cast, minimum):
        val = raw.get(key, default)
        try:
            val = cast(default if val is None else val)
        except (TypeError, ValueError):
            raise SystemExit(f"{path}: '{key}' must be a number, got {raw.get(key)!r}")
        if val < minimum:
            raise SystemExit(f"{path}: '{key}' must be ≥ {minimum}, got {val}")
        return val

    return PipelineConfig(
        animals            = list(animals),
        raw_data_path      = str(raw["raw_data_path"]),
        output_path        = str(raw["output_path"]),
        max_parallel       = _num("max_parallel", 0, int, 0),
        vram_per_sort_gib  = _num("vram_per_sort_gib", DEFAULT_VRAM_PER_SORT_GIB, float, 0.5),
        max_sorts_per_gpu  = _num("max_sorts_per_gpu", DEFAULT_MAX_SORTS_PER_GPU, int, 1),
        min_gpu_gib        = _num("min_gpu_gib", DEFAULT_MIN_GPU_GIB, float, 0),
        ram_per_sort_gib   = _num("ram_per_sort_gib", DEFAULT_RAM_PER_SORT_GIB, float, 0.5),
        gpu_wait_timeout_s = _num("gpu_wait_timeout_s", DEFAULT_GPU_WAIT_TIMEOUT_S, float, 0),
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


# Probe streams by acquisition hardware. Open Ephys names a probe stream
# `<source>.Probe<letter>`; the source is `Neuropix-PXI-<id>` (PXI basestation,
# usually with an NI-DAQ for sync) or `OneBox-<id>` (OneBox). Other streams
# from the same sources (`OneBox-<id>.OneBox-ADC`, `NI-DAQmx-<id>.<card>`) are
# not probes and are left out.
PROBE_STREAM_RE = re.compile(r"(?:Neuropix-PXI|OneBox)-\d+\.Probe[A-Z]")


def is_probe_stream(stream_name: str) -> bool:
    """True for a Neuropixels probe stream from a PXI basestation or a OneBox.
    Takes the neo stream name (`Record Node 101#OneBox-100.ProbeA`) or the
    folder part alone."""
    return PROBE_STREAM_RE.fullmatch(stream_name.split("#")[-1]) is not None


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
        npx = [s for s in streams if is_probe_stream(s)]
        if not npx:
            found = ", ".join(s.split("#")[-1] for s in streams) or "none"
            warn(f"[{animal}] {session_dir.name}: no Neuropixels probe stream "
                 f"(Neuropix-PXI-*.Probe* or OneBox-*.Probe*; found: {found}), skipped")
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


def stream_matches(job: dict, name: str | None) -> bool:
    """`--stream NAME` filter: NAME is the stream folder (e.g.
    `Neuropix-PXI-100.ProbeA` or `OneBox-100.ProbeA`, as in the output path)
    or the full stream name."""
    return not name or name in (job["stream_folder"], job["stream_name"])


def task_key(job: dict) -> str:
    """One `--list-tasks` line: `<animal>/<session>/<stream folder>`."""
    return f"{job['animal']}/{job['session_name']}/{job['stream_folder']}"


# ── Host resources ─────────────────────────────────────────────────────────────

def available_cpus() -> int:
    """CPUs this process may run on (respects SLURM cgroups and `taskset`)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _cgroup_memory_left_bytes() -> int | None:
    """Memory left under this process's cgroup v2 limit, or None if unlimited."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    rel = next((ln.split(":", 2)[2] for ln in lines if ln.startswith("0::")), None)
    if rel is None:
        return None
    best = None
    d = Path("/sys/fs/cgroup") / rel.lstrip("/")
    root = Path("/sys/fs/cgroup")
    while True:                              # the tightest limit on the way up
        try:
            limit = (d / "memory.max").read_text().strip()
            if limit != "max":
                used = int((d / "memory.current").read_text().strip())
                left = int(limit) - used
                best = left if best is None else min(best, left)
        except (OSError, ValueError):
            pass
        if d == root or d == d.parent:
            break
        d = d.parent
    return best


def available_ram_gib() -> float | None:
    """RAM this run may still use: the smallest of MemAvailable, the cgroup
    limit and SLURM's --mem. None when none of them can be read."""
    cands: list[float] = []
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                cands.append(int(ln.split()[1]) * 1024 / GIB)
    except (OSError, ValueError, IndexError):
        pass
    left = _cgroup_memory_left_bytes()
    if left is not None:
        cands.append(left / GIB)
    mem_mb = os.environ.get("SLURM_MEM_PER_NODE")
    if mem_mb and mem_mb.isdigit():
        cands.append(int(mem_mb) / 1024)
    return min(cands) if cands else None


# ── Capacity planning: how many sorts run at once, and where ───────────────────

# Free GPU memory kept back on every GPU: CUDA context of the parent and
# desktop/driver use that comes and goes.
GPU_RESERVE_GIB = 1.0
# One busy core per Kilosort4 process, plus room for the recording.dat writes.
CPUS_PER_SORT = 2
# The main pipeline process (measured 1.4 GiB peak).
PARENT_RAM_GIB = 2.0


@dataclass
class CapacityPlan:
    per_gpu:          dict[int, int]     # GPU index → concurrent sorts on it
    binding:          str                # what set the total: gpu, cpu, ram or user
    note:             str                # one line for the start-up panel
    warnings:         list[str]
    threads_per_sort: int                # torch CPU threads in each sort process

    @property
    def total(self) -> int:
        return sum(self.per_gpu.values())


class CapacityError(RuntimeError):
    """No GPU can take a sort."""


def gpu_slots_for(free_gib: float, cfg: PipelineConfig) -> int:
    """Concurrent sorts a GPU with `free_gib` free gets in auto mode."""
    if free_gib < cfg.min_gpu_gib:
        return 0
    by_budget = int((free_gib - GPU_RESERVE_GIB) // cfg.vram_per_sort_gib)
    return min(cfg.max_sorts_per_gpu, max(1, by_budget))


def plan_capacity(devices: list[dict], cpus: int, ram_gib: float | None,
                  cfg: PipelineConfig) -> CapacityPlan:
    """Decide how many sorts run at once on each GPU. Pure: no GPU calls.

    `devices` are {index, free_gib, ...} dicts (free memory at start-up).

    * Auto (`max_parallel` 0): each GPU with ≥ `min_gpu_gib` free gets
      min(`max_sorts_per_gpu`, max(1, ⌊(free − 1 GiB) / `vram_per_sort_gib`⌋))
      slots. The total is then capped by CPU (`cpus` ÷ 2) and RAM
      ((`ram_gib` − 2) ÷ `ram_per_sort_gib`); slots are taken from the GPU
      with the most. No qualifying GPU → CapacityError.
    * `max_parallel` N > 0: exactly N slots, round-robin over all GPUs, most
      free first. Caps only warn.

    Never touches sorting parameters: it only decides when and where.
    """
    if not devices:
        raise CapacityError("No CUDA devices available")
    by_free = sorted(devices, key=lambda d: d["free_gib"], reverse=True)
    cpu_cap = max(1, cpus // CPUS_PER_SORT)
    ram_cap = (max(1, int((ram_gib - PARENT_RAM_GIB) // cfg.ram_per_sort_gib))
               if ram_gib is not None else None)
    warnings: list[str] = []

    if cfg.max_parallel > 0:
        per_gpu: dict[int, int] = {}
        for i in range(cfg.max_parallel):
            g = by_free[i % len(by_free)]["index"]
            per_gpu[g] = per_gpu.get(g, 0) + 1
        if ram_cap is not None and cfg.max_parallel > ram_cap:
            warnings.append(
                f"max_parallel={cfg.max_parallel} may exceed RAM: {ram_gib:.0f} GiB available "
                f"fits about {ram_cap} sort(s) at {cfg.ram_per_sort_gib:g} GiB each.")
        for g, n in per_gpu.items():
            free = next(d["free_gib"] for d in devices if d["index"] == g)
            if n * cfg.vram_per_sort_gib > free:
                warnings.append(
                    f"GPU {g}: {n} sort(s) × {cfg.vram_per_sort_gib:g} GiB > {free:.1f} GiB free; "
                    f"an out-of-memory sort is retried alone at the same settings.")
        note = f"user override: max_parallel={cfg.max_parallel}"
        total = cfg.max_parallel
        return CapacityPlan(dict(sorted(per_gpu.items())), "user", note, warnings,
                            max(2, cpus // total))

    per_gpu = {d["index"]: gpu_slots_for(d["free_gib"], cfg) for d in devices}
    per_gpu = {g: n for g, n in per_gpu.items() if n > 0}
    if not per_gpu:
        listing = ", ".join(f"GPU {d['index']} has {d['free_gib']:.1f} GiB free" for d in by_free)
        raise CapacityError(
            f"No GPU has the {cfg.min_gpu_gib:g} GiB free memory a sort needs (min_gpu_gib): "
            f"{listing}. Free GPU memory (check nvidia-smi) or use a larger GPU.")

    gpu_total = sum(per_gpu.values())
    caps = [("gpu", gpu_total), ("cpu", cpu_cap)]
    if ram_cap is not None:
        caps.append(("ram", ram_cap))
    binding, total = min(caps, key=lambda c: c[1])   # ties keep "gpu" (listed first)
    free_of = {d["index"]: d["free_gib"] for d in devices}
    while sum(per_gpu.values()) > total:
        g = max(per_gpu, key=lambda i: (per_gpu[i], -free_of[i]))
        per_gpu[g] -= 1
        if per_gpu[g] == 0:
            del per_gpu[g]

    parts = [f"GPU {g}: {n} at a time" for g, n in sorted(per_gpu.items())]
    note = (f"auto: {'; '.join(parts)} (budget {cfg.vram_per_sort_gib:g} GiB per sort, "
            f"max {cfg.max_sorts_per_gpu} per GPU)")
    if binding == "cpu":
        note += f"; limited by CPU: {cpus} core(s) ÷ {CPUS_PER_SORT}"
    elif binding == "ram":
        note += f"; limited by RAM: {ram_gib:.0f} GiB ÷ {cfg.ram_per_sort_gib:g} GiB per sort"
    for g in sorted(per_gpu):
        if free_of[g] < cfg.vram_per_sort_gib:
            warnings.append(
                f"GPU {g} has {free_of[g]:.1f} GiB free, below vram_per_sort_gib="
                f"{cfg.vram_per_sort_gib:g}: shanks sort one at a time on it. A shank that "
                f"runs out of memory fails; settings are never lowered to make it fit.")
    return CapacityPlan(dict(sorted(per_gpu.items())), binding, note, warnings,
                        max(2, cpus // total))


def staged_files_at_once(total_slots: int) -> int:
    """Shanks that can hold a recording.dat at once: every running sort plus
    one written ahead while it waits for a GPU slot."""
    return max(1, total_slots) + 1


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
    `concurrent_slots` files exist at once (callers pass
    `staged_files_at_once(slots)`: running sorts plus one written ahead).
    +10 % margin.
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
