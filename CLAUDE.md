# CLAUDE.md — orientation for AI assistants working in this repo

This file is loaded into Claude Code's context whenever it starts a session
in this directory. Keep it concise and accurate; user-facing docs live in
`README.md`, `how_to_run_in_slurm.md`, and `slurm/README.md`.

## What this repo is

A spike-sorting pipeline for Neuropixels 2.0 (4-shank, NP2013) recordings
acquired with Open Ephys Binary, sorted by **Kilosort4** via
**SpikeInterface**. Two entry points share one YAML/JSON config:

| File | Role |
|---|---|
| `pipeline_config.py` | Config loader (`PipelineConfig`, `load_config`). Lightweight — no torch/SI imports. |
| `00_check_environment.py` | Pre-flight: GPU/CUDA, package versions, data paths, session discovery. |
| `01_run_kilosort4.py` | Main pipeline. Per-session preprocessing + per-shank Kilosort4 in isolated subprocesses. |
| `slurm/run_kilosort_array.sbatch` | SBATCH wrapper: one array task per `(animal, session)`, one GPU per task. Resolves the repo root from `REPO_DIR` → `$SLURM_SUBMIT_DIR` → staged-script dir (last is wrong under SLURM, fallback only). |
| `slurm/submit.sh` | Convenience wrapper around `sbatch` — counts `--list-tasks`, sizes `--array`, sets `REPO_DIR` and absolute `CONFIG_FILE` via `--export`. Accepts pass-through SBATCH overrides (`--time`, `--mem`, `--gres`, `--cpus-per-task`, `--partition`) before the config path; Python args go after `--`. |
| `config.example.yml` | Schema example with local-workstation defaults. Don't edit; treat as template. |
| `config.cluster.yml` | Tracked cluster config — `slurm: true`, `/ceph` paths, edited in place. |
| `pyproject.toml` | Single source of truth for runtime deps (spikeinterface, kilosort, torch, numpy, rich, pyyaml). Exposes `pipeline_config` as a py-module so `pip install -e .` works. |
| `environment.yml` | Thin conda wrapper: builds the `spikesort` env (python 3.11, conda-forge) and runs `pip install -e .` against `pyproject.toml`. Same recipe local + SLURM. |

Canonical install (both local and SWC HPC):

```bash
mamba env create -f environment.yml   # or: mamba env update -f environment.yml --prune
conda activate spikesort
```

If a dependency change is needed, edit `pyproject.toml` (not
`environment.yml`); the env file just delegates to pip.

## Invariants — do NOT change without an explicit ask

1. **Quality is never reduced.** Every Kilosort4 attempt — first or retry —
   runs at KS4's recommended clustering defaults
   (`cluster_downsampling=20`, `max_cluster_subset=25000`). These are
   intentionally **not** set in `KS4_PARAMS` so KS4's own defaults apply.
   If a shank OOMs, the pipeline reschedules it for later with full per-GPU
   VRAM — it does not lower landmark counts. There is no
   `KS4_OOM_RETRY_TIERS` constant; do not reintroduce one.
2. **OOM handling is two layers, both at quality defaults:**
   - **Layer 1 — within-session serial retry.** A shank that OOMs in the
     parallel pass is marked `oom_deferred`; after the session's
     `ThreadPoolExecutor` joins, a serial retry runs with full per-GPU VRAM.
   - **Layer 2 — cross-session retry** (`cross_session_oom_retry`). After
     every other shank in the entire run has finished,
     `wait_for_vram` polls until the chosen GPU's free VRAM is within
     `CROSS_SESSION_VRAM_TOLERANCE_GIB` of its **startup baseline** (free
     VRAM captured before any sort began — used because percentage-of-total
     targets are unrealistic on workstations whose desktop holds ~0.5 GiB
     of foreign VRAM). Wait timeout `CROSS_SESSION_VRAM_WAIT_S = 1800 s`.
   - A shank that still OOMs in Layer 2 is marked `failed`; the end-of-run
     panel asks the user to re-run on a bigger GPU. The script never exits
     early on a CUDA OOM.
3. **Per-shank subprocess isolation.** Every Kilosort4 sort runs in a
   freshly `spawn`-ed subprocess pinned to one GPU via `CUDA_VISIBLE_DEVICES`
   (the child sees that device as `cuda:0`). When the subprocess exits, its
   CUDA context is fully reclaimed — this is the mechanism that prevents
   fragmentation accumulation across shanks. `_SPAWN_LOCK` serializes
   `Process.start()` so the env-var manipulation is atomic vs. peer threads.
4. **VRAM-aware auto parallelism.** `build_gpu_pool(max_parallel)`:
   - `max_parallel == 0` → if total VRAM across visible GPUs ≥
     `SMALL_GPU_TOTAL_VRAM_GIB` (16 GiB), one slot per GPU; otherwise a
     single slot pinned to the GPU with the most free VRAM (fully serial).
   - `max_parallel > 0` → user override; that many slots, round-robined
     across GPUs. Bypasses the small-GPU safety policy.
5. **One pipeline instance per GPU set.** Per-session `.sort.lock` files
   (PID-stamped) detect duplicates and refuse to start. Two instances
   sharing GPUs cause clustering OOM. Splitting GPUs between instances via
   `CUDA_VISIBLE_DEVICES` is fine.
6. **Headless plotting.** `01_run_kilosort4.py` sets
   `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg`, and
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` at import time
   (`os.environ.setdefault`); the SBATCH script also exports them. Don't
   strip these — they prevent a hard Qt/xcb crash after drift correction.

## Conventions

- The config is the single source of truth for animals/paths/`slurm`
  flag/`max_parallel`/`sessions`. Both entry points must accept `-f/--file/--config`.
- `{animal}` substitution happens at `PipelineConfig.raw_for(animal)` /
  `output_for(animal)`. `path_is_shared` triggers the `<animal>_*` session
  filter when the path template doesn't include `{animal}`.
- Optional `cfg.sessions` is a list of filter rules. Each entry is either
  a `YYYY-MM-DD` date (substring match against the session folder name —
  picks every session recorded that day) or a full session folder name
  (exact match). Rules combine with OR; empty list = no filter. Logic
  lives in `pipeline_config.session_matches()` and is applied by both
  `discover_sessions()` and `00_check_environment.py`. The CLI flag
  `--session NAME` overrides `cfg.sessions` entirely with a single-rule
  exact match (this is what the SLURM array workflow uses per task).
- Logging: `clog(console_msg, log, file_msg=...)` writes rich to terminal
  and plain text to the per-run pipeline log
  (`<output_path>/logs/run_kilosort4_<ts>.log`, resolved for the *first*
  animal in `config.animals`).
- The end-of-run failure panel's tone branches on `cfg.slurm` (local →
  suggest bigger GPU / SWC HPC; cluster → suggest larger-VRAM partition).

## Slurm workflow (one-line summary)

`slurm/run_kilosort_array.sbatch` reads `$CONFIG_FILE`, runs
`01_run_kilosort4.py --list-tasks` to enumerate `(animal, session)` pairs,
and dispatches one task per array index. Extra args after the script name
are forwarded to Python (e.g. `--overwrite`, `--max-parallel 4`). The
default `#SBATCH --gres=gpu:1` runs shanks serially per task; for parallel
shanks per task, edit the header to request a bigger card.

## Recent design history (relevant when editing OOM/GPU code)

- **Pre-emptive quality reduction was removed.** The codebase used to fall
  back to `KS4_OOM_RETRY_TIERS` (downsample 40/80/160, subset 10k/5k/2.5k)
  on a real CUDA OOM. That tier walk has been deleted and replaced with
  the deferred-retry approach. README and `how_to_run_in_slurm.md` were
  rewritten to match. If you find leftover references to retry tiers
  anywhere, they are stale.
- **Concurrent-instance VRAM split** was the original OOM root cause; the
  per-session `.sort.lock` fixed it.
- **Clustering OOM at quality defaults on small cards** is now handled by
  subprocess isolation + the two-layer deferred retry, not by lowering
  landmark counts.

## When updating docs

- Don't reintroduce a "three-layer" or "tier walk" description.
- The KS4_PARAMS table should not list `cluster_downsampling` /
  `max_cluster_subset` as if they were set here — they're not. Mention KS4's
  defaults if needed, but make clear these aren't keys in `KS4_PARAMS`.
- Keep `README.md`, `how_to_run_in_slurm.md`, and `slurm/README.md`
  consistent with each other and with the source.
