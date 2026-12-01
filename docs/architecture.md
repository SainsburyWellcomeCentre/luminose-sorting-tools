# Architecture

How `01_run_kilosort4.py` works. For usage see the [README](../README.md).
For rules about changing it see [development.md](development.md).

## Modules

| File | Imports | Role |
|---|---|---|
| `pipeline_config.py` | stdlib, PyYAML; spikeinterface lazily | Run config, sorting params, discovery, GPU slot selection, disk estimate |
| `01_run_kilosort4.py` | torch/SI lazily (`_import_heavy`) | Sorting pipeline |
| `00_check_environment.py` | torch, SI | Pre-flight checks |
| `curation.py` | SI only | `load_shank()` for curation |
| `slurm/submit.sh` | bash | Task manifest, disk estimate, `sbatch` |
| `slurm/run_kilosort_array.sbatch` | bash | One array task = one manifest line |
| `slurm/check_environment.sbatch` | bash | Env check on a GPU node |
| `slurm/_activate_env.sh`, `_repo_dir.sh` | bash | Shared venv activation (`LST_ENV`) and repo-root resolution |

## Flow

```
main
 ├─ load_config ─ discover_jobs (per animal)      ← --list-tasks / --estimate-disk exit here
 ├─ _import_heavy, load_sorting_params (+ KS4 key validation from SI)
 ├─ detect_gpus → select_gpu_slots → GpuSlotPool; baseline = free VRAM per GPU
 ├─ disk_preflight (block on workstation TTY, warn otherwise)
 ├─ for job: run_session
 │    ├─ acquire_session_lock(<session>/<stream>/.sort.lock)
 │    └─ _sort_session
 │         ├─ read_openephys; all shanks complete → return (report untouched)
 │         ├─ phase_shift; detect_bad_channels_per_shank
 │         ├─ ThreadPoolExecutor: sort_shank per shank (slot from pool)
 │         ├─ Layer 1 serial retry
 │         └─ write_report (merge with existing)
 ├─ cross_session_oom_retry (Layer 2)
 └─ summary, failure panel, exit 0 / 3
```

## Discovery

`iter_session_dirs` lists the raw root, applies the `<animal>_*` prefix rule
when `raw_data_path` has no `{animal}`, and then applies `session_matches`.
`discover_jobs` takes the first `Record Node *`, asks neo for streams, and
keeps those containing `Neuropix`. The stream folder (e.g.
`Neuropix-PXI-110.ProbeA`) is found per session, so a probe on a different
PXI slot is still found. Skipped folders are reported on stderr, which keeps
stdout clean for `--list-tasks`.

## Preprocessing

- `phase_shift` on the full probe. The result stays int16.
- Bad channels: `bandpass_filter(freq_min, freq_max)` on a copy, split by
  `group` (shank), then `detect_bad_channels(**bad_channels)` per shank. The
  unfiltered phase-shifted recording minus bad channels goes to Kilosort4,
  which applies its own filtering, CAR, whitening and drift correction.
- Fewer than `min_good_channels` good channels → `skipped_too_few_channels`.

## GPU slots

`select_gpu_slots(devices, max_parallel, min_free_gib)`:

- `0` (auto): one slot per GPU whose free VRAM at startup is ≥
  `min_free_vram_gib`. If none qualifies: one slot on the GPU with most free
  VRAM, plus a warning showing measured vs threshold.
- `N > 0`: N slots round-robined over GPUs ordered by free VRAM (`1` = the
  most-free GPU).

A sort runs on exactly one GPU, and VRAM is not pooled across GPUs.
`GpuSlotPool` is a condition-variable queue of GPU indices. Shank threads
acquire a slot, sort, and release it.

Slots are chosen once at startup and sessions run one after another, so
shanks only run in parallel within a session. The slot is held for the
whole child, including the CPU-only `recording.dat` write (about a quarter
of a lone sort). Measured memory and scaling: [benchmarks.md](benchmarks.md).

## Subprocess isolation

`_run_sorter_isolated` pickles the lazy recording and starts a `spawn`
child with `CUDA_VISIBLE_DEVICES=<gpu>`; the child sees that GPU as
`cuda:0`. It runs `run_sorter("kilosort4", ...)` with `n_jobs=1` (more
workers would each open a CUDA context). When the child exits, its whole
CUDA context is freed, so fragmentation never builds up across shanks.
`_SPAWN_LOCK` makes setting the env var and calling `Process.start()`
atomic across shank threads. The result comes back over a queue with status
`ok | oom | fail`. An OOM is recognised from the exception text and
traceback.

## OOM retries

Every attempt uses the same parameters. Kilosort4's `cluster_downsampling`
/ `max_cluster_subset` defaults stay as they are unless the user sets them
explicitly.

At each attempt `sort_shank` records the GPU's free VRAM and whether
another sort was running on the same GPU (`GpuActivity`). On OOM:

| Situation at the failed attempt | Outcome |
|---|---|
| Shared the GPU with a sibling sort | `oom_deferred` → **Layer 1**: serial retry after the session's pool joins |
| Alone, free VRAM ≥ startup baseline − `CROSS_SESSION_VRAM_TOLERANCE_GIB` (0.3) | `failed` straight away: no retry can have more VRAM |
| Alone, free VRAM below that | `oom_deferred` → **Layer 2** only |
| Layer 2 attempt (`final_attempt=True`) | `failed` |

**Layer 2** (`cross_session_oom_retry`) runs after all sessions. It
picks the GPU with most free VRAM and waits up to
`CROSS_SESSION_VRAM_WAIT_S` (1800 s) for that GPU's free VRAM to come back
within the tolerance of its startup baseline. The baseline is used because a
fixed share of total VRAM is never reached on desktops that hold some VRAM
for the display. It then retries once and updates that session's report. A
Layer 1 retry that OOMs again goes through the same table, so it is either
`failed` or passed on to Layer 2.

## Session lock

`<session>/<stream>/.sort.lock` is created with `O_CREAT | O_EXCL` and
holds JSON `{host, pid, slurm_job_id, started}`. A lock that already exists
is treated as stale only when it has the same host and its PID is dead.
Locks from other hosts are never removed automatically; the message shows
the `rm` command. The lock protects a session folder, not a GPU or a shank.
The pipeline removes it in a `finally`.

## Disk preflight

`estimate_job_bytes`: for each pending shank, raw bytes × shank channels /
probe channels. Bad channels are not subtracted, so this is an upper bound.
With `keep_recording_dat` the per-shank amounts add up. Without it, only
the largest `concurrent_slots` files exist at once. Completed shanks are
excluded (unless `--overwrite`), and a 10 % margin is added.
`disk_by_filesystem` groups the needs by `st_dev` and compares them with
`statvfs` free space.

| Context | Behaviour when short |
|---|---|
| Workstation, TTY | Stop, show shortfall, prompt for an alternative `output_path` (this run only) or quit |
| Workstation, no TTY | Exit 1 |
| SLURM task, `--dry-run` | Report only |
| `submit.sh`, `00_check_environment.py`, `--estimate-disk` | Report only |

## Outputs and provenance

The pipeline sets `delete_recording_dat = not keep_recording_dat`. After a
successful sort with the file kept, `make_dat_path_relative` rewrites
`params.py` to `dat_path = 'recording.dat'`; phylib resolves relative paths
against the folder that holds `params.py`.

`preprocessing_report.json` contains recording metadata and one entry per
shank (`status`, `n_units`, `attempts[{gpu, free_vram_gib_at_start,
shared_gpu, result, duration_s}]`, `completed_at`, `error`). It also has
`runs[]`, one provenance record per run: versions, git commit, run-config
and params-file paths, effective params, GPUs, host and SLURM job. Shanks
skipped in a run keep their earlier entries. A session whose shanks are all
complete is not touched at all. Dry runs write `bad_channels.json` but no
report.

Logs: one run log per process (`run_kilosort4_<timestamp>_<jobid_task or
pid>.log`, under the first animal's output root), plus a per-session log
written through an extra handler while that session, or its Layer 2 retry,
is running.
