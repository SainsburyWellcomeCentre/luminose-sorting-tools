# Architecture

How `01_run_kilosort4.py` works. For usage see the [README](../README.md).
For rules about changing it see [development.md](development.md).

## Modules

| File | Imports | Role |
|---|---|---|
| `pipeline_config.py` | stdlib, PyYAML; spikeinterface lazily | Run config, sorting params, discovery, host resources, capacity plan, disk estimate |
| `01_run_kilosort4.py` | torch/SI lazily (`_import_heavy`) | Sorting pipeline |
| `00_check_environment.py` | torch, SI | Pre-flight checks |
| `curation.py` | SI only | `load_shank()` for curation |
| `slurm/submit.sh` | bash | Task manifest, disk estimate, `sbatch` |
| `slurm/run_kilosort_array.sbatch` | bash | One array task = one manifest line (`<animal>/<session>/<stream>`) |
| `slurm/check_environment.sbatch` | bash | Env check on a GPU node |
| `slurm/_activate_env.sh`, `_repo_dir.sh` | bash | Shared venv activation (`LST_ENV`) and repo-root resolution |

## Flow

```
main
 ├─ load_config ─ discover_jobs (per animal) ─ --stream filter
 │                                                ← --list-tasks / --estimate-disk exit here
 ├─ _import_heavy, load_sorting_params (+ KS4 key validation from SI)
 ├─ detect_gpus (nvidia-smi, no CUDA context) → plan_capacity → GpuBudgetPool
 │    baseline = free VRAM per GPU at start-up
 ├─ disk_preflight (block on workstation TTY, warn otherwise)
 ├─ install SIGTERM / SIGINT handler
 ├─ for job: run_session
 │    ├─ acquire_session_lock(<session>/<stream>/.sort.lock)
 │    └─ _sort_session
 │         ├─ read_openephys; all shanks complete → return (report untouched)
 │         ├─ phase_shift; detect_bad_channels_per_shank
 │         ├─ ThreadPoolExecutor (slots + 1 workers), per shank:
 │         │    prepare_shank: skip checks, write kilosort4_staging/ (no GPU)
 │         │    → gpu_pool.acquire → sort_shank (spawned child) → release
 │         ├─ Layer 1 serial retry (reuses the staged file)
 │         └─ write_report (merge with existing)
 ├─ cross_session_oom_retry (Layer 2)
 └─ release staging, summary, measured peaks, failure panel, exit 0 / 3
```

## Discovery

`iter_session_dirs` lists the raw root, applies the `<animal>_*` prefix rule
when `raw_data_path` has no `{animal}`, and then applies `session_matches`.
`discover_jobs` takes the first `Record Node *`, asks neo for streams, and
keeps the probe streams (`is_probe_stream`): a folder name that matches
`Neuropix-PXI-<id>.Probe<letter>` (PXI basestation, usually with an NI-DAQ
card for sync) or `OneBox-<id>.Probe<letter>` (OneBox). The NI-DAQ stream
(`NI-DAQmx-<id>.<card>`) and the OneBox ADC stream (`OneBox-<id>.OneBox-ADC`)
are left out. Everything after discovery is the same for both sources:
SpikeInterface reads the probe, gains and `inter_sample_shift` from
`settings.xml` either way. The stream folder is found per session, so a
probe on a different PXI slot is still found, and it names the output
folder (`<session>/<stream>/`), which keeps the link to the raw data.
Skipped folders are reported on stderr with the streams that were found,
which keeps stdout clean for `--list-tasks`.

## Preprocessing

- `phase_shift` on the full probe. The result stays int16.
- Bad channels: `bandpass_filter(freq_min, freq_max)` on a copy, split by
  `group` (shank), then `detect_bad_channels(**bad_channels)` per shank. The
  unfiltered phase-shifted recording minus bad channels goes to Kilosort4,
  which applies its own filtering, CAR, whitening and drift correction.
- Fewer than `min_good_channels` good channels → `skipped_too_few_channels`.

## Capacity plan and GPU budget

The scheduler decides only when and where a sort runs, never how: it
never touches Kilosort4 parameters.

`pc.plan_capacity(devices, cpus, ram_gib, cfg)` is a pure function (no GPU
calls, fully unit-tested):

- **Auto (`max_parallel: 0`).** Each GPU with free VRAM at start-up ≥
  `min_gpu_gib` (5) gets min(`max_sorts_per_gpu`, max(1, ⌊(free − 1 GiB) /
  `vram_per_sort_gib`⌋)) slots (`GPU_RESERVE_GIB` = 1). The total is capped
  by CPU (`available_cpus() // 2`) and RAM ((`available_ram_gib()` − 2) //
  `ram_per_sort_gib`); slots are taken back from the GPU with the most.
  No qualifying GPU → `CapacityError` (exit 1, message lists every GPU).
  The plan records which limit applied (`binding`) for the start-up panel.
- **`max_parallel: N`.** Exactly N slots, round-robin over GPUs ordered by
  free VRAM. RAM and VRAM shortfalls only warn.
- **CPU threads.** Each sort child calls `torch.set_num_threads(max(2,
  cpus // total))`.

`available_cpus()` uses `os.sched_getaffinity`, so SLURM cgroups and
`taskset` are respected. `available_ram_gib()` is the smallest of
`MemAvailable`, the cgroup v2 `memory.max − memory.current` (walking up the
hierarchy) and `SLURM_MEM_PER_NODE`.

`GpuBudgetPool(per_gpu)` admits sorts by budget accounting: `acquire()`
reserves a slot on the GPU with the most slots left and blocks on a
condition variable when all are taken. Kilosort4 peaks late (clustering),
so a live free-memory check at launch cannot see a sibling's future peak;
the budget is the admission rule. Only when the GPU has no reservation of
ours is live free memory checked: below min(`vram_per_sort_gib`, startup
baseline − 0.3 GiB) the sort waits (`wait_for_vram`, 15 s polls, up to
`gpu_wait_timeout_s`) and then starts anyway. The baseline cap stops a
small GPU from waiting for memory it never had.

A sort runs on exactly one GPU, and VRAM is not pooled across GPUs.
Sessions run one after another, so shanks only run in parallel within a
session. Measured memory and scaling: [benchmarks.md](benchmarks.md).

### GPU queries without a CUDA context

`detect_gpus` reads names and UUIDs from `torch.cuda.get_device_properties`
(which opens no context) and free/total memory from `nvidia-smi
--query-gpu=uuid,memory.free,memory.total`, matched by UUID. Later live
checks use the same query. Without `nvidia-smi` or a UUID match (e.g.
MIG), `torch.cuda.mem_get_info` is the fallback; that opens a context of
about 0.3 GiB per GPU in the main process.

## `recording.dat` write stage

Kilosort4 sorts from a binary file. The SpikeInterface wrapper would write
it inside the sort child with one worker, holding the GPU slot for about a
quarter of a lone sort. Instead (when `use_binary_file` is not `false`):

1. `prepare_shank` writes the cleaned shank recording with
   `recording.save(format="binary", folder=shank<N>/kilosort4_staging,
   pool_engine="thread", n_jobs=cpus // workers)` before taking a GPU
   slot. Thread workers give the same bytes as the wrapper's one-worker
   `write_binary_recording` (unit test on synthetic data; measured on real
   data in [benchmarks.md](benchmarks.md#writing-recordingdat)). Any
   existing staging folder is deleted first, so a partial write is never
   reused.
2. The child receives the `BinaryFolderRecording`. It is binary-compatible,
   so the wrapper sorts from that file and writes nothing.
3. After a successful sort, `finalize_staged_recording` moves
   `traces_cached_seg0.raw` to `sorter_output/recording.dat` (same
   filesystem, `os.replace`) and runs `make_dat_path_relative`, or deletes
   it with `keep_recording_dat: false`. It then rewrites
   `kilosort4/spikeinterface_recording.json` from the raw-based recording,
   so `curation.load_shank` can rebuild the sorted recording without the
   `.dat`. (`ops.npy` still names the staging path; Phy and `load_shank`
   use `params.py`.)
4. A deferred shank keeps its staged file for Layer 1/2, so a retry does
   not write again. `release_prep` deletes the staging folder of every
   shank that will not be retried, and the end of `main` releases the rest.
   A shank found complete on a later run has any leftover staging folder
   removed.

`_sort_session` runs `slots + 1` worker threads: the extra worker writes
the next shank while the sorts run and then waits in `acquire()`, so on a
one-slot GPU the write overlaps the previous sort. The staging folder sits
next to `kilosort4/` because `run_sorter(remove_existing_folder=True)`
deletes `kilosort4/` when it starts.

## Subprocess isolation

`_run_sorter_isolated` pickles the recording and starts a `spawn` child
with `CUDA_VISIBLE_DEVICES` set to that GPU (`child_visible_device` maps
our device index through the parent's own `CUDA_VISIBLE_DEVICES`, e.g.
SLURM's `2,3`); the child sees it as `cuda:0`. It runs
`run_sorter("kilosort4", ...)` with `n_jobs=1` (more workers would each
open a CUDA context). When the child exits, its whole CUDA context is
freed, so fragmentation never builds up across shanks. `_SPAWN_LOCK` makes
setting the env var and calling `Process.start()` atomic across shank
threads. The result comes back over a queue with status `ok | oom | fail`;
an OOM is recognised from the exception text and traceback.

The child also measures itself and adds to the result: `sort_s`,
`peak_rss_gib` (`ru_maxrss`), `peak_torch_reserved_gib`
(`torch.cuda.max_memory_reserved`) and `peak_vram_gib`. The last comes from
a thread sampling `nvidia-smi --query-compute-apps` for the child's PID
every 2 s (includes the CUDA context, so it is what a GPU must have free);
without `nvidia-smi` it is the torch peak + 0.5 GiB
(`peak_vram_source` says which).

## Shutdown

`main` installs a handler for SIGTERM (SLURM time limit, `scancel`) and
SIGINT. It sets `_SHUTDOWN`, terminates every live sort child
(`_LIVE_PROCS`) and raises `ShutdownRequested` (a `SystemExit`, code 128 +
signal) in the main thread. Workers that notice the flag (before a write,
in `acquire()`, before a spawn, in `wait_for_vram`) raise it too.
`_sort_session` cancels queued shanks without waiting for running writes,
`run_session`'s `finally` removes the lock, and `main` exits with
`os._exit(143)` so in-flight write threads cannot delay the exit past
SLURM's kill timeout. A partial staging folder is removed by the next run.

## OOM retries

Every attempt uses the same parameters. Kilosort4's `cluster_downsampling`
/ `max_cluster_subset` defaults stay as they are unless the user sets them
explicitly.

At each attempt `sort_shank` records the GPU's free VRAM and whether
another sort was running on the same GPU (`GpuActivity`). On OOM:

| Situation at the failed attempt | Outcome |
|---|---|
| Shared the GPU with a sibling sort | `oom_deferred` → **Layer 1**: serial retry after the session's workers finish |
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
`failed` or passed on to Layer 2. Both layers reuse the shank's staged
`recording.dat`. "Shared" means another of this run's sorts overlapped on
that GPU (`GpuActivity`); a budget that is too tight therefore costs a
serial retry, never quality.

## Session lock

`<session>/<stream>/.sort.lock` is created with `O_CREAT | O_EXCL` and
holds JSON `{host, pid, slurm_job_id, started}`. An existing lock is stale,
and taken over with a log line, when:

- it is from this host and its PID is dead;
- it has this process's `SLURM_JOB_ID` but another host or PID (the job
  was requeued, so the earlier run is gone);
- it is from another host with a `slurm_job_id` that `squeue -h -j <id>`
  no longer lists (empty output, or `Invalid job id` once the job has aged
  out of slurmctld).

Any doubt (no `squeue`, controller unreachable, no job ID) keeps the lock;
the message shows the `rm` command. The lock protects a session folder (one
probe of one session, which is also one SLURM task), not a GPU or a shank.
`run_session` removes it in a `finally`, which also runs on SIGTERM
([Shutdown](#shutdown)).

## Disk preflight

`estimate_job_bytes`: for each pending shank, raw bytes × shank channels /
probe channels. Bad channels are not subtracted, so this is an upper bound.
With `keep_recording_dat` the per-shank amounts add up. Without it, only
the largest `staged_files_at_once(slots)` files exist at once: one per
running sort plus the one written ahead. (Shanks deferred to Layer 2 keep
their staged file until the end of the run; that rare extra is not
counted.) Completed shanks are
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

The pipeline sets `delete_recording_dat = not keep_recording_dat` (it only
matters with `use_binary_file: false` off the staged path). After a
successful sort with the file kept, `make_dat_path_relative` rewrites
`params.py` to `dat_path = 'recording.dat'`; phylib resolves relative paths
against the folder that holds `params.py`.

`preprocessing_report.json` contains recording metadata and one entry per
shank (`status`, `n_units`, `attempts[{gpu, free_vram_gib_at_start,
shared_gpu, result, started, duration_s, dat_write_s, sort_s,
peak_vram_gib, peak_vram_source, peak_torch_reserved_gib, peak_rss_gib}]`,
`completed_at`, `error`). `started` is taken before the sort;
`dat_write_s` is on the first attempt only. It also has `runs[]`, one
provenance record per run: versions, git commit, run-config and
params-file paths, effective params, GPUs, the capacity plan
(`scheduling`: slots per GPU, binding limit, CPUs, RAM, threads per sort),
host and SLURM job.

At the end of a run `print_resource_summary` prints the largest
`peak_vram_gib` and `peak_rss_gib` and compares `vram_per_sort_gib` with
twice the peak (rounded up). It is advice only; nothing is learned or
changed automatically. Shanks
skipped in a run keep their earlier entries. A session whose shanks are all
complete is not touched at all. Dry runs write `bad_channels.json` but no
report.

Logs: one run log per process (`run_kilosort4_<timestamp>_<jobid_task or
pid>.log`, under the first animal's output root), plus a per-session log
written through an extra handler while that session, or its Layer 2 retry,
is running.
