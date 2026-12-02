# Development

## Invariants

Change these only when asked to explicitly. Mechanisms:
[architecture.md](architecture.md).

1. **Quality is never lowered by the pipeline.** `cluster_downsampling` and
   `max_cluster_subset` are not in `sorting_params.default.yml`, so
   Kilosort4's defaults apply on every attempt, including retries. If a user
   sets them in a params file, that is logged as a user override. Do not
   add a retry-tier constant that lowers them.
2. **OOM retries at the same parameters, and only when they can help.** A
   shank goes to the Layer 1 serial retry only if it shared its GPU when it
   OOMed. It goes to the Layer 2 end-of-run retry only if free VRAM at the
   failed attempt was below the startup baseline minus the tolerance.
   Otherwise it is `failed`. The run never exits early on an OOM.
3. **One sort per spawned subprocess, pinned to one GPU** with
   `CUDA_VISIBLE_DEVICES`. `_SPAWN_LOCK` protects the env-var change. Never
   run Kilosort4 in the parent process.
4. **The scheduler never changes Kilosort4 parameters.** Parallelism only
   changes when and where a sort runs. Auto slots come from a per-sort GPU
   memory budget (`vram_per_sort_gib`, default 8, about twice the measured
   peak in [benchmarks.md](benchmarks.md)) applied to each GPU's free VRAM
   at start-up, at most `max_sorts_per_gpu` (4, the measured range) per GPU,
   then capped by CPUs ÷ 2 and RAM ÷ `ram_per_sort_gib`. Admission is by
   budget, not by a live free-memory check (Kilosort4 peaks late). Base
   these defaults on measurements, never on guesses. `max_parallel > 0` is
   an exact user override; `1` uses the GPU with most free VRAM.
5. **Session lock** per `<session>/<stream>/`: created atomically, and
   removed automatically only when its process on this host is dead, it is
   from an earlier run of this same SLURM job, or `squeue` says its SLURM
   job has ended. Any doubt keeps the lock. SIGTERM/SIGINT terminate the
   sort children and still remove the lock.
6. **Headless:** `QT_QPA_PLATFORM=offscreen`, `MPLBACKEND=Agg` and
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` are set with
   `setdefault` at import time and exported by `slurm/_activate_env.sh`.
   Without them Kilosort4's drift plots crash with a Qt/xcb error.
7. **Exit 3** when any shank ends `failed`, but only after every session
   has run.
8. **`recording.dat` is written outside the GPU slot,** in the main process
   with thread workers, and must stay byte-identical to the wrapper's
   one-worker write. Kilosort4 sorts the staged file; it is moved into
   `sorter_output/` only after a successful sort, and
   `spikeinterface_recording.json` must describe the raw-based recording.

## Conventions

- Both entry points take `-f/--file/--config`.
- `pipeline_config.py` must stay importable without torch, and without
  importing spikeinterface at module level. `--list-tasks` runs on login
  nodes.
- Warnings that must not pollute stdout go through `pc.warn` (stderr).
- Probe streams are recognised in one place, `pc.PROBE_STREAM_RE`
  (`Neuropix-PXI-<id>.Probe<letter>` and `OneBox-<id>.Probe<letter>`).
  Support for other acquisition hardware is added there, with a test in
  `tests/test_config.py`; nothing downstream depends on the source name.
- Sizes: bytes / 2**30, labelled GiB.
- `clog(console_msg, log, file_msg=...)`: rich text to the terminal, plain
  text to the log.
- Sorting params: `sorting_params.default.yml` is the only source of
  defaults. To add a new tunable, add it there and to the validators in
  `pipeline_config.py`.
- No machine paths, user names, node names, animal IDs or lab paths in the
  tree. Use the placeholders `ANIMAL01`, `/path/to/project/...`,
  `/ceph/<lab>/<project>/...`.
- Git: the maintainer commits. Agents do not commit, push or add
  attribution trailers.

## Dependencies

`pyproject.toml` is the only source; `uv.lock` is committed.

```bash
# edit pyproject.toml, then
uv lock
uv sync --locked    # from the repo; environment in <repo>/.venv
```

Environment location: on a workstation (and for development), the
environment is uv's default `<repo>/.venv`. On the HPC it lives at
`/ceph/python_envs/$USER/luminose-sorting-tools`, because compute nodes
must see it and home quotas are small. `slurm/_activate_env.sh` activates
that path (override with `LST_ENV`) and never looks at `<repo>/.venv`. Keep
README "Install on the HPC" and "Install on a workstation" consistent with
this split, and the "Update" and "Uninstall" sections of each with their
install steps.

uv on the HPC: users run `module load uv` by hand before any uv command,
never in `~/.bashrc`. The module sets `UV_CACHE_DIR` to the shared cache
`/ceph/python_envs/.uv-cache` (on the same filesystem as the environments,
so uv hardlinks) and a per-user `UV_PYTHON_INSTALL_DIR`. Users may also
export both themselves; the docs keep the cache on the shared path. Jobs
never need the module: they only activate the environment. Never tell users
to run `uv cache clean` on the HPC, since that cache is shared.

- `spikeinterface`, `kilosort` and `neo` are pinned exactly. neo 0.14.5+
  removed the `load_sync_channel` argument that SpikeInterface 0.104.3
  still passes. Re-check the neo pin whenever SpikeInterface is bumped.
- `six` is listed because SpikeInterface imports it when it reads Kilosort
  results (`core_tools.read_python`) but does not declare it. Without `six`,
  every sort ends `failed` after Kilosort4 has finished.
- torch comes from the `pytorch-cu128` index (`[tool.uv.sources]`). To
  target another CUDA build, change the index name and URL and run
  `uv lock` again. The build must match the oldest NVIDIA driver in use
  (`nvidia-smi` on a cluster GPU node).
- `environment.yml` is a conda fallback for one release; delete it after that.

## Tests

```bash
uv run pytest    # from the repo; uv sync installs the dev group by default
```

The tests need no GPU and no data. They cover the session and stream
filters, probe-stream discovery for PXI and OneBox recordings (neo stubbed), run-config loading (including the renamed key), params merging
and validation, the disk estimate, the capacity planner (slot table for
6–80 GB GPUs, CPU/RAM caps, overrides), `GpuBudgetPool` (admission,
blocking, idle-GPU wait, shutdown), the OOM retry rules and attempt
fields, the session lock (including SLURM staleness with a stubbed
`squeue`), SIGTERM handling (a real subprocess: sorts terminated, lock
removed, exit 143), the staged `recording.dat` write (byte identity with
the wrapper's write, move, provenance, cleanup; needs SpikeInterface),
`GpuActivity`, the `params.py` rewrite, and `slurm/submit.sh` and
`run_kilosort_array.sbatch` argument handling (with `sbatch` and `python`
stubbed). There is no CI.

## Manual verification checklist

Run after changing pipeline code, with a run config outside the repo:

1. `pytest`
2. `python 00_check_environment.py -f <config>`
3. `python 01_run_kilosort4.py -f <config> --list-tasks` (stdout: tasks
   only, `<animal>/<session>/<stream>`)
4. `python 01_run_kilosort4.py -f <config> --dry-run`: bad-channel counts,
   disk line, shanks at a time in the start-up panel
5. A full sort of one session. Check: `preprocessing_report.json` (attempts
   with `dat_write_s`, `sort_s`, `peak_vram_gib`; `runs[]` with
   `scheduling`), `params.py` has `dat_path = 'recording.dat'`, no
   `kilosort4_staging/` left, the end-of-run "Measured" line, a rerun skips
   the session and leaves the report unchanged, exit code 0. When the
   scheduler changed, compare with benchmarks.md ("Quality").
6. `curation.load_shank(<shank dir>)` returns a recording and a sorting;
   `phylib.io.model.load_model(<params.py>)` loads.
7. HPC: `slurm/submit.sh --check <config>`, then a one-session submission.

## Keeping docs in sync

- `README.md` (users), `docs/kilosort4-parameters.md` and
  `docs/spikeinterface-parameters.md` (every params-file key),
  `docs/architecture.md` (how it works), `docs/benchmarks.md` (measured
  speed and memory), this file (rules), `AGENTS.md` (orientation). State each fact in one place and link
  to it from the others.
- README layout, in this order: How it works · Requirements · Configuration
  (shared by both environments) · Running on the HPC (SLURM) · Running on a
  workstation · Outputs and curation · Troubleshooting (HPC, workstation,
  either) · Reference. Keep HPC and workstation material in their own
  sections, HPC first. Content that applies to both goes in the shared
  sections and is linked from the two run sections.
- Link to sections by name (e.g. "README: Reference"), never by number, in
  docs, code comments and messages.
- When a CLI flag, config key, params section, exit code or `submit.sh`
  option changes, update README "Reference" and the `--help` text together.
- When `sorting_params.default.yml`, a pinned SpikeInterface or Kilosort
  version, or the accepted params keys change, update the two parameter
  docs (defaults and the "Here" column).

### Writing style for user docs

- Plain language and short sentences, but keep every technical detail: the
  exact key, flag, path, number and command.
- Explain why when it isn't obvious, in one clause.
- Lead into lists and tables with a sentence; don't start a section with a
  bare fragment.
- Don't prescribe workflow habits the pipeline doesn't need (e.g. tmux,
  where to keep the config, which editor to use). State the requirement and
  let users organise their own work.
- Formatting: hard-wrap prose at about 76 columns, keep table cells short
  (move long explanations into a bullet list under the table), and put
  external links as reference-style definitions at the bottom of the file,
  so the raw Markdown reads cleanly in a terminal. Avoid raw HTML and
  GitHub-only syntax such as `> [!NOTE]`.
- Commands must be copy-pasteable, with `<placeholders>` for user values.
- Commands must work from any folder: call scripts as `<repo>/...` and use
  `uv sync --project <repo>`; never tell users to `cd` into the repo. Keep it
  that way in code too (`submit.sh` resolves the repo from its own path and a
  relative config from the caller's folder).
- In the HPC section, offer the interactive `srun` check before the batch
  `submit.sh --check`, which is the fallback when no GPU node is free.
- When OOM, GPU-slot, lock or disk logic changes, update architecture.md
  and, if a rule changed, the invariants above.
- Base memory and parallelism defaults on measurements in
  `docs/benchmarks.md`, not on guesses. When scheduling, the `recording.dat`
  write, or the Kilosort4/SpikeInterface versions change, re-measure (steps
  in benchmarks.md: "Re-measuring") and update it, together with any
  README numbers that quote it (Requirements, How work is scheduled,
  Parallel shanks, Run-config keys).
- Parallelism must never change sorting results beyond Kilosort4's own
  run-to-run variation. Check with the agreement comparison in
  benchmarks.md ("Quality") when the scheduler changes.

## Design history

- **Retry tier walk removed.** Lowering `cluster_downsampling` /
  `max_cluster_subset` after an OOM was replaced by deferred retries at the
  same settings.
- **Two instances sharing a GPU set** was the original cause of OOMs. The
  per-session lock fixed it. The lock is now atomic and host-aware so it
  also works across SLURM nodes.
- **Total-VRAM auto rule replaced** by a per-GPU free-VRAM threshold. Total
  VRAM across GPUs says nothing about whether one sort fits on one GPU.
- **Futile retries skipped.** Layer 1 and Layer 2 run only when the failed
  attempt had less VRAM available than the retry would have.
- **`min_free_vram_gib` default 10 → 8.** Measured peaks were 2.7–4.1 GiB
  per shank ([benchmarks.md](benchmarks.md)); 10 was a guess.
- **One slot per GPU replaced by a per-sort memory budget**
  (`min_free_vram_gib` → `vram_per_sort_gib`, old name still read with a
  notice). Auto mode used one slot per GPU however large it was; a 72 GB
  GPU sorted one shank at a time although 4 at once was 2.35× faster.
- **`recording.dat` written before the GPU slot** with thread workers
  instead of inside the sort child with one worker, which held the slot
  idle for about a quarter of a lone sort.
- **One SLURM task per probe stream** instead of per session, so the
  per-stream lock and the task match and two probes no longer run in
  series in one job.
- **Global shank queue across sessions not built.** Bad-channel detection
  takes ~30 s per session, so there is little to overlap; revisit only if
  measurements show gains above 4 sorts per GPU or a costly idle tail
  between sessions.
- **`slurm:` config key removed.** SLURM is detected from `SLURM_JOB_ID`.
- **conda/mamba replaced by uv** with a committed lock file.
- **OneBox recordings supported.** Discovery kept streams containing
  `Neuropix`, which skipped OneBox sessions (`OneBox-<id>.ProbeA`). It now
  keeps `Neuropix-PXI-<id>.Probe<letter>` and `OneBox-<id>.Probe<letter>`
  only, so NI-DAQ and OneBox ADC streams stay out. The output folder keeps
  the real stream name for traceability to the raw data.
