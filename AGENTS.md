# AGENTS.md

Orientation for coding agents. Users: [README.md](README.md). How it works:
[docs/architecture.md](docs/architecture.md). Rules, dependencies, tests:
[docs/development.md](docs/development.md). Measured speed and memory:
[docs/benchmarks.md](docs/benchmarks.md).

**Git:** the maintainer manages git. Never commit, push or rename remotes,
and never add agent attribution or co-author lines. When work is done, hand
over the exact git commands.

## What this is

A Kilosort4 (via SpikeInterface 0.104.3) spike-sorting pipeline for
multi-shank Neuropixels 2.0 Open Ephys recordings, acquired through a PXI
basestation with an NI-DAQ (`Neuropix-PXI-<id>.ProbeA` streams) or a OneBox
(`OneBox-<id>.ProbeA`). Both are handled identically after discovery
(`pc.is_probe_stream`); output folders keep the real stream name. It runs on a GPU
workstation or as a SLURM array (one task per probe stream). Package name:
`luminose-sorting-tools`. Environment: uv with `uv.lock`. On a
workstation (and for development) the venv is uv's default `<repo>/.venv`
(run tests with `uv run pytest`). On the HPC it lives outside
the repo, at the default path in `slurm/_activate_env.sh`, which the SLURM
scripts activate (`LST_ENV` overrides it); jobs never use `<repo>/.venv`.
HPC users run `module load uv` by hand before uv commands (not in
`~/.bashrc`); it sets a shared uv cache. README has Install, Update and
Uninstall sections for both the HPC and a workstation; keep them in step.
Details: docs/development.md ("Dependencies").

## Files

| File | Role |
|---|---|
| `pipeline_config.py` | Run config, sorting params, discovery, host resources, capacity plan (`plan_capacity`), disk estimate. No torch, and SI only lazily. |
| `01_run_kilosort4.py` | Pipeline: preprocessing, staged `recording.dat` write, `GpuBudgetPool`, per-shank sorts in spawned subprocesses, OOM retries, SIGTERM handling, reports |
| `00_check_environment.py` | Pre-flight checks |
| `curation.py` | `load_shank(shank_dir) -> (recording, sorting)` |
| `sorting_params.default.yml` | Only source of sorting defaults (`kilosort4`, `preprocessing`, `spikeinterface`) |
| `config.example.yml` | Run-config template; users copy it next to their data |
| `slurm/submit.sh` | Writes the task manifest (one line per probe stream), prints the disk estimate, runs `sbatch`; `--max-concurrent K` throttles the array; `--check` submits the env-check job |
| `slurm/run_kilosort_array.sbatch`, `slurm/check_environment.sbatch` | Job scripts; source `slurm/_activate_env.sh` (`LST_ENV`) and `slurm/_repo_dir.sh` |
| `tests/` | pytest, no GPU and no data needed |

## Invariants (full list: docs/development.md)

1. Quality settings are never lowered by the pipeline, and the scheduler
   never changes Kilosort4 parameters: it only decides when and where.
2. OOM retries use the same parameters, and run only when they can help:
   Layer 1 only if the GPU was shared, Layer 2 only if free VRAM was below
   the startup baseline.
3. One Kilosort4 sort per `spawn` subprocess, pinned with `CUDA_VISIBLE_DEVICES`
   (mapped through the parent's own list).
4. Auto slots per GPU = min(`max_sorts_per_gpu` 4, max(1, ⌊(free − 1) /
   `vram_per_sort_gib` 8⌋)) for GPUs with ≥ `min_gpu_gib` 5 free, capped by
   CPUs ÷ 2 and RAM ÷ `ram_per_sort_gib`. Admission is by budget.
5. Atomic, host- and SLURM-aware session lock per `<session>/<stream>/`;
   SIGTERM stops sorts and removes it.
6. Headless env vars are set at import and in `slurm/_activate_env.sh`.
7. Exit 3 if any shank failed, after all sessions ran.
8. `recording.dat` is written before the GPU slot, with threads, byte-identical
   to the wrapper's write; moved into `sorter_output/` only after success.

## Performance facts (details: docs/benchmarks.md)

- One shank peaks at 3–4 GiB GPU memory and up to 7.5 GiB RAM, whether or
  not it shares the GPU. Every attempt records its own peaks in
  `preprocessing_report.json`.
- A lone Kilosort4 sort uses only about a quarter of a large GPU (it is
  largely single-threaded Python). 4 sorts on one GPU sorted a session
  2.35× faster than one at a time; more than 4 is unmeasured.
- Sharing a GPU does not change results beyond Kilosort4's own run-to-run
  variation, which is real: re-sorting gives a different unit set.
- Writing `recording.dat` with one worker took about a quarter of a lone
  sort (CPU-bound); the pipeline now writes it with threads outside the GPU
  slot, which gives byte-identical output.
- Base defaults on these measurements. When you change scheduling or the
  write, or bump Kilosort4/SpikeInterface, re-measure and update
  benchmarks.md.

## Checks before handing over

`pytest`, and for pipeline changes the manual checklist in
docs/development.md. Keep README "Reference" in sync with the CLI and config
keys, and the docs/*-parameters.md files in sync with the params keys. Do not put machine paths, user names, node names, animal IDs or lab
paths in the tree.

## Writing user docs

Follow the README layout and writing style in docs/development.md ("Keeping
docs in sync"). In short: HPC section before workstation section, shared
material in shared sections, plain language without dropping technical
detail, no workflow habits the pipeline doesn't need, commands that work
from any folder (`<repo>/...`, no `cd` into the repo), and link to sections
by name, never by number.
