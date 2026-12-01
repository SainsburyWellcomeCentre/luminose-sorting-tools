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
multi-shank Neuropixels 2.0 Open Ephys recordings. It runs on a GPU
workstation or as a SLURM array (one task per session). Package name:
`luminose-sorting-tools`. Environment: uv with `uv.lock`; the venv lives
outside the repo.

## Files

| File | Role |
|---|---|
| `pipeline_config.py` | Run config, sorting params, discovery, GPU slot choice, disk estimate. No torch, and SI only lazily. |
| `01_run_kilosort4.py` | Pipeline: preprocessing, per-shank sorts in spawned subprocesses, OOM retries, reports |
| `00_check_environment.py` | Pre-flight checks |
| `curation.py` | `load_shank(shank_dir) -> (recording, sorting)` |
| `sorting_params.default.yml` | Only source of sorting defaults (`kilosort4`, `preprocessing`, `spikeinterface`) |
| `config.example.yml` | Run-config template; users copy it next to their data |
| `slurm/submit.sh` | Writes the task manifest, prints the disk estimate, runs `sbatch`; `--check` submits the env-check job |
| `slurm/run_kilosort_array.sbatch`, `slurm/check_environment.sbatch` | Job scripts; source `slurm/_activate_env.sh` (`LST_ENV`) and `slurm/_repo_dir.sh` |
| `tests/` | pytest, no GPU and no data needed |

## Invariants (full list: docs/development.md)

1. Quality settings are never lowered by the pipeline.
2. OOM retries use the same parameters, and run only when they can help:
   Layer 1 only if the GPU was shared, Layer 2 only if free VRAM was below
   the startup baseline.
3. One Kilosort4 sort per `spawn` subprocess, pinned with `CUDA_VISIBLE_DEVICES`.
4. Auto GPU slots come from per-GPU free VRAM ≥ `min_free_vram_gib`
   (default 8 GiB, about twice the measured 3–4 GiB peak per shank).
5. Atomic, host-aware session lock per `<session>/<stream>/`.
6. Headless env vars are set at import and in `slurm/_activate_env.sh`.
7. Exit 3 if any shank failed, after all sessions ran.

## Performance facts (details: docs/benchmarks.md)

- One shank peaks at 3–4 GiB GPU memory and up to 7 GiB RAM, whether or
  not it shares the GPU.
- A lone Kilosort4 sort uses only about a quarter of a large GPU (it is
  largely single-threaded Python). 4 sorts on one GPU sorted a session
  2.35× faster than one at a time; more than 4 is unmeasured.
- Sharing a GPU does not change results beyond Kilosort4's own run-to-run
  variation, which is real: re-sorting gives a different unit set.
- Writing `recording.dat` takes about a quarter of a lone sort and is
  CPU-bound with one worker; thread workers give byte-identical output.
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
