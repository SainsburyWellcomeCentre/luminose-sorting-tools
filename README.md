# luminose-sorting-tools

Kilosort4 spike sorting for multi-shank Neuropixels 2.0 recordings (Open
Ephys Binary), run through SpikeInterface on a GPU workstation or a SLURM
cluster. One run config drives both.

1. [What it does](#1-what-it-does)
2. [Requirements](#2-requirements)
3. [Install](#3-install)
4. [Configure](#4-configure)
5. [Check the environment](#5-check-the-environment)
6. [Run](#6-run)
7. [Monitor and logs](#7-monitor-and-logs)
8. [Outputs and curation](#8-outputs-and-curation)
9. [Troubleshooting](#9-troubleshooting)
10. [Reference](#10-reference)

Developer material: [docs/architecture.md](docs/architecture.md),
[docs/development.md](docs/development.md).

---

## 1. What it does

For every session (one Open Ephys `Record Node *` folder) and every
Neuropixels stream in it:

1. `phase_shift`: corrects the NP2.0 ADC multiplexing delay between channels.
2. Bad-channel detection **per shank** on a 300–9000 Hz band-passed copy
   (`coherence+psd`). Detection across all shanks at once flags most
   channels, because channels on different shanks are not coherent.
3. One Kilosort4 sort per shank on the remaining channels, at Kilosort4's
   clustering quality defaults. Kilosort4 does its own high-pass filter,
   CAR, whitening and drift correction, so these are not applied beforehand.

Shanks sort in parallel across GPUs. A sort that runs out of GPU memory is
retried later at the same settings; quality settings are never lowered
([architecture](docs/architecture.md#oom-retries)). Sorted shanks are
skipped on reruns.

## 2. Requirements

| | |
|---|---|
| Data | Open Ephys Binary, `<raw-root>/<session>/Record Node */experiment*/recording*/continuous/Neuropix-*/` |
| GPU | NVIDIA, about 10 GiB free VRAM per concurrent shank sort ([`min_free_vram_gib`](#run-config-keys)) |
| Driver | NVIDIA driver with CUDA 12.8 support (R570 or newer) |
| Disk | About the raw session size per session when `keep_recording_dat: true` ([§8](#8-outputs-and-curation)); checked before sorting |
| Software | Linux, [uv](https://docs.astral.sh/uv/getting-started/installation/); uv installs Python 3.11 and all packages |

A sort uses one GPU. VRAM cannot be pooled across GPUs, so more GPUs means
more shanks in parallel, not more memory per shank.

## 3. Install

Install uv: <https://docs.astral.sh/uv/getting-started/installation/>
(on the HPC: `module load uv`; check the name with `module avail uv`).

**HPC only, once:** keep uv's cache and Python builds out of the home quota
by adding these lines to `~/.bashrc` or `~/.zshrc`. They are uv's own
storage settings and apply to all uv use. Nothing project-specific goes in
shell rc files.

```bash
export UV_CACHE_DIR=/ceph/python_envs/$USER/.uv-cache           # same filesystem as envs → hardlinks
export UV_PYTHON_INSTALL_DIR=/ceph/python_envs/$USER/.uv-python  # visible from compute nodes
```

Clone and install. The environment lives outside the repo:

```bash
git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git
cd luminose-sorting-tools

# HPC (login node)
UV_PROJECT_ENVIRONMENT=/ceph/python_envs/$USER/luminose-sorting-tools uv sync --locked
source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate

# Workstation
UV_PROJECT_ENVIRONMENT=~/python_envs/luminose-sorting-tools uv sync --locked
source ~/python_envs/luminose-sorting-tools/bin/activate
```

- Set `UV_PROJECT_ENVIRONMENT` inline as shown. Do not export it: an
  exported value would apply to every uv project.
- Confirm with SWC scientific computing that `/ceph/python_envs` is the
  right place for environments.
- SLURM jobs only activate the venv. Compute nodes do not need `module load uv`.
- Another location also works: use that path above, and pass
  `LST_ENV=<path>` when you submit, e.g. `LST_ENV=<path> slurm/submit.sh ...`.
- Update after a `git pull`: re-run the same `uv sync --locked` line.
- `environment.yml` (conda) is still there as a fallback for this release
  only. It does not use the lock file.

## 4. Configure

There are two files:

- **Run config:** what to sort and where. Copy the example next to the
  data, not into the repo:

  ```bash
  cp config.example.yml /path/to/project/sorting_config.yml
  ```

  Set `animals`, `raw_data_path` and `output_path`. The example uses this
  layout:

  ```yaml
  raw_data_path: /path/to/project/rawdata/{animal}/<raw-folder>
  output_path:   /path/to/project/derivatives/{animal}/kilosort4
  ```

  The pipeline works with any layout. All keys: [§10](#run-config-keys).

- **Sorting params (optional):** how to sort. Defaults are in
  `sorting_params.default.yml`. To change any of them, create a file with
  only the keys you want to change and point `params_file:` at it, or pass
  `--params PATH`:

  ```yaml
  # /path/to/project/sorting_params.yml
  kilosort4:
    nblocks: 1
  ```

  [§10](#sorting-params-file) lists the sections and how files are merged.

To choose sessions, use `sessions:` in the run config (dates and/or exact
folder names) or `--session NAME` for one run. Check the selection with:

```bash
python 01_run_kilosort4.py -f /path/to/project/sorting_config.yml --list-tasks
```

## 5. Check the environment

`00_check_environment.py` checks package versions against `pyproject.toml`,
every GPU's free VRAM, the config and params files, that the output root is
writable, session discovery and disk space. It exits 1 if something
required is missing.

**Workstation:**

```bash
python 00_check_environment.py -f /path/to/project/sorting_config.yml
```

**HPC, batch (recommended):** runs on a GPU node, prints the task list, and
with `DRY_RUN_FIRST=1` also dry-runs the first task.

```bash
slurm/submit.sh --check /ceph/<lab>/<project>/sorting_config.yml
DRY_RUN_FIRST=1 slurm/submit.sh --check /ceph/<lab>/<project>/sorting_config.yml
cat slurm/logs/check_<jobid>.out
```

**HPC, interactive:**

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
cd luminose-sorting-tools
python 00_check_environment.py -f /ceph/<lab>/<project>/sorting_config.yml
```

Then check bad-channel counts without sorting. A dry run needs no GPU:

```bash
python 01_run_kilosort4.py -f <config> --dry-run
```

2–15 % bad channels per shank is typical.

## 6. Run

### 6a. Workstation

```bash
tmux new -s sorting
source ~/python_envs/luminose-sorting-tools/bin/activate
cd luminose-sorting-tools
python 01_run_kilosort4.py -f /path/to/project/sorting_config.yml
# detach: Ctrl-b d · reattach: tmux attach -t sorting
```

- If the estimated disk need exceeds the free space at `output_path`, the
  run stops before sorting and asks for another output path (used for this
  run; it prints the config line to make it permanent). Without a terminal
  it exits instead.
- Run one instance per session. A `.sort.lock` in each
  `<session>/<stream>/` folder refuses a second run on the same session.
  To give separate instances different GPUs, set `CUDA_VISIBLE_DEVICES`
  per instance.
- Useful flags: `--session NAME`, `--overwrite`, `--max-parallel N`,
  `--params PATH` ([§10](#cli-01_run_kilosort4py)).

### 6b. HPC (SLURM)

```bash
cd luminose-sorting-tools
slurm/submit.sh /ceph/<lab>/<project>/sorting_config.yml
```

`submit.sh` writes the task list to `slurm/logs/<timestamp>_tasks.txt` (one
`<animal>/<session>` per line), prints the disk estimate and free space,
then submits one array task per line. Each task sorts all shanks of its
session. The task list is fixed at submit time, so sessions added later do
not shift the indices.

Change resources for one submission. Defaults are in
`slurm/run_kilosort_array.sbatch`: `gpu` partition, 1 GPU, 8 CPUs, 64 GB,
24 h.

```bash
slurm/submit.sh --gres gpu:<type>:1 --time 48:00:00 --mem 128G <config>
slurm/submit.sh <config> -- --overwrite          # arguments after -- go to every task
```

- Re-run one session: `slurm/submit.sh <config> -- --session <name>` also
  submits one task per session in the config. Instead, set `sessions:` to
  that session in a copy of the config, or use the raw `sbatch` form below
  with a one-line task file.
- To use the default 1-GPU allocation, keep `max_parallel: 0` (auto). To
  sort shanks in parallel inside a task, request a GPU with enough memory
  and pass `-- --max-parallel N`.
- Raw `sbatch` without `submit.sh` (it requires an array and a task file):

  ```bash
  mkdir -p slurm/logs
  python 01_run_kilosort4.py -f <config> --list-tasks > slurm/logs/tasks.txt
  sbatch --array=0-$(( $(wc -l < slurm/logs/tasks.txt) - 1 )) \
         --export=ALL,CONFIG_FILE=<abs-config>,TASK_FILE=$PWD/slurm/logs/tasks.txt,REPO_DIR=$PWD \
         --output=slurm/logs/ks4_%A_%a.out --error=slurm/logs/ks4_%A_%a.err \
         slurm/run_kilosort_array.sbatch
  ```

## 7. Monitor and logs

| What | Where |
|---|---|
| Run log (whole run) | `<output_path of first animal>/logs/run_kilosort4_<timestamp>_<job or pid>.log` |
| Session log | `<output>/<session>/<stream>/logs/sort_<timestamp>_<job or pid>.log` |
| SLURM stdout/stderr | `slurm/logs/ks4_<jobid>_<index>.out` / `.err` |
| Per-shank outcome, versions, params, VRAM per attempt | `<output>/<session>/<stream>/preprocessing_report.json` |

```bash
squeue -u $USER                                   # queued / running
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f slurm/logs/ks4_<jobid>_<index>.out
nvidia-smi                                        # workstation GPU use
```

Exit codes: `0` ok · `1` setup error (no CUDA, no sessions, not enough disk
without a terminal) · `3` at least one shank `failed`. All other shanks and
sessions finish before the run exits, and a skipped shank is not a failure.
In `sacct`, a task that exited with 3 shows `FAILED` with `ExitCode 3:0`.

## 8. Outputs and curation

```
<output_path>/
  logs/run_kilosort4_<tag>.log
  <session>/<stream>/                    e.g. Neuropix-PXI-110.ProbeA
    preprocessing_report.json            per-shank status, units, attempts, provenance
    logs/sort_<tag>.log
    .sort.lock                           only while a run is sorting this session
    shank<N>/
      bad_channels.json                  bad channels only: {"CH12": "dead", ...}
      kilosort4/
        spikeinterface_recording.json    lazy recipe for the sorted recording
        sorter_output/                   Kilosort4 / Phy files
          params.py                      dat_path = 'recording.dat' (relative)
          recording.dat                  with keep_recording_dat: true
          spike_times.npy, spike_clusters.npy, cluster_KSLabel.tsv, ...
```

`recording.dat` is the data Kilosort4 sorted (phase-shifted, bad channels
removed, int16, not filtered). Its size is about raw size × good channels /
all channels. `params.py` points to it by a relative path, so the
`sorter_output/` folder stays usable after it is moved. With
`keep_recording_dat: false` the file is deleted after sorting, which saves
the disk space, but Phy then cannot show waveforms or traces.

Bad-channel labels: `dead` (flat or disconnected), `noise` (high-amplitude
noise), `out` (outside the brain).

**Phy.** Use a separate small environment, because Phy's Qt pins clash
with this project's packages:

```bash
uv venv ~/python_envs/phy --python 3.11
source ~/python_envs/phy/bin/activate
uv pip install --pre phy
phy template-gui <output>/<session>/<stream>/shank0/kilosort4/sorter_output/params.py
```

**spikeinterface-gui via a SortingAnalyzer.** Build the analyzer in this
project's environment:

```python
import spikeinterface.full as si
from curation import load_shank

shank = "<output>/<session>/<stream>/shank0"
rec, sorting = load_shank(shank)                 # KSLabel kept as a unit property
rec = si.common_reference(si.bandpass_filter(rec, freq_min=300, freq_max=6000))
an = si.create_sorting_analyzer(sorting, rec, format="binary_folder", folder=f"{shank}/analyzer")
an.compute(["random_spikes", "waveforms", "templates", "noise_levels", "spike_amplitudes",
            "unit_locations", "correlograms", "template_similarity", "quality_metrics"])
```

Open it from a separate environment: `uv pip install "spikeinterface==0.104.3"
spikeinterface-gui PySide6`, then `sigui <shank>/analyzer`.

**Plain Python.** `load_shank(shank_dir)` returns `(recording, sorting)`.
Without `recording.dat`, the recording is rebuilt from the raw data. If the
raw data moved, pass `path_map={"/old/prefix": "/new/prefix"}`.

## 9. Troubleshooting

| Symptom | Env | Cause | Fix |
|---|---|---|---|
| `CUDA not available — aborting` | both | CPU-only torch, wrong env, or the driver is too old for CUDA 12.8 | Activate the env; `nvidia-smi` (driver R570+); run `00_check_environment.py`. On the HPC, run on a GPU node. |
| Shank `FAILED` … `CUDA OOM at quality defaults` | workstation | GPU too small for this shank, or other processes hold VRAM | `nvidia-smi`, free the GPU, re-run (completed shanks are skipped); else use a larger GPU or the HPC |
| same | HPC | Allocated GPU too small | `slurm/submit.sh --gres gpu:<larger-type>:1 <config> -- --session <name>` |
| `WARN … below min_free_vram_gib` at start | both | No GPU has the configured free VRAM | Free VRAM or accept the risk. Lower `min_free_vram_gib` only if this recording is known to fit. |
| `SKIP <session>: locked by host … PID …` | both | Another run is sorting that session, or a run on another node died | Wait; if that process is gone, run the printed `rm '<lock>'`. Same-host stale locks are removed automatically. |
| `Not enough disk space under …` | workstation | Estimated need > free space | Give another output path at the prompt, free space, or set `keep_recording_dat: false` |
| Session missing from `--list-tasks` | both | Path, `animals` or `sessions` filter, no `Record Node *`, or no Neuropixels stream | The reason is printed on stderr; fix the config |
| `unknown kilosort4 keys [...]` | both | Typo or unsupported key in a params file | Use a key from the printed list |
| Package `FAIL … pyproject.toml pins …` | both | Env out of date | Re-run the `uv sync --locked` line from §3 |
| `No virtual environment at …` | HPC | Env not installed at the default path | Install it (§3) or pass `LST_ENV=<path>` |
| `Not an array job` / `TASK_FILE is not set` | HPC | `sbatch` called directly | Use `slurm/submit.sh`, or see the raw form in §6b |
| `Could not load the Qt platform plugin "xcb"` | both | Plotting without a display | Both scripts set `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg`; export them if you call Kilosort4 yourself |
| Phy shows no waveforms | both | `recording.dat` deleted (`keep_recording_dat: false`) or `sorter_output/` split up | Re-sort that shank with `--overwrite` and `keep_recording_dat: true`; move `sorter_output/` as a whole |
| Rerun prints `SKIPPED` | both | Shank already sorted | Expected; `--overwrite` re-sorts |

## 10. Reference

### CLI: `01_run_kilosort4.py`

| Flag | Effect |
|---|---|
| `-f, --file, --config PATH` | Run config (required) |
| `--params PATH` | Sorting-params file; replaces `params_file` from the run config |
| `--dry-run` | Preprocess and detect bad channels only; writes `bad_channels.json`; no CUDA needed |
| `--overwrite` | Re-sort shanks that already have output |
| `--animal ID` | Only this animal (must be in `animals`) |
| `--session NAME` | Only this exact session folder; replaces `sessions` |
| `--max-parallel N` | Overrides `max_parallel` |
| `--min-free-vram GIB` | Overrides `min_free_vram_gib` |
| `--list-tasks` | Print `<animal>/<session>` per line and exit (fast; no GPU) |
| `--estimate-disk` | Print the per-session and total disk estimate and free space, then exit |

`00_check_environment.py` takes only `-f`.

### Run-config keys

| Key | Default | Meaning |
|---|---|---|
| `animals` | required | Animal ID or list of IDs |
| `raw_data_path` | required | Folder containing session folders; `{animal}` is substituted. Without `{animal}`, only `<animal>_*` folders are used for each animal. |
| `output_path` | required | Output root; `{animal}` is substituted |
| `sessions` | `[]` | Filter: `YYYY-MM-DD` (every session that day) or exact folder names; combined with OR; empty = all |
| `max_parallel` | `0` | `0` = one slot per GPU with ≥ `min_free_vram_gib` free; if none has that much, one slot on the GPU with most free VRAM and a warning. `N` = N slots, most-free GPU first, round-robin (`1` = serial on the most-free GPU). |
| `min_free_vram_gib` | `10` | Free VRAM a GPU needs at startup to get an auto slot. A 10 GB card (~9.4 GiB free) is flagged as marginal. |
| `keep_recording_dat` | `true` | Keep `sorter_output/recording.dat` for Phy ([§8](#8-outputs-and-curation)) |
| `params_file` | none | Sorting-params override file, relative to the run config's folder |

A run config from older versions may still contain a `slurm:` key. It is
ignored with a notice, because SLURM is detected from `SLURM_JOB_ID`. Any
other unknown key is an error.

### Sorting-params file

Merge order: `sorting_params.default.yml`, then either `params_file` or
`--params` (`--params` wins; the two are not stacked). Nested mappings
merge key by key. The effective values go to the run log and to
`preprocessing_report.json`.

| Section | Keys |
|---|---|
| `kilosort4` | Any key of SpikeInterface's `Kilosort4Sorter.default_params()`; unknown keys are rejected with the valid list. The pipeline sets `delete_recording_dat` (from `keep_recording_dat`) and `n_jobs` (1). Setting `cluster_downsampling` / `max_cluster_subset` is allowed and logged as a user override; the pipeline itself never lowers them. |
| `preprocessing` | `phase_shift` (bool) · `bad_channels` (kwargs for `detect_bad_channels`: `method`, `seed`, …) · `bad_channel_filter` (`freq_min`, `freq_max`) · `min_good_channels` |
| `spikeinterface` | `n_jobs` (parent-process I/O; `null` = min(8, CPUs)) · `chunk_duration` |

Default Kilosort4 values: `nblocks: 5`, `Th_universal: 9`, `Th_learned: 8`,
`batch_size: 60000`, `do_CAR: true`. `nblocks` sets the number of
non-rigid drift blocks per shank. On a ~720 µm, 96-channel NP2.0 shank, 5
blocks are ~150 µm each, which gives fewer channels per drift estimate.
If drift plots look noisy or drift is mostly rigid, try `nblocks: 1`.

### `slurm/submit.sh`

```
slurm/submit.sh [--check] [--time T] [--mem M] [--gres G] [--cpus-per-task C] [--partition P] CONFIG [-- PYTHON_ARGS]
```

| Option | Effect |
|---|---|
| `CONFIG` | Run config (required; relative paths are resolved from your current directory) |
| `--check` | Submit `slurm/check_environment.sbatch` instead (`DRY_RUN_FIRST=1` adds a dry run of the first task) |
| `--time/-t`, `--mem`, `--gres`, `--cpus-per-task/-c`, `--partition/-p` | Passed to `sbatch`; they override the script's `#SBATCH` defaults (both `--flag value` and `--flag=value` work) |
| `-- ARGS` | Passed to `01_run_kilosort4.py` in every task |
| `LST_ENV=<path>` (env var) | Venv to activate (default `/ceph/python_envs/$USER/luminose-sorting-tools`) |
