# luminose-sorting-tools

Spike sorting for multi-shank Neuropixels 2.0 recordings made with Open
Ephys. SpikeInterface prepares each recording and Kilosort4 sorts it, one
shank at a time. You can run it on the SWC HPC cluster (SLURM) or on a
workstation with an NVIDIA GPU. Both use the same config file.

**Contents**

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Running on the HPC (SLURM)](#running-on-the-hpc-slurm)
- [Running on a workstation](#running-on-a-workstation)
- [Outputs and curation](#outputs-and-curation)
- [Troubleshooting](#troubleshooting)
- [Reference](#reference)

For developers: [docs/architecture.md](docs/architecture.md) explains the
internals and [docs/development.md](docs/development.md) covers rules,
dependencies and tests.

---

## How it works

The pipeline looks for sessions in your raw data folder. A session is a
folder that contains an Open Ephys `Record Node *` folder. Each Neuropixels
probe in a session (a "stream") is processed separately, in three steps:

1. **Phase-shift correction.** An NP2.0 probe does not sample all of its
   channels at the same moment; its ADCs read them in turn. SpikeInterface's
   `phase_shift` moves every channel onto a common sampling time, so a spike
   lines up across channels.
2. **Bad-channel detection, one shank at a time.** Each shank is checked on
   its own with SpikeInterface's `coherence+psd` method, using a copy of the
   data band-passed to 300–9000 Hz. Dead, noisy and out-of-brain channels
   are removed. It has to run per shank: channels on different shanks
   record different signals, so checking the whole probe at once marks most
   channels as bad.
3. **Kilosort4, one sort per shank.** Each shank is sorted using its good
   channels only. Kilosort4 does its own high-pass filtering, common average
   referencing, whitening and drift correction, so the pipeline does not do
   these first.

Around these steps:

- Shanks are sorted in parallel when there is enough GPU memory.
- A sort that runs out of GPU memory is retried later with the same
  settings. The pipeline never lowers Kilosort4's quality settings to make a
  sort fit ([details](docs/architecture.md#oom-retries)).
- Shanks that are already sorted are skipped on the next run, so an
  interrupted run can simply be started again.
- Before sorting, the pipeline estimates the disk space it needs and
  compares that with the free space.

## Requirements

| | |
|---|---|
| Data | Open Ephys Binary: `<raw-root>/<session>/Record Node */experiment*/recording*/continuous/Neuropix-*/` |
| GPU | NVIDIA, with about 10 GiB of free memory for each shank sorted at the same time (setting: [`min_free_vram_gib`](#run-config-keys)) |
| Driver | An NVIDIA driver that supports CUDA 12.8 (version R570 or newer) |
| Disk | About the raw size of each session, when `keep_recording_dat: true` (see [Outputs](#outputs-and-curation)) |
| Software | Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.11 and every package. |

Each sort runs on a single GPU. GPU memory cannot be shared across cards, so
extra GPUs let more shanks run at once. They do not give a single shank
more memory.

## Configuration

The pipeline reads two files.

**1. The run config: what to sort and where to write the results.** Start
from the example and keep the copy wherever suits you, for example next to
the data:

```bash
cp config.example.yml /path/to/project/sorting_config.yml
```

Then set three keys:

```yaml
animals: [ANIMAL01]
raw_data_path: /path/to/project/rawdata/{animal}/<raw-folder>
output_path:   /path/to/project/derivatives/{animal}/kilosort4
```

`{animal}` is replaced by each animal ID in turn. The `rawdata/` and
`derivatives/` layout is only an example; any folder layout works. All
other keys are optional ([list](#run-config-keys)).

**2. Sorting parameters (optional): how to sort.** The defaults are in
`sorting_params.default.yml`. To change some of them, write a small file
containing only those keys:

```yaml
# /path/to/project/sorting_params.yml
kilosort4:
  nblocks: 1
```

To use it, add `params_file: sorting_params.yml` to the run config (the
path is relative to the run config's folder), or pass `--params PATH` on
the command line. Your file is merged over the defaults. See
[Sorting-params file](#sorting-params-file) for the sections and how
merging works.

**Choosing sessions.** By default every session is sorted. To narrow this
down, list dates (`2026-04-29` matches every session recorded that day)
and/or exact folder names under `sessions:` in the run config. For a single
run, `--session NAME` replaces that list.

---

## Running on the HPC (SLURM)

On the cluster, each session becomes one job in a SLURM job array. Each job
gets its own GPU and sorts all the shanks of its session. You submit from a
login node with `slurm/submit.sh`.

In the commands below, `<repo>` is the folder you cloned the repository
into, for example `~/luminose-sorting-tools`. All commands work from any
folder, such as your project folder.

### Install on the HPC

You only need to do this once.

1. **Load uv:** `module load uv`. If that name doesn't work, check
   `module avail uv`.

2. **Keep uv's files out of your home quota.** Add these two lines to
   `~/.bashrc` (or `~/.zshrc`). They tell uv where to put its download cache
   and its Python installs, and they apply to every project you use uv
   with:

   ```bash
   export UV_CACHE_DIR=/ceph/python_envs/$USER/.uv-cache           # same filesystem as the envs, so uv can hardlink
   export UV_PYTHON_INSTALL_DIR=/ceph/python_envs/$USER/.uv-python  # compute nodes can see it
   ```

3. **Clone the repo and create the environment:**

   ```bash
   git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
   UV_PROJECT_ENVIRONMENT=/ceph/python_envs/$USER/luminose-sorting-tools uv sync --locked --project <repo>
   source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
   ```

Notes:

- `UV_PROJECT_ENVIRONMENT` tells uv where to build the environment. Set it
  on the command line as shown rather than exporting it: an exported value
  would apply to every uv project you use.
- Jobs only need to activate the environment; they don't load the uv
  module.
- The environment can live somewhere else. Use that path in step 3, then
  give it to each submission: `LST_ENV=<path> <repo>/slurm/submit.sh ...`.
- To update after a `git -C <repo> pull`, run the same `uv sync` line again.

### Check the setup on the HPC

The environment check looks at package versions against `pyproject.toml`,
every GPU's free memory, your config and params files, whether the output
folder is writable, which sessions are found, and the disk space. It has to
run on a GPU node.

**Interactively (try this first).** Ask for a GPU node and run the checks
there:

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
python <repo>/00_check_environment.py -f /ceph/<lab>/<project>/sorting_config.yml
python <repo>/01_run_kilosort4.py -f /ceph/<lab>/<project>/sorting_config.yml --dry-run
```

The dry run finds bad channels without sorting; 2–15 % bad channels per
shank is typical.

**As a batch job.** If no GPU node is free for an interactive session,
submit the same check as a job. It runs when a GPU becomes available and
also lists the sessions that would be submitted:

```bash
<repo>/slurm/submit.sh --check /ceph/<lab>/<project>/sorting_config.yml
```

The command prints the job ID and the path of its output file,
`<repo>/slurm/logs/check_<jobid>.out`. Put `DRY_RUN_FIRST=1` in front of the
command to also dry-run the first session.

### Submit

```bash
<repo>/slurm/submit.sh /ceph/<lab>/<project>/sorting_config.yml
```

You can run this from any folder; a relative config path is read from the
folder you are in. `submit.sh` then does four things:

1. Writes the list of sessions to `<repo>/slurm/logs/<timestamp>_tasks.txt`,
   one `<animal>/<session>` per line. Each line becomes one array job.
   Because the list is fixed when you submit, sessions added later can't
   change which job sorts which session.
2. Prints the estimated disk space needed and the free space.
3. Submits the array with `sbatch`.
4. Prints the job ID and where the logs will go.

**Resources.** By default each job gets the `gpu` partition, 1 GPU, 8 CPUs,
64 GB of RAM and 24 hours. These defaults are at the top of
`<repo>/slurm/run_kilosort_array.sbatch`. To change them for one
submission, pass the matching flags:

```bash
<repo>/slurm/submit.sh --gres gpu:<type>:1 --time 48:00:00 --mem 128G <config>
```

**Pipeline options.** Anything after `--` goes to `01_run_kilosort4.py` in
every job, for example `<repo>/slurm/submit.sh <config> -- --overwrite`.

**Parallel shanks.** With one GPU per job and `max_parallel: 0` (auto), the
shanks of a session are sorted one after another. To sort them in parallel,
request a GPU with enough memory and add `-- --max-parallel N`.

**Re-running one session.** The array is built from the config's session
list, so passing `-- --session <name>` would still submit one job per
session. Instead, point `sessions:` at that one session (in a copy of the
config if you like) and submit that.

**Without submit.sh.** The job script needs an array and a task file:

```bash
mkdir -p <repo>/slurm/logs
python <repo>/01_run_kilosort4.py -f <config> --list-tasks > <repo>/slurm/logs/tasks.txt
sbatch --array=0-$(( $(wc -l < <repo>/slurm/logs/tasks.txt) - 1 )) \
       --export=ALL,CONFIG_FILE=<absolute-config-path>,TASK_FILE=<repo>/slurm/logs/tasks.txt,REPO_DIR=<repo> \
       --output=<repo>/slurm/logs/ks4_%A_%a.out --error=<repo>/slurm/logs/ks4_%A_%a.err \
       <repo>/slurm/run_kilosort_array.sbatch
```

Use absolute paths for `<repo>` here, because the job reads them later on
another node.

### Monitor on the HPC

```bash
squeue -u $USER                                          # queued and running jobs
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f <repo>/slurm/logs/ks4_<jobid>_<index>.out        # one job's output
```

A job that ends with exit code 3 had at least one shank fail; `sacct`
shows it as `FAILED` with `ExitCode 3:0`. The pipeline's own logs are
described under [Logs](#logs), and all exit codes under
[Exit codes](#exit-codes).

---

## Running on a workstation

In the commands below, `<repo>` is the folder you cloned the repository
into. All commands work from any folder.

### Install on a workstation

Install uv by following
<https://docs.astral.sh/uv/getting-started/installation/>. Then:

```bash
git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
UV_PROJECT_ENVIRONMENT=~/python_envs/luminose-sorting-tools uv sync --locked --project <repo>
source ~/python_envs/luminose-sorting-tools/bin/activate
```

`UV_PROJECT_ENVIRONMENT` tells uv where to build the environment. Set it on
the command line as shown rather than exporting it, so it doesn't apply to
your other uv projects. Any location works. To update after a
`git -C <repo> pull`, run the same `uv sync` line again.

`environment.yml` (conda) still works as a fallback for this release. It
does not use the lock file.

### Check the setup on a workstation

```bash
python <repo>/00_check_environment.py -f /path/to/project/sorting_config.yml
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml --list-tasks
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml --dry-run
```

- The environment check covers package versions, every GPU's free memory,
  the config and params files, the output folder, session discovery and
  disk space. It exits with code 1 if something required is missing.
- `--list-tasks` prints the sessions that would be sorted.
- `--dry-run` finds bad channels without sorting, and needs no GPU. 2–15 %
  bad channels per shank is typical.

### Run

```bash
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml
```

What to expect:

- **Disk space.** If the estimated need is larger than the free space at
  `output_path`, the run stops before sorting. It asks you for a different
  output folder, which it uses for this run only, and prints the config line
  to make the change permanent. When no terminal is attached (for example,
  output redirected from a script), it exits instead.
- **One run per session at a time.** While a session is being sorted, its
  `<session>/<stream>/` folder holds a `.sort.lock` file. A second run that
  reaches the same session skips it. To split GPUs between two runs, start
  each with a different `CUDA_VISIBLE_DEVICES`.
- **Common options:** `--session NAME`, `--overwrite`, `--max-parallel N`,
  `--params PATH` ([all options](#01_run_kilosort4py-options)).

### Monitor on a workstation

The terminal shows progress, and the same information goes to the log
files described under [Logs](#logs). `nvidia-smi` shows GPU use. The exit
code tells you how the run ended ([Exit codes](#exit-codes)).

---

## Outputs and curation

### Folder layout

```
<output_path>/
  logs/run_kilosort4_<tag>.log
  <session>/<stream>/                    e.g. Neuropix-PXI-110.ProbeA
    preprocessing_report.json            per-shank status, unit counts, attempts, provenance
    logs/sort_<tag>.log
    .sort.lock                           only while a run is sorting this session
    shank<N>/
      bad_channels.json                  bad channels only, e.g. {"CH12": "dead"}
      kilosort4/
        spikeinterface_recording.json    recipe to rebuild the sorted recording from the raw data
        sorter_output/                   Kilosort4 / Phy files
          params.py                      dat_path = 'recording.dat' (relative path)
          recording.dat                  present when keep_recording_dat: true
          spike_times.npy, spike_clusters.npy, cluster_KSLabel.tsv, ...
```

**`recording.dat`** is the exact data Kilosort4 sorted: phase-shifted, bad
channels removed, int16, not filtered. It takes about raw size × good
channels ÷ all channels per shank. `params.py` points to it by a relative
path, so `sorter_output/` keeps working when you move it, as long as you
move the folder as a whole. With `keep_recording_dat: false` the file is
deleted after sorting. That saves the disk space, but Phy then cannot show
waveforms or traces.

**Bad-channel labels:** `dead` (flat or disconnected), `noise` (very high
noise), `out` (outside the brain).

### Logs

| Log | Location |
|---|---|
| Whole run | `<output_path of the first animal>/logs/run_kilosort4_<timestamp>_<job or pid>.log` |
| One session | `<output>/<session>/<stream>/logs/sort_<timestamp>_<job or pid>.log` |
| SLURM job output | `<repo>/slurm/logs/ks4_<jobid>_<index>.out` and `.err` |
| Per-shank results, versions, parameters, GPU memory per attempt | `<output>/<session>/<stream>/preprocessing_report.json` |

### Curating with Phy

Phy needs its own small environment, because its Qt requirements clash with
this project's packages:

```bash
uv venv ~/python_envs/phy --python 3.11
source ~/python_envs/phy/bin/activate
uv pip install --pre phy
phy template-gui <output>/<session>/<stream>/shank0/kilosort4/sorter_output/params.py
```

### Curating with spikeinterface-gui

Build a SortingAnalyzer in this project's environment:

```python
import spikeinterface.full as si
from curation import load_shank

shank = "<output>/<session>/<stream>/shank0"
rec, sorting = load_shank(shank)                 # keeps Kilosort's KSLabel
rec = si.common_reference(si.bandpass_filter(rec, freq_min=300, freq_max=6000))
an = si.create_sorting_analyzer(sorting, rec, format="binary_folder", folder=f"{shank}/analyzer")
an.compute(["random_spikes", "waveforms", "templates", "noise_levels", "spike_amplitudes",
            "unit_locations", "correlograms", "template_similarity", "quality_metrics"])
```

Then open it from a separate environment with
`uv pip install "spikeinterface==0.104.3" spikeinterface-gui PySide6`
and `sigui <shank>/analyzer`.

### Working in Python

`load_shank(shank_dir)` from `curation.py` returns `(recording, sorting)`.
If `recording.dat` was deleted, the recording is rebuilt from the raw data.
If the raw data has moved since sorting, pass
`path_map={"/old/prefix": "/new/prefix"}`.

---

## Troubleshooting

### On the HPC

| Message or symptom | Cause | Fix |
|---|---|---|
| `No virtual environment at …` | No environment at the default path | Install it ([Install on the HPC](#install-on-the-hpc)) or pass `LST_ENV=<path>` |
| `Not an array job` or `TASK_FILE is not set` | The job script was given to `sbatch` directly | Use `<repo>/slurm/submit.sh`, or the [raw sbatch form](#submit) |
| Shank `FAILED` with `CUDA OOM at quality defaults` | The allocated GPU is too small for that shank | Re-submit on a bigger GPU: `<repo>/slurm/submit.sh --gres gpu:<larger-type>:1 <config>`, with `sessions:` set to that session |
| `CUDA not available` | Running on a node without a GPU | Run inside a GPU job (`srun` or `sbatch`) |

### On a workstation

| Message or symptom | Cause | Fix |
|---|---|---|
| Shank `FAILED` with `CUDA OOM at quality defaults` | The GPU is too small for that shank, or other programs are using its memory | Check `nvidia-smi`, free the GPU and run again (finished shanks are skipped). Otherwise use a bigger GPU or the HPC. |
| `Not enough disk space under …` | The estimated need is larger than the free space | Give another folder at the prompt, free some space, or set `keep_recording_dat: false` |
| `CUDA not available` | Wrong environment, CPU-only torch, or a driver too old for CUDA 12.8 | Activate the environment, check `nvidia-smi` (driver R570 or newer), and run `00_check_environment.py` |

### Either

| Message or symptom | Cause | Fix |
|---|---|---|
| `WARN … below min_free_vram_gib` at start | No GPU has the configured amount of free memory | Free GPU memory, or continue knowing shanks may run out of memory. Lower `min_free_vram_gib` only if you know the recording fits. |
| `SKIP <session>: locked by host … PID …` | Another run is sorting that session, or a run on another machine stopped without cleaning up | Wait. If that process is gone, run the `rm '<lock>'` command printed in the message. Locks left by dead processes on the same machine are removed automatically. |
| A session is missing from `--list-tasks` | Wrong path, `animals` or `sessions`, no `Record Node *` folder, or no Neuropixels stream | The reason is printed on stderr; fix the config |
| `unknown kilosort4 keys [...]` | Typo or unsupported key in a params file | Use a key from the printed list |
| Package `FAIL … pyproject.toml pins …` in the check | The environment is out of date | Re-run the `uv sync --locked` line from the install steps |
| `Could not load the Qt platform plugin "xcb"` | Kilosort4 tried to open a plot window without a display | The scripts set `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg` already; set them yourself if you call Kilosort4 directly |
| Phy shows no waveforms | `recording.dat` was deleted, or `sorter_output/` was split up | Keep `sorter_output/` together. To get the file back, re-sort that shank with `--overwrite` and `keep_recording_dat: true`. |
| A rerun prints `SKIPPED` | The shank is already sorted | Nothing to fix; `--overwrite` sorts it again |

---

## Reference

### `01_run_kilosort4.py` options

| Option | What it does |
|---|---|
| `-f, --file, --config PATH` | Run config (required) |
| `--params PATH` | Sorting-params file; used instead of the run config's `params_file` |
| `--dry-run` | Detect bad channels and write `bad_channels.json`, but don't sort; no GPU needed |
| `--overwrite` | Sort shanks again even if they already have results |
| `--animal ID` | Only this animal (it must be listed in `animals`) |
| `--session NAME` | Only this exact session folder; replaces `sessions` |
| `--max-parallel N` | Replaces `max_parallel` |
| `--min-free-vram GIB` | Replaces `min_free_vram_gib` |
| `--list-tasks` | Print one `<animal>/<session>` per line and exit (fast, no GPU) |
| `--estimate-disk` | Print the disk space needed per session and in total, plus the free space, then exit |

`00_check_environment.py` takes only `-f`.

### Run-config keys

| Key | Default | Meaning |
|---|---|---|
| `animals` | required | One animal ID or a list of them |
| `raw_data_path` | required | Folder that contains the session folders; `{animal}` is replaced by each ID. Without `{animal}`, each animal only gets the session folders whose names start with `<animal>_`. |
| `output_path` | required | Where results go; `{animal}` is replaced by each ID |
| `sessions` | `[]` | Which sessions to sort: `YYYY-MM-DD` dates (every session that day) or exact folder names. A session is sorted if it matches any entry. Empty means all sessions. |
| `max_parallel` | `0` | How many shanks to sort at once. `0` (auto): one per GPU with at least `min_free_vram_gib` free; if no GPU has that much, one shank at a time on the GPU with the most free memory, plus a warning. `N`: exactly N at once, spread over the GPUs starting with the one that has the most free memory (`1` means one at a time on that GPU). |
| `min_free_vram_gib` | `10` | Free GPU memory (GiB) a GPU needs at startup to get a slot in auto mode. A 10 GB card has about 9.4 GiB free, so it gets a warning. |
| `keep_recording_dat` | `true` | Keep `sorter_output/recording.dat` for Phy ([Outputs](#outputs-and-curation)) |
| `params_file` | none | Sorting-params file, relative to the run config's folder |

Run configs from older versions may contain a `slurm:` key. It is ignored
with a notice, because SLURM is now detected automatically from
`SLURM_JOB_ID`. Any other unknown key is an error.

### Sorting-params file

The pipeline starts from `sorting_params.default.yml` and merges one more
file on top: `--params` if given, otherwise `params_file` from the run
config (the two are never combined). Nested sections merge key by key, so
your file only needs the keys you change. The values actually used are
written to the run log and to `preprocessing_report.json`.

| Section | Keys |
|---|---|
| `kilosort4` | Any key from SpikeInterface's `Kilosort4Sorter.default_params()`; unknown keys are rejected with the list of valid ones. Two keys are managed by the pipeline: `delete_recording_dat` (set from `keep_recording_dat`) and `n_jobs` (always 1). You may set `cluster_downsampling` and `max_cluster_subset` yourself; this is logged as a user override. The pipeline itself never lowers them. |
| `preprocessing` | `phase_shift` (true/false) · `bad_channels` (options for `detect_bad_channels`, e.g. `method`, `seed`) · `bad_channel_filter` (`freq_min`, `freq_max`) · `min_good_channels` (a shank with fewer good channels is skipped) |
| `spikeinterface` | `n_jobs` (worker processes for reading data in the main process; `null` = the smaller of 8 and the CPU count) · `chunk_duration` |

The Kilosort4 defaults are `nblocks: 5`, `Th_universal: 9`,
`Th_learned: 8`, `batch_size: 60000` and `do_CAR: true`. `nblocks` is the
number of blocks used for non-rigid drift correction along each shank. An
NP2.0 shank is about 720 µm long with 96 channels, so 5 blocks of about
150 µm each give every drift estimate fewer channels to work with. If the
drift plots look noisy, or the drift is mostly rigid, try `nblocks: 1`.

### `slurm/submit.sh` options

```
<repo>/slurm/submit.sh [--check] [--time T] [--mem M] [--gres G] [--cpus-per-task C] [--partition P] CONFIG [-- PIPELINE_OPTIONS]
```

| Option | What it does |
|---|---|
| `CONFIG` | Run config (required). A relative path is read from your current folder; the script itself can be run from any folder. |
| `--check` | Submit the environment check instead of the sorting array. With `DRY_RUN_FIRST=1` set, it also dry-runs the first session. |
| `--time/-t`, `--mem`, `--gres`, `--cpus-per-task/-c`, `--partition/-p` | Passed on to `sbatch`, replacing the job script's defaults. Both `--flag value` and `--flag=value` work. |
| `-- OPTIONS` | Passed to `01_run_kilosort4.py` in every job |
| `LST_ENV=<path>` | Environment variable: the environment to activate (default `/ceph/python_envs/$USER/luminose-sorting-tools`) |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Finished; no shank failed (skipped shanks don't count as failures) |
| `1` | Could not start: no CUDA, no sessions found, or not enough disk space with no terminal to ask |
| `3` | At least one shank failed. Every other shank and session still ran to the end first. |
