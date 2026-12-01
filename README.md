# luminose-sorting-tools

Spike sorting for multi-shank [Neuropixels 2.0][np2] recordings made with
[Open Ephys][oe-binary].

[SpikeInterface][si-docs] prepares each recording and [Kilosort4][ks-docs]
sorts it, one shank at a time. It runs on the SWC HPC cluster (SLURM) or on
a workstation with an NVIDIA GPU, from the same config file.

**Contents**

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Running on the HPC (SLURM)](#running-on-the-hpc-slurm)
- [Running on a workstation](#running-on-a-workstation)
- [Outputs and curation](#outputs-and-curation)
- [Troubleshooting](#troubleshooting)
- [Reference](#reference)

**Other docs**

- [Kilosort4 parameters](docs/kilosort4-parameters.md): every
  `kilosort4:` key, explained
- [SpikeInterface parameters](docs/spikeinterface-parameters.md): every
  `preprocessing:` and `spikeinterface:` key, explained
- [Benchmarks](docs/benchmarks.md): measured speed and GPU memory, and
  what they mean for settings
- [Architecture](docs/architecture.md) and
  [development](docs/development.md): for people changing the code

---

## How it works

The pipeline finds sessions in your raw data folder. A session is any
folder that contains an Open Ephys `Record Node *` folder. Each Neuropixels
probe in it (a "stream") goes through three steps:

1. **Phase-shift correction.** An NP2.0 probe reads its channels in turn,
   not all at once. [`phase_shift`][si-phase-shift] moves every channel onto
   the same sample times, so a spike lines up across channels.

2. **Bad-channel detection, per shank.** [`detect_bad_channels`][si-bad-ch]
   with the [IBL][ibl-repro] `coherence+psd` method removes dead, noisy and
   out-of-brain channels. It runs on a 300–9000 Hz band-passed copy of the
   data, one shank at a time, because channels on different shanks record
   different signals.

3. **Kilosort4, per shank.** Each shank is sorted on its good channels
   only. Kilosort4 does its own high-pass filtering, common average
   referencing, whitening and drift correction, so the pipeline doesn't.

Around these steps, the pipeline also:

- sorts the shanks of a session in parallel, one per GPU slot
  ([how work is scheduled](#how-work-is-scheduled));
- retries a sort that ran out of GPU memory later, with the same settings.
  It never lowers Kilosort4's quality settings to make a sort fit
  ([details](docs/architecture.md#oom-retries));
- skips shanks that are already sorted, so an interrupted run can simply
  be started again;
- checks the disk space it needs before sorting.

### How work is scheduled

The pipeline sorts one session after another and runs the shanks of a
session in parallel, one per GPU slot. In detail:

- **Sessions and animals run in order.** One run works through its
  sessions animal by animal. The next session starts only when every shank
  of the current one has finished.
- **GPU slots are fixed at start-up** from each GPU's free memory
  ([`max_parallel`](#run-config-keys)). In auto mode each GPU with at
  least `min_free_vram_gib` free gets one slot, so a single GPU sorts one
  shank at a time, however large it is.
- **Several shanks on one large GPU:** set `max_parallel` (or
  `--max-parallel`) to about free GPU memory ÷ 8 GiB, up to 4. A shank
  peaked at 3–4 GiB, and 4 at once sorted a session 2.35× faster than one
  at a time, with no loss of quality ([Benchmarks](docs/benchmarks.md)).
- **No waiting for a busy GPU.** If another program takes GPU memory
  during a run, a sort can run out of memory. It is then retried with the
  same settings when that can help
  ([details](docs/architecture.md#oom-retries)).
- **On the HPC, SLURM does the queueing.** Each session is one array job
  with its own GPU, and jobs wait in the SLURM queue until a GPU is free
  ([Running on the HPC](#running-on-the-hpc-slurm)).
- **Several runs on one workstation** split the work by session: a run
  skips any session another run is sorting (the session lock). For
  example, start two runs with different `CUDA_VISIBLE_DEVICES` to use two
  GPUs on different sessions.

### Other sorters

This pipeline runs **Kilosort4 only**. Its GPU scheduling, out-of-memory
retries, parameter checks and output layout are all built around
Kilosort4, so the sorter is not a setting.

SpikeInterface itself [supports many sorters][si-sorters]. To try another
one on the same data, load a sorted shank with
[`load_shank`](#working-in-python). The recording it returns is exactly
what Kilosort4 sorted: phase-shifted, with bad channels removed. Pass it to
[`run_sorter`][si-run-sorter] yourself.

## Requirements

| | |
|---|---|
| Data | Open Ephys Binary: `<raw-root>/<session>/Record Node */experiment*/recording*/continuous/Neuropix-*/` |
| GPU | NVIDIA, with about 8 GiB free for each shank sorted at the same time ([`min_free_vram_gib`](#run-config-keys)) |
| Driver | Supports CUDA 12.8 (R570 or newer) |
| Disk | About the raw size of each session, with `keep_recording_dat: true` ([Outputs](#outputs-and-curation)) |
| Software | Linux and [uv][uv-install]. uv installs Python 3.11 and every package. |

Each sort runs on a single GPU. Extra GPUs let more shanks run at once, but
they do not give one shank more memory.

A shank peaked at 3–4 GiB of GPU memory on a 3.65 h recording
([Benchmarks](docs/benchmarks.md)); 8 GiB leaves headroom for longer
sessions. GPUs with 6–8 GB also work: they sort one shank at a time and
print a warning at start-up.

## Configuration

The pipeline reads two files: a run config (what to sort, where to write)
and an optional sorting-params file (how to sort).

### 1. Run config

Copy the example and keep it wherever suits you, for example next to the
data:

```bash
cp config.example.yml /path/to/project/sorting_config.yml
```

Then set three keys:

```yaml
animals: [ANIMAL01]
raw_data_path: /path/to/project/rawdata/{animal}/<raw-folder>
output_path:   /path/to/project/derivatives/{animal}/kilosort4
```

`{animal}` is replaced by each animal ID in turn. Any folder layout works;
`rawdata/` and `derivatives/` are only an example. All other keys are
optional ([list](#run-config-keys)).

**Choosing sessions.** By default every session is sorted. To narrow this
down, list dates (`2026-04-29` matches every session that day) and/or exact
folder names under `sessions:`. For a single run, `--session NAME` replaces
that list.

### 2. Sorting parameters (optional)

The defaults live in `sorting_params.default.yml`. To change some, write a
small file with only those keys:

```yaml
# /path/to/project/sorting_params.yml
kilosort4:
  nblocks: 1
```

Use it by adding `params_file: sorting_params.yml` to the run config
(relative to the run config's folder), or with `--params PATH`. It is
merged over the defaults ([how](#sorting-params-file)).

Every key is explained in [Kilosort4 parameters](docs/kilosort4-parameters.md)
and [SpikeInterface parameters](docs/spikeinterface-parameters.md).

---

## Running on the HPC (SLURM)

Each session becomes one job in a SLURM job array. Each job gets its own
GPU and sorts all shanks of its session. You submit from a login node with
`slurm/submit.sh`.

Below, `<repo>` is the folder you cloned the repository into, for example
`~/luminose-sorting-tools`. Every command works from any folder.

### Install on the HPC

You only need to do this once.

1. **Load uv.**

   ```bash
   module load uv          # if the name differs: module avail uv
   ```

2. **Keep uv's files out of your home quota.** Add these lines to
   `~/.bashrc` (or `~/.zshrc`). They apply to every uv project you use.

   ```bash
   export UV_CACHE_DIR=/ceph/python_envs/$USER/.uv-cache           # same filesystem as the envs, so uv can hardlink
   export UV_PYTHON_INSTALL_DIR=/ceph/python_envs/$USER/.uv-python  # compute nodes can see it
   ```

3. **Clone the repo and create the environment.**

   ```bash
   git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
   UV_PROJECT_ENVIRONMENT=/ceph/python_envs/$USER/luminose-sorting-tools uv sync --locked --project <repo>
   source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
   ```

Good to know:

- Set `UV_PROJECT_ENVIRONMENT` on the command line as shown, not with
  `export`; an exported value would apply to all your uv projects.
- Jobs only activate the environment; they don't need the uv module.
- The environment can live elsewhere. Use that path in step 3, then pass
  it on each submission: `LST_ENV=<path> <repo>/slurm/submit.sh ...`.
- To update after `git -C <repo> pull`, run the same `uv sync` line again.

### Check the setup on the HPC

The environment check compares package versions with `pyproject.toml` and
checks every GPU's free memory, your config and params files, that the
output folder is writable, which sessions are found, and the disk space. It
must run on a GPU node.

**Interactively (try this first):**

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
python <repo>/00_check_environment.py -f /ceph/<lab>/<project>/sorting_config.yml
python <repo>/01_run_kilosort4.py -f /ceph/<lab>/<project>/sorting_config.yml --dry-run
```

The dry run finds bad channels without sorting. 2–15 % bad channels per
shank is typical.

**As a batch job,** if no GPU node is free right now. It runs when one
becomes free and also lists the sessions that would be submitted:

```bash
<repo>/slurm/submit.sh --check /ceph/<lab>/<project>/sorting_config.yml
```

Output goes to `<repo>/slurm/logs/check_<jobid>.out`. Put `DRY_RUN_FIRST=1`
in front of the command to also dry-run the first session.

### Submit

```bash
<repo>/slurm/submit.sh /ceph/<lab>/<project>/sorting_config.yml
```

A relative config path is read from your current folder. `submit.sh` then:

1. writes the session list to `<repo>/slurm/logs/<timestamp>_tasks.txt`,
   one `<animal>/<session>` per line, one line per array job. The list is
   fixed at submission, so sessions added later can't shift which job
   sorts which session;
2. prints the estimated disk space needed and the free space;
3. submits the array with `sbatch`;
4. prints the job ID and where the logs will go.

**Resources.** Each job defaults to the `gpu` partition, 1 GPU, 8 CPUs,
64 GB RAM and 24 hours (set at the top of
`<repo>/slurm/run_kilosort_array.sbatch`). Override them per submission:

```bash
<repo>/slurm/submit.sh --gres gpu:<type>:1 --time 48:00:00 --mem 128G <config>
```

**Pipeline options.** Anything after `--` goes to `01_run_kilosort4.py` in
every job, for example `<repo>/slurm/submit.sh <config> -- --overwrite`.

**Parallel shanks.** With one GPU per job and `max_parallel: 0` (auto),
shanks run one after another. To run them in parallel, request a GPU with
enough memory and add `-- --max-parallel N`. Allow about 8 GiB per shank:
for example `N=2` on a 24 GB GPU, or `N=4` on a GPU with 40 GB or more
([Benchmarks](docs/benchmarks.md)). The default `--mem 64G` and
`--cpus-per-task 8` are enough for 4 at once (about 8 GiB RAM and 2 cores
per shank).

**Re-running one session.** `-- --session <name>` would still submit one
job per session in the config. Instead, set `sessions:` to that one
session (in a copy of the config if you like) and submit that.

**Without submit.sh.** The job script needs an array and a task file. Use
absolute paths, because the job reads them later on another node:

```bash
mkdir -p <repo>/slurm/logs
python <repo>/01_run_kilosort4.py -f <config> --list-tasks > <repo>/slurm/logs/tasks.txt
sbatch --array=0-$(( $(wc -l < <repo>/slurm/logs/tasks.txt) - 1 )) \
       --export=ALL,CONFIG_FILE=<absolute-config-path>,TASK_FILE=<repo>/slurm/logs/tasks.txt,REPO_DIR=<repo> \
       --output=<repo>/slurm/logs/ks4_%A_%a.out --error=<repo>/slurm/logs/ks4_%A_%a.err \
       <repo>/slurm/run_kilosort_array.sbatch
```

### Monitor on the HPC

```bash
squeue -u $USER                                          # queued and running jobs
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -f <repo>/slurm/logs/ks4_<jobid>_<index>.out        # one job's output
```

A job where at least one shank failed ends with exit code 3, which `sacct`
shows as `FAILED` with `ExitCode 3:0`. See also [Logs](#logs) and
[Exit codes](#exit-codes). For `sbatch` flags, see the
[SLURM docs][slurm-sbatch].

---

## Running on a workstation

Below, `<repo>` is the folder you cloned the repository into. Every command
works from any folder.

### Install on a workstation

[Install uv][uv-install], then:

```bash
git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
UV_PROJECT_ENVIRONMENT=~/python_envs/luminose-sorting-tools uv sync --locked --project <repo>
source ~/python_envs/luminose-sorting-tools/bin/activate
```

Set `UV_PROJECT_ENVIRONMENT` on the command line as shown, not with
`export`, so it doesn't apply to your other uv projects. Any location
works. To update after `git -C <repo> pull`, run the same `uv sync` line
again.

`environment.yml` (conda) still works as a fallback for this release. It
does not use the lock file.

### Check the setup on a workstation

```bash
python <repo>/00_check_environment.py -f /path/to/project/sorting_config.yml
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml --list-tasks
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml --dry-run
```

- **Environment check:** package versions, every GPU's free memory, the
  config and params files, the output folder, session discovery and disk
  space. Exits with code 1 if something required is missing.
- **`--list-tasks`:** prints the sessions that would be sorted.
- **`--dry-run`:** finds bad channels without sorting; needs no GPU. 2–15 %
  bad channels per shank is typical.

### Run

```bash
python <repo>/01_run_kilosort4.py -f /path/to/project/sorting_config.yml
```

What to expect:

- **Disk space.** If the estimated need exceeds the free space at
  `output_path`, the run stops before sorting and asks for another output
  folder (for this run only). It prints the config line to make that
  permanent. With no terminal attached, it exits instead.
- **One run per session at a time.** While a session is sorting, its
  `<session>/<stream>/` folder holds a `.sort.lock` file, and other runs
  skip that session. To split GPUs between two runs, start each with a
  different `CUDA_VISIBLE_DEVICES`.
- **Common options:** `--session NAME`, `--overwrite`, `--max-parallel N`,
  `--params PATH` ([all options](#01_run_kilosort4py-options)).

### Monitor on a workstation

The terminal shows progress, and the same goes to the [log files](#logs).
`nvidia-smi` shows GPU use. The [exit code](#exit-codes) tells you how the
run ended.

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

**`recording.dat`** is exactly what Kilosort4 sorted: phase-shifted, bad
channels removed, int16, unfiltered. Its size is about raw size × good
channels ÷ all channels, per shank.

- `params.py` points to it by a relative path, so `sorter_output/` keeps
  working after a move, as long as you move the whole folder.
- With `keep_recording_dat: false` it is deleted after sorting. That saves
  disk space, but Phy can no longer show waveforms or traces.

**Bad-channel labels** in `bad_channels.json`: `dead` (flat or
disconnected), `noise` (very high noise), `out` (outside the brain).

**Re-sorting gives different units.** Kilosort4 on a GPU does not produce
identical results when run twice with the same settings. In the
[benchmarks](docs/benchmarks.md#quality), one shank gave 47–54 "good"
units over four runs, with most units matching closely. Curate the outputs
you have rather than expecting `--overwrite` to reproduce them.

### Logs

| Log | Location |
|---|---|
| Whole run | `<output_path of the first animal>/logs/run_kilosort4_<timestamp>_<job or pid>.log` |
| One session | `<output>/<session>/<stream>/logs/sort_<timestamp>_<job or pid>.log` |
| SLURM job | `<repo>/slurm/logs/ks4_<jobid>_<index>.out` and `.err` |
| Results and provenance | `<output>/<session>/<stream>/preprocessing_report.json` |

The report holds per-shank results, package versions, the parameters used
and GPU memory for each attempt.

### Curating with Phy

[Phy][phy-docs] needs its own small environment, because its Qt
requirements clash with this project's packages:

```bash
uv venv ~/python_envs/phy --python 3.11
source ~/python_envs/phy/bin/activate
uv pip install --pre phy
phy template-gui <output>/<session>/<stream>/shank0/kilosort4/sorter_output/params.py
```

### Curating with spikeinterface-gui

Build a [SortingAnalyzer][si-analyzer] in this project's environment:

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

Then open it with [spikeinterface-gui][sigui-github] from a separate
environment:

```bash
uv pip install "spikeinterface==0.104.3" spikeinterface-gui PySide6
sigui <shank>/analyzer
```

### Working in Python

`load_shank(shank_dir)` from `curation.py` returns `(recording, sorting)`.

- If `recording.dat` was deleted, the recording is rebuilt from the raw
  data.
- If the raw data has moved since sorting, pass
  `path_map={"/old/prefix": "/new/prefix"}`.

---

## Troubleshooting

Each entry gives the message or symptom, then its cause and the fix.

### On the HPC

- **`No virtual environment at …`**

  No environment at the default path. Install it
  ([Install on the HPC](#install-on-the-hpc)) or pass `LST_ENV=<path>`.

- **`Not an array job`** or **`TASK_FILE is not set`**

  The job script was given to `sbatch` directly. Use
  `<repo>/slurm/submit.sh`, or the [raw sbatch form](#submit).

- **Shank `FAILED` with `CUDA OOM at quality defaults`**

  The allocated GPU is too small for that shank. Set `sessions:` to that
  session and re-submit on a bigger GPU:
  `<repo>/slurm/submit.sh --gres gpu:<larger-type>:1 <config>`.

- **`CUDA not available`**

  Running on a node without a GPU. Run inside a GPU job (`srun` or
  `sbatch`).

### On a workstation

- **Shank `FAILED` with `CUDA OOM at quality defaults`**

  The GPU is too small for that shank, or other programs are using its
  memory. Check `nvidia-smi`, free the GPU and run again (finished shanks
  are skipped). Otherwise use a bigger GPU or the HPC.

- **`Not enough disk space under …`**

  The estimated need exceeds the free space. Give another folder at the
  prompt, free some space, or set `keep_recording_dat: false`.

- **`CUDA not available`**

  Wrong environment, CPU-only torch, or a driver too old for CUDA 12.8.
  Activate the environment, check `nvidia-smi` (driver R570 or newer), and
  run `00_check_environment.py`.

### Either

- **`WARN … below min_free_vram_gib` at start**

  No GPU has the configured free memory. Free GPU memory, or continue
  knowing shanks may run out of memory. Lower `min_free_vram_gib` only if
  you know the recording fits; a shank peaked at 3–4 GiB in the
  [benchmarks](docs/benchmarks.md#gpu-memory). On a 6–8 GB GPU this
  warning is expected: it sorts one shank at a time.

- **`SKIP <session>: locked by host … PID …`**

  Another run is sorting that session, or a run on another machine stopped
  without cleaning up. Wait; if that process is gone, run the `rm '<lock>'`
  command printed in the message. Stale locks from the same machine are
  removed automatically.

- **A session is missing from `--list-tasks`**

  Wrong path, `animals` or `sessions`; no `Record Node *` folder; or no
  Neuropixels stream. The reason is printed on stderr.

- **`unknown kilosort4 keys [...]`**

  A typo or unsupported key in a params file. Use a key from the printed
  list, or see [Kilosort4 parameters](docs/kilosort4-parameters.md).

- **Package `FAIL … pyproject.toml pins …` in the check**

  The environment is out of date. Re-run the `uv sync --locked` line from
  the install steps.

- **`Could not load the Qt platform plugin "xcb"`**

  Kilosort4 tried to open a plot window without a display. The scripts
  already set `QT_QPA_PLATFORM=offscreen` and `MPLBACKEND=Agg`; set them
  yourself if you call Kilosort4 directly.

- **Phy shows no waveforms**

  `recording.dat` was deleted, or `sorter_output/` was split up. Keep
  `sorter_output/` together. To get the file back, re-sort that shank with
  `--overwrite` and `keep_recording_dat: true`.

- **A rerun prints `SKIPPED`**

  The shank is already sorted. Nothing to fix; `--overwrite` sorts it
  again.

---

## Reference

### `01_run_kilosort4.py` options

| Option | What it does |
|---|---|
| `-f, --file, --config PATH` | Run config (required) |
| `--params PATH` | Sorting-params file; used instead of the run config's `params_file` |
| `--dry-run` | Detect bad channels and write `bad_channels.json`, but don't sort; no GPU needed |
| `--overwrite` | Sort shanks again even if they already have results |
| `--animal ID` | Only this animal (must be listed in `animals`) |
| `--session NAME` | Only this exact session folder; replaces `sessions` |
| `--max-parallel N` | Replaces `max_parallel` |
| `--min-free-vram GIB` | Replaces `min_free_vram_gib` |
| `--list-tasks` | Print one `<animal>/<session>` per line and exit (fast, no GPU) |
| `--estimate-disk` | Print disk space needed per session and in total, plus free space, then exit |

`00_check_environment.py` takes only `-f`.

### Run-config keys

| Key | Default | Meaning |
|---|---|---|
| `animals` | required | One animal ID or a list |
| `raw_data_path` | required | Folder containing the session folders; `{animal}` is replaced by each ID (see below) |
| `output_path` | required | Where results go; `{animal}` is replaced by each ID |
| `sessions` | `[]` | `YYYY-MM-DD` dates and/or exact folder names; a session matching any entry is sorted. Empty means all. |
| `max_parallel` | `0` | How many shanks to sort at once (see below) |
| `min_free_vram_gib` | `8` | Free GPU memory (GiB) a GPU needs at startup to get a slot in auto mode |
| `keep_recording_dat` | `true` | Keep `sorter_output/recording.dat` for Phy ([Outputs](#outputs-and-curation)) |
| `params_file` | none | Sorting-params file, relative to the run config's folder |

Details:

- **`raw_data_path` without `{animal}`:** each animal only gets the session
  folders whose names start with `<animal>_`.
- **`max_parallel: 0` (auto):** one shank per GPU that has at least
  `min_free_vram_gib` free. If none has that much, one shank at a time on
  the GPU with the most free memory, plus a warning.
- **`max_parallel: N`:** exactly N at once, spread over the GPUs starting
  with the one with the most free memory. `1` means one at a time.
- **`min_free_vram_gib` on an 8 GB card:** it has about 7.4 GiB free, so
  it gets a warning at the default and sorts one shank at a time. That
  is fine for recordings like the one in [Benchmarks](docs/benchmarks.md).
- **Old `slurm:` key:** ignored with a notice, because SLURM is detected
  from `SLURM_JOB_ID`. Any other unknown key is an error.

### Sorting-params file

The pipeline starts from `sorting_params.default.yml` and merges one file
on top: `--params` if given, otherwise `params_file` from the run config
(never both). Sections merge key by key, so your file only needs the keys
you change. The values actually used are written to the run log and to
`preprocessing_report.json`.

| Section | What it controls | All keys |
|---|---|---|
| `kilosort4` | Kilosort4 settings: any key in SpikeInterface's `Kilosort4Sorter.default_params()` | [Kilosort4 parameters](docs/kilosort4-parameters.md) |
| `preprocessing` | Phase shift, bad-channel detection, minimum good channels | [SpikeInterface parameters](docs/spikeinterface-parameters.md#preprocessing-section) |
| `spikeinterface` | Worker processes and chunk size for reading data | [SpikeInterface parameters](docs/spikeinterface-parameters.md#spikeinterface-section) |

Rules the pipeline enforces:

- Unknown sections or keys stop the run and print the valid ones.
- `kilosort4.delete_recording_dat` comes from `keep_recording_dat`, and
  `kilosort4.n_jobs` is always 1. Setting either is an error.
- You may set `cluster_downsampling` and `max_cluster_subset`; this is
  logged as a user override. The pipeline itself never lowers them.

### `slurm/submit.sh` options

```
<repo>/slurm/submit.sh [--check] [--time T] [--mem M] [--gres G] [--cpus-per-task C] [--partition P] CONFIG [-- PIPELINE_OPTIONS]
```

| Option | What it does |
|---|---|
| `CONFIG` | Run config (required); a relative path is read from your current folder |
| `--check` | Submit the environment check instead of the sorting array; with `DRY_RUN_FIRST=1`, also dry-run the first session |
| `--time/-t`, `--mem`, `--gres`, `--cpus-per-task/-c`, `--partition/-p` | Passed to `sbatch`, replacing the job script's defaults; `--flag value` and `--flag=value` both work |
| `-- OPTIONS` | Passed to `01_run_kilosort4.py` in every job |
| `LST_ENV=<path>` | Environment variable: the environment to activate (default `/ceph/python_envs/$USER/luminose-sorting-tools`) |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Finished; no shank failed (skipped shanks don't count) |
| `1` | Could not start: no CUDA, no sessions found, or not enough disk space with no terminal to ask |
| `3` | At least one shank failed; every other shank and session still ran to the end first |

<!-- Links -->
[np2]: https://www.neuropixels.org/probe2-0
[oe-binary]: https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Binary-format.html
[si-docs]: https://spikeinterface.readthedocs.io/en/stable/
[si-sorters]: https://spikeinterface.readthedocs.io/en/stable/modules/sorters.html#supported-spike-sorters
[si-run-sorter]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.sorters.run_sorter
[si-phase-shift]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.preprocessing.phase_shift
[si-bad-ch]: https://spikeinterface.readthedocs.io/en/stable/api.html#spikeinterface.preprocessing.detect_bad_channels
[si-analyzer]: https://spikeinterface.readthedocs.io/en/stable/modules/core.html#sortinganalyzer
[ks-docs]: https://kilosort.readthedocs.io/en/latest/
[phy-docs]: https://phy.readthedocs.io/en/latest/
[sigui-github]: https://github.com/SpikeInterface/spikeinterface-gui
[ibl-repro]: https://www.internationalbrainlab.com/repro-ephys
[uv-install]: https://docs.astral.sh/uv/getting-started/installation/
[slurm-sbatch]: https://slurm.schedmd.com/sbatch.html
