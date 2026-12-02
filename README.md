# luminose-sorting-tools

Spike sorting for multi-shank [Neuropixels 2.0][np2] recordings made with
[Open Ephys][oe-binary], from a PXI basestation (with an NI-DAQ) or a OneBox.

[SpikeInterface][si-docs] prepares each recording and [Kilosort4][ks-docs]
sorts it, each shank separately. It runs on the SWC HPC cluster (SLURM) or on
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
probe in it (a "stream") goes through three steps. A probe stream is named
`Neuropix-PXI-<id>.Probe<letter>` when recorded through a PXI basestation and
`OneBox-<id>.Probe<letter>` when recorded through a OneBox; both are sorted
the same way. Other streams, such as the NI-DAQ card or the OneBox ADC
inputs, are not sorted.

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

- sorts several shanks at once, as many as GPU memory, CPUs and RAM allow
  ([how work is scheduled](#how-work-is-scheduled));
- retries a sort that ran out of GPU memory later, with the same settings.
  It never lowers Kilosort4's quality settings to make a sort fit
  ([details](docs/architecture.md#oom-retries));
- skips shanks that are already sorted, so an interrupted run can simply
  be started again;
- checks the disk space it needs before sorting.

### How work is scheduled

The pipeline sorts one session after another and runs the shanks of a
session in parallel, as many at once as the GPUs, CPUs and RAM allow.
Parallelism changes only when and where a shank is sorted, never how:
Kilosort4's settings are the same whether a shank runs alone or with
others. In detail:

- **Sessions and animals run in order.** One run works through its
  sessions animal by animal. The next session starts only when every shank
  of the current one has finished.
- **Each sort is budgeted 8 GiB of GPU memory**
  ([`vram_per_sort_gib`](#run-config-keys)), about twice the 3–4 GiB a
  shank peaked at in the [benchmarks](docs/benchmarks.md). At start-up each
  GPU gets as many slots as its free memory allows, up to 4
  (`max_sorts_per_gpu`, because more than 4 at once is unmeasured):

  | Free GPU memory at start-up | Shanks at once on that GPU |
  |---|---|
  | under 5 GiB (`min_gpu_gib`) | 0: the GPU is not used |
  | 5–17 GiB (e.g. 6, 8, 12, 16 GB cards) | 1 |
  | 17–25 GiB (e.g. 24 GB cards) | 2 |
  | 25–33 GiB | 3 |
  | 33 GiB or more (e.g. 40, 48, 80 GB cards) | 4 |

  A GPU keeps 1 GiB in reserve, so a slot needs free memory of 1 GiB plus
  8 GiB per sort. Several GPUs each get their own slots. 4 at once sorted
  a session 2.35× faster than one at a time, with no loss of quality.
- **CPUs and RAM cap the total.** Each sort needs about 2 CPU cores and
  8 GiB RAM (`ram_per_sort_gib`), and the main process about 2 GiB. On a
  SLURM job these are the cores and memory the job was given. The start-up
  panel shows how many shanks run at once and which limit applied.
- **`recording.dat` is written before a GPU slot is taken.** Kilosort4
  reads each shank from a binary file. The pipeline writes it with several
  threads, while the GPU is busy with other shanks, and one shank is
  written ahead of the running sorts. On the benchmark machine the write
  took 5 min per shank instead of 14, with 4 written at once, and the GPU
  no longer waits for it. The benchmark session took 1 h 19 min in auto
  mode, against 3.5 h with the old one-slot-per-GPU scheduler.
- **A free GPU is checked before use.** When none of the run's own sorts is
  on a GPU and another program holds its memory, the next sort waits (up
  to `gpu_wait_timeout_s`, 30 min) instead of starting into an
  out-of-memory error.
- **Out of memory is retried, never made smaller.** A sort that runs out
  of memory while sharing a GPU is retried alone with the same settings
  ([details](docs/architecture.md#oom-retries)).
- **On the HPC, SLURM does the queueing.** Each probe of each session is
  one array job with its own GPU, and jobs wait in the SLURM queue until a
  GPU is free ([Running on the HPC](#running-on-the-hpc-slurm)).
- **Several runs on one workstation** split the work by session and probe:
  a run skips any one another run is sorting (the session lock). For
  example, start two runs with different `CUDA_VISIBLE_DEVICES` to use two
  GPUs on different sessions.

`max_parallel: N` (or `--max-parallel N`) replaces all of this with
exactly N shanks at once.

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
| Data | Open Ephys Binary: `<raw-root>/<session>/Record Node */experiment*/recording*/continuous/<stream>/`, where `<stream>` is `Neuropix-PXI-<id>.Probe<letter>` (PXI basestation) or `OneBox-<id>.Probe<letter>` (OneBox) |
| GPU | NVIDIA, with at least 5 GiB free; each 8 GiB more lets one more shank run at once ([`vram_per_sort_gib`](#run-config-keys)) |
| Driver | Supports CUDA 12.8 (R570 or newer) |
| Disk | About the raw size of each session, with `keep_recording_dat: true` ([Outputs](#outputs-and-curation)) |
| Software | Linux and [uv][uv-install]. uv installs Python 3.11 and every package. |

Each sort runs on a single GPU. Extra GPUs let more shanks run at once, but
they do not give one shank more memory.

A shank peaked at 3–4 GiB of GPU memory on a 3.65 h recording
([Benchmarks](docs/benchmarks.md)); the 8 GiB budget leaves headroom for
longer sessions. GPUs with 6–8 GB also work: they sort one shank at a time
and print a note at start-up. A shank that does not fit fails with a clear
message; the pipeline never lowers settings to make it fit.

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

Each probe of each session becomes one job in a SLURM job array. Each job
gets its own GPU and sorts all shanks of that probe. You submit from a login node with
`slurm/submit.sh`.

Below, `<repo>` is the folder you cloned the repository into, for example
`~/luminose-sorting-tools`. Every command works from any folder.

### Install on the HPC

You only need to do this once, except `module load uv`, which you run
again in each new shell where you use uv.

1. **Load uv.** Run this before you use uv (to install, update or
   uninstall). Don't put `module load uv` in `~/.bashrc`; load it only
   when you need uv.

   ```bash
   module load uv          # if the name differs: module avail uv
   uv cache dir            # should print /ceph/python_envs/.uv-cache
   ```

   The module sets uv's folders for you: `UV_CACHE_DIR` to
   `/ceph/python_envs/.uv-cache`, a cache shared by all users on the same
   filesystem as the environments (so uv can hardlink files instead of
   copying them), and `UV_PYTHON_INSTALL_DIR` to a folder of your own
   under `/ceph/python_envs/` that compute nodes can see.

   You can also export these folders yourself, for example in
   `~/.bashrc`, so they are written down and apply even without the
   module. Keep the cache on the shared path:

   ```bash
   export UV_CACHE_DIR=/ceph/python_envs/.uv-cache                  # shared; same filesystem as the envs, so uv can hardlink
   export UV_PYTHON_INSTALL_DIR=/ceph/python_envs/$USER/.uv-python  # compute nodes can see it
   ```

2. **Clone the repo and create the environment.**

   ```bash
   git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
   UV_PROJECT_ENVIRONMENT=/ceph/python_envs/$USER/luminose-sorting-tools uv sync --locked --project <repo>
   source /ceph/python_envs/$USER/luminose-sorting-tools/bin/activate
   ```

Good to know:

- Set `UV_PROJECT_ENVIRONMENT` on the command line as shown, not with
  `export`; an exported value would apply to all your uv projects.
- On the HPC, always include the `UV_PROJECT_ENVIRONMENT=...` prefix. A
  plain `uv sync` or `uv run` in the repo creates a second environment in
  `<repo>/.venv` (in your home quota), which jobs never use. (The
  workstation instructions use `<repo>/.venv` on purpose.)
- Jobs only activate the environment; they don't need the uv module.
- The environment can live elsewhere. Use that path in step 2, then pass
  it on each submission: `LST_ENV=<path> <repo>/slurm/submit.sh ...`.

### Update on the HPC

First wait until none of your sorting jobs are queued or running
(`squeue --me`). A job that hasn't started yet runs the code and
environment as they are when it starts, so updating midway mixes versions
within one array. Then pull the new code and bring the environment in line
with it:

```bash
module load uv
git -C <repo> pull
UV_PROJECT_ENVIRONMENT=/ceph/python_envs/$USER/luminose-sorting-tools uv sync --locked --project <repo>
```

Then run the environment check again
([Check the setup on the HPC](#check-the-setup-on-the-hpc)).

Good to know:

- Always run `uv sync` after a pull, even if you think only the scripts
  changed. A pull can change `uv.lock`, and the check reports any package
  that no longer matches.
- Your run config and params file live outside the repo, so a pull leaves
  them alone. Changed defaults in `sorting_params.default.yml` apply from
  the next run. Shanks that are already sorted are not re-sorted.
- If you installed the environment somewhere else, use that path in the
  `uv sync` line.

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
becomes free and also lists the tasks that would be submitted:

```bash
<repo>/slurm/submit.sh --check /ceph/<lab>/<project>/sorting_config.yml
```

Output goes to `<repo>/slurm/logs/check_<jobid>.out`. Put `DRY_RUN_FIRST=1`
in front of the command to also dry-run the first task.

### Submit

```bash
<repo>/slurm/submit.sh /ceph/<lab>/<project>/sorting_config.yml
```

A relative config path is read from your current folder. `submit.sh` then:

1. writes the task list to `<repo>/slurm/logs/<timestamp>_tasks.txt`,
   one `<animal>/<session>/<stream>` per line (a stream is one probe, e.g.
   `Neuropix-PXI-110.ProbeA` or `OneBox-100.ProbeA`), one line per array job. The list is fixed
   at submission, so sessions added later can't shift which job sorts
   which probe;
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

**Limiting how many jobs run at once.** `--max-concurrent K` lets at most
K array jobs run at the same time (SLURM's `--array=...%K`), for example to
leave GPUs for others: `<repo>/slurm/submit.sh --max-concurrent 4 <config>`.
By default SLURM runs as many as it can.

**Parallel shanks.** Each job sorts as many shanks of its probe at once as
its GPU allows ([How work is scheduled](#how-work-is-scheduled)). Every GPU
with 8 GB or more works for data like the
[benchmark recording](docs/benchmarks.md); a GPU with 24 GB or more sorts 2
shanks at once, and one with 40 GB or more sorts 4 at once. Request one
with `--gres gpu:<type>:1`. The default `--mem 64G` and
`--cpus-per-task 8` are enough for 4 at once (about 8 GiB RAM and 2 cores
per shank); with fewer cores or less memory the job sorts fewer at once.

**Time limit.** When a job hits its `--time` limit, SLURM stops it. The
pipeline then stops its sorts and removes its session lock, so the job
can simply be submitted again; finished shanks are skipped.

**Re-running one session.** `-- --session <name>` would still submit one
job per probe in the config. Instead, set `sessions:` to that one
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

### Uninstall on the HPC

First make sure none of your sorting jobs are queued or running
(`squeue --me`). Then delete the environment and the clone:

```bash
rm -rf /ceph/python_envs/$USER/luminose-sorting-tools   # the environment
rm -rf <repo>                                           # the code, including slurm/logs/
```

Good to know:

- This leaves your data alone: the raw data, the sorted output under
  `output_path`, your run config and your params file all live outside
  the repo and the environment. Copy anything you want to keep from
  `<repo>/slurm/logs/` first.
- If you installed the environment somewhere else, delete that path
  instead.
- Don't run `uv cache clean`: the cache at `/ceph/python_envs/.uv-cache`
  is shared by all users, and it holds nothing that belongs only to you.
- The Python that uv installed for you stays in
  `/ceph/python_envs/$USER/.uv-python`, where other uv projects of yours
  may use it. If none do, remove it with `module load uv`, then
  `uv python uninstall --all`.
- If you added the `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` exports to
  `~/.bashrc` and use uv for nothing else, delete those lines.

---

## Running on a workstation

Below, `<repo>` is the folder you cloned the repository into. Every command
works from any folder.

### Install on a workstation

[Install uv][uv-install], then:

```bash
git clone git@github.com:SainsburyWellcomeCentre/luminose-sorting-tools.git <repo>
uv sync --locked --project <repo>
source <repo>/.venv/bin/activate
```

Good to know:

- The environment is created in `<repo>/.venv`, uv's default. Deleting the
  clone deletes it too.
- Instead of activating, you can prefix a command with
  `uv run --project <repo>`, e.g.
  `uv run --project <repo> python <repo>/01_run_kilosort4.py -f ...`.
  It also brings the environment up to date with `uv.lock` first.
- To put the environment elsewhere (for example when the clone is on a
  network drive or shared with other users), prefix the `uv sync` line
  with `UV_PROJECT_ENVIRONMENT=<path>` and activate `<path>/bin/activate`
  instead. Set it on the command line, not with `export`; an exported value
  would apply to all your uv projects. Then use the same prefix on every
  later `uv sync` and `uv run`, or uv creates a second environment in
  `<repo>/.venv`.

`environment.yml` (conda) still works as a fallback for this release. It
does not use the lock file.

### Update on a workstation

Wait until no run is in progress, then pull the new code and bring the
environment in line with it:

```bash
git -C <repo> pull
uv sync --locked --project <repo>
```

Then run the environment check again
([Check the setup on a workstation](#check-the-setup-on-a-workstation)).

Good to know:

- Always run `uv sync` after a pull: a pull can change `uv.lock`.
  (`uv run --project <repo>` syncs by itself.)
- If you put the environment elsewhere, use the same
  `UV_PROJECT_ENVIRONMENT=<path>` prefix as when installing.
- Your run config and params file live outside the repo, so a pull leaves
  them alone. Changed defaults in `sorting_params.default.yml` apply from
  the next run. Shanks that are already sorted are not re-sorted.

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
- **Shanks at once.** The start-up panel shows how many shanks each GPU
  sorts at once and why ([How work is scheduled](#how-work-is-scheduled)).
- **One run per session at a time.** While a session is sorting, its
  `<session>/<stream>/` folder holds a `.sort.lock` file, and other runs
  skip that session. To split GPUs between two runs, start each with a
  different `CUDA_VISIBLE_DEVICES`.
- **Stopping.** Ctrl-C stops the sorts and removes the lock. Run the same
  command again to continue; finished shanks are skipped.
- **At the end** the run prints the largest GPU memory and RAM a sort
  used, and whether `vram_per_sort_gib` covers twice that peak.
- **Common options:** `--session NAME`, `--overwrite`, `--max-parallel N`,
  `--params PATH` ([all options](#01_run_kilosort4py-options)).

### Monitor on a workstation

The terminal shows progress, and the same goes to the [log files](#logs).
`nvidia-smi` shows GPU use. The [exit code](#exit-codes) tells you how the
run ended.

### Uninstall on a workstation

Wait until no run is in progress, then delete the clone. The environment
is inside it (`<repo>/.venv`), so it goes too:

```bash
rm -rf <repo>
```

Good to know:

- This leaves your data alone: the raw data, the sorted output under
  `output_path`, your run config and your params file all live outside
  the repo.
- If you put the environment elsewhere with `UV_PROJECT_ENVIRONMENT`,
  delete that folder as well.
- uv keeps downloaded packages in its cache (`uv cache dir` prints where;
  torch alone is several GB). `uv cache prune` removes stale entries;
  `uv cache clean` empties the cache, so other uv projects download their
  packages again on their next sync.
- If uv installed a Python for this project, it stays for other uv
  projects. `uv python list --only-installed` shows them, and
  `uv python uninstall <version>` removes one.
- To remove uv itself, follow the [uv uninstall instructions][uv-uninstall].

---

## Outputs and curation

### Folder layout

```
<output_path>/
  logs/run_kilosort4_<tag>.log
  <session>/<stream>/                    e.g. Neuropix-PXI-110.ProbeA or OneBox-100.ProbeA
    preprocessing_report.json            per-shank status, unit counts, attempts, provenance
    logs/sort_<tag>.log
    .sort.lock                           only while a run is sorting this session
    shank<N>/
      bad_channels.json                  bad channels only, e.g. {"CH12": "dead"}
      kilosort4_staging/                 only while the shank waits for or runs its sort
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
- It is first written to `shank<N>/kilosort4_staging/` and moved into
  `sorter_output/` after a successful sort. A run that was killed can leave
  that folder behind; the next run of that session removes it, or you can
  delete it.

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

The report holds per-shank results, package versions, the parameters used,
how many shanks ran at once, and for each attempt the GPU, its free memory
at the start, the time to write `recording.dat` and to sort, and the peak
GPU memory and RAM the sort used.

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

- **`uv: command not found`**

  The uv module isn't loaded in this shell. Run `module load uv`
  ([Install on the HPC](#install-on-the-hpc)).

- **`uv sync` can't read or write files in the uv cache**

  Check that `uv cache dir` prints `/ceph/python_envs/.uv-cache`; if it
  prints another path, something else sets `UV_CACHE_DIR` (look in
  `~/.bashrc`). If the path is right, the shared cache's permissions are
  wrong: tell the HPC admins. Until they fix it, you can use a cache of
  your own by putting `UV_CACHE_DIR=/ceph/python_envs/$USER/.uv-cache` in
  front of the `uv sync` line. If a failed sync left a `<repo>/.venv`
  behind, delete it, then run the `uv sync` line again.

- **`Not an array job`** or **`TASK_FILE is not set`**

  The job script was given to `sbatch` directly. Use
  `<repo>/slurm/submit.sh`, or the [raw sbatch form](#submit).

- **Shank `FAILED` with `CUDA OOM at quality defaults`**

  The allocated GPU is too small for that shank. Set `sessions:` to that
  session and re-submit on a bigger GPU:
  `<repo>/slurm/submit.sh --gres gpu:<larger-type>:1 <config>`.

- **Fewer shanks at once than the GPU allows** (start-up note
  `limited by CPU` or `limited by RAM`)

  The job has too few cores or too little memory for more sorts. Request
  more, e.g. `--cpus-per-task 8 --mem 64G` for 4 at once.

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

- **`No GPU has the 5 GiB free memory a sort needs`**

  Every GPU is too small or busy; the run stops before sorting. Check
  `nvidia-smi` for other programs, or use a larger GPU.

- **`WARN GPU <n> has … GiB free, below vram_per_sort_gib` at start**

  Expected on a 6–8 GB GPU: it sorts one shank at a time. A shank peaked
  at 3–4 GiB in the [benchmarks](docs/benchmarks.md#gpu-memory), so this
  usually works. If a shank still runs out of memory, it fails; settings
  are never lowered.

- **`'min_free_vram_gib' is renamed to 'vram_per_sort_gib'`**

  The old key name still works; rename it in your run config to silence
  the notice. `--min-free-vram` likewise became `--vram-per-sort`.

- **`Waiting for VRAM on GPU <n>`** in the log

  Another program holds that GPU's memory. The sort waits up to
  `gpu_wait_timeout_s` (30 min) and then starts anyway.

- **`SKIP <session>: locked by host … PID …`**

  Another run is sorting that session, or a run on another machine stopped
  without cleaning up. Wait; if that process is gone, run the `rm '<lock>'`
  command printed in the message. Locks are removed automatically when
  their process on the same machine is gone, when their SLURM job has ended
  (checked with `squeue`), or when they are from an earlier run of the same
  requeued SLURM job.

- **A session or probe is missing from `--list-tasks`**

  Wrong path, `animals` or `sessions`; no `Record Node *` folder; or no
  Neuropixels probe stream (`Neuropix-PXI-<id>.Probe<letter>` or
  `OneBox-<id>.Probe<letter>`). The reason, with the streams that were
  found, is printed on stderr.

- **`unknown kilosort4 keys [...]`**

  A typo or unsupported key in a params file. Use a key from the printed
  list, or see [Kilosort4 parameters](docs/kilosort4-parameters.md).

- **Package `FAIL … pyproject.toml pins …` in the check**

  The environment is out of date, usually after a `git pull`. Run the
  `uv sync --locked` line again ([Update on the HPC](#update-on-the-hpc),
  [Update on a workstation](#update-on-a-workstation)).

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
| `--stream NAME` | Only this probe, by stream folder name (e.g. `Neuropix-PXI-110.ProbeA` or `OneBox-100.ProbeA`) |
| `--max-parallel N` | Replaces `max_parallel` |
| `--vram-per-sort GIB` | Replaces `vram_per_sort_gib` (old name `--min-free-vram` still works) |
| `--list-tasks` | Print one `<animal>/<session>/<stream>` per line and exit (fast, no GPU) |
| `--estimate-disk` | Print disk space needed per probe and in total, plus free space, then exit |

`00_check_environment.py` takes only `-f`.

### Run-config keys

| Key | Default | Meaning |
|---|---|---|
| `animals` | required | One animal ID or a list |
| `raw_data_path` | required | Folder containing the session folders; `{animal}` is replaced by each ID (see below) |
| `output_path` | required | Where results go; `{animal}` is replaced by each ID |
| `sessions` | `[]` | `YYYY-MM-DD` dates and/or exact folder names; a session matching any entry is sorted. Empty means all. |
| `max_parallel` | `0` | How many shanks to sort at once; `0` = auto (see below) |
| `vram_per_sort_gib` | `8` | GPU memory (GiB) budgeted per sort in auto mode |
| `max_sorts_per_gpu` | `4` | Most sorts at once on one GPU in auto mode |
| `min_gpu_gib` | `5` | Free GPU memory (GiB) below which a GPU is not used |
| `ram_per_sort_gib` | `8` | RAM (GiB) budgeted per sort; caps sorts at once |
| `gpu_wait_timeout_s` | `1800` | How long a sort waits for an idle GPU that another program is using |
| `keep_recording_dat` | `true` | Keep `sorter_output/recording.dat` for Phy ([Outputs](#outputs-and-curation)) |
| `params_file` | none | Sorting-params file, relative to the run config's folder |

Details:

- **`raw_data_path` without `{animal}`:** each animal only gets the session
  folders whose names start with `<animal>_`.
- **`max_parallel: 0` (auto):** each GPU with at least `min_gpu_gib` free
  gets (free − 1 GiB) ÷ `vram_per_sort_gib` slots, at least 1 and at most
  `max_sorts_per_gpu`. The total is then capped at CPUs ÷ 2 and at
  (RAM − 2 GiB) ÷ `ram_per_sort_gib`
  ([table](#how-work-is-scheduled)). If no GPU qualifies, the run stops.
- **`max_parallel: N`:** exactly N at once, spread over the GPUs starting
  with the one with the most free memory. `1` means one at a time. Too
  little RAM or GPU memory for N gives a warning, not a change.
- **`vram_per_sort_gib`:** set from measurements, not guesses. The end of
  each run prints the largest peak a sort used; keep the budget at about
  twice that ([Benchmarks](docs/benchmarks.md)). Raise
  `max_sorts_per_gpu` above 4 only after measuring.
- **8 GB cards:** about 7.4 GiB free, so one shank at a time with a
  start-up note. That is fine for recordings like the one in
  [Benchmarks](docs/benchmarks.md).
- **Old `min_free_vram_gib` key:** read as `vram_per_sort_gib`, with a
  notice.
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
<repo>/slurm/submit.sh [--check] [--max-concurrent K] [--time T] [--mem M] [--gres G] [--cpus-per-task C] [--partition P] CONFIG [-- PIPELINE_OPTIONS]
```

| Option | What it does |
|---|---|
| `CONFIG` | Run config (required); a relative path is read from your current folder |
| `--check` | Submit the environment check instead of the sorting array; with `DRY_RUN_FIRST=1`, also dry-run the first task |
| `--max-concurrent K` | Run at most K array jobs at once (`--array=0-N%K`); default: no limit |
| `--time/-t`, `--mem`, `--gres`, `--cpus-per-task/-c`, `--partition/-p` | Passed to `sbatch`, replacing the job script's defaults; `--flag value` and `--flag=value` both work |
| `-- OPTIONS` | Passed to `01_run_kilosort4.py` in every job |
| `LST_ENV=<path>` | Environment variable: the environment to activate (default `/ceph/python_envs/$USER/luminose-sorting-tools`) |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Finished; no shank failed (skipped shanks don't count) |
| `1` | Could not start: no CUDA, no GPU with `min_gpu_gib` free, no sessions found, or not enough disk space with no terminal to ask |
| `3` | At least one shank failed; every other shank and session still ran to the end first |
| `143` | Stopped by SIGTERM (SLURM time limit or `scancel`); `130` for Ctrl-C. Sorts were stopped and session locks removed |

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
[uv-uninstall]: https://docs.astral.sh/uv/getting-started/installation/#uninstallation
[slurm-sbatch]: https://slurm.schedmd.com/sbatch.html
