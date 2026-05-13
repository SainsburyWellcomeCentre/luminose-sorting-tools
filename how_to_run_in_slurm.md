# How to run the pipeline on SWC HPC (SLURM)

Step-by-step walkthrough: install the package on the cluster, submit a sort
as a SLURM job array, watch it run, and read the logs to diagnose failures.

> The terse reference for the same workflow lives in `slurm/README.md`.
> This file is the long-form version with monitoring + log-reading guidance.

---

## Table of contents

1. [Overview](#1-overview)
2. [One-time setup in your home folder](#2-one-time-setup-in-your-home-folder)
3. [Write a cluster config](#3-write-a-cluster-config)
4. [Sanity-check the environment](#4-sanity-check-the-environment)
5. [Submit the job array](#5-submit-the-job-array)
6. [Monitor running jobs](#6-monitor-running-jobs)
7. [Read the log files](#7-read-the-log-files)
8. [Cancelling, re-running, and common issues](#8-cancelling-re-running-and-common-issues)

---

## 1. Overview

On SWC HPC the pipeline runs as a **job array**: one task per
`(animal, session)` pair, one GPU per task. Each task sorts all 4 shanks of
its session serially on the allocated GPU.

```
SLURM job 12345
 ├── array task 0 → LUMS0013 / session_2026-04-28  → 1× GPU → 4 shanks serial
 ├── array task 1 → LUMS0013 / session_2026-04-29  → 1× GPU → 4 shanks serial
 └── array task 2 → LUMS0013 / session_2026-04-30  → 1× GPU → 4 shanks serial
```

Why one GPU per task instead of one big multi-GPU job:

- Single-GPU tasks backfill quickly on a busy queue.
- Sessions are independent — no benefit to co-locating them on one node.
- Each task already saturates its GPU at the safest configuration for the
  clustering OOM mode (see the main `README.md` troubleshooting section).

---

## 2. One-time setup in your home folder

Run all of this on a **login node** — no GPU needed yet.

### 2.1 Clone the repo into your NFS home

```bash
mkdir -p /nfs/nhome/live/$USER/Repos
cd /nfs/nhome/live/$USER/Repos
git clone <repo-url> luminose-npx-analysis
cd luminose-npx-analysis
```

> Use `/nfs/nhome/live/$USER` (your NFS home), not `/ceph/...`. Code lives in
> home; data and outputs live on `/ceph/harris/luminose/...`.

### 2.2 Create the `spikesort` mamba env

The repo ships an `environment.yml` that builds the env from
`pyproject.toml` — same recipe as on a local workstation, no
cluster-specific tweaks:

```bash
source /nfs/nhome/live/$USER/miniforge3/etc/profile.d/conda.sh
mamba env create -f environment.yml
conda activate spikesort
```

Versions (`spikeinterface[full]==0.104.3`, `kilosort==4.1.7`, …) match the
**Hardware & software** table in the main `README.md` and are pinned in
`pyproject.toml`.  Refresh after dependency edits with:

```bash
mamba env update -f environment.yml --prune
```

If you don't have miniforge yet, install it from the
[miniforge website](https://github.com/conda-forge/miniforge) — the
canonical path on SWC HPC is `/nfs/nhome/live/$USER/miniforge3`.

### 2.3 Verify the SBATCH script exists and is executable

```bash
ls -l slurm/run_kilosort_array.sbatch
# should be -rwxrwxr-x ... slurm/run_kilosort_array.sbatch
```

If it lost its execute bit somewhere, `chmod +x slurm/run_kilosort_array.sbatch`.

---

## 3. Write a cluster config

The repo ships **two** config files at the root:

| File | Purpose |
|---|---|
| `config.example.yml` | Template with local-workstation defaults (`slurm: false`, local paths). Don't edit. |
| `config.cluster.yml` | Ready for SWC HPC — `slurm: true`, `/ceph` paths, `max_parallel: 0`. **Edit this one.** |

Open `config.cluster.yml` and set `animals:` to the IDs you want sorted:

```bash
$EDITOR config.cluster.yml
```

The shipped contents:

```yaml
animals:
  - LUMS0013

raw_data_path: /ceph/harris/luminose/luminoseData/{animal}/luminose_hf_NPX
output_path:   /ceph/harris/luminose/luminoseData/{animal}/luminose_hf_kilosort

slurm: true
max_parallel: 0
```

- `slurm: true` tailors failure messages for the cluster (suggests a bigger
  VRAM partition rather than "move to the cluster").
- `max_parallel: 0` is correct for the cluster — each task gets one GPU and
  sorts shanks serially. Do **not** set `max_parallel` higher unless you also
  request a bigger card in the SBATCH header (see §5.4).

You can keep multiple configs side-by-side (e.g. copy to
`config.lums0014.yml`) and pass whichever one you need at submission time.

### Paths — what goes where, and why

Two unrelated kinds of paths live in this workflow; mixing them up is the
most common source of submit-time failures.

1. **Config paths point at your data on `/ceph`** — `raw_data_path` and
   `output_path` are templates. `{animal}` is substituted from each entry
   in `animals:`. If your animals share a directory layout one template
   covers all of them; if not, give each its own config. **Use absolute
   paths.** Relative paths get resolved against whatever directory the job
   happens to start in (the SLURM spool dir under `sbatch`, not your repo).
2. **The repo path points at your code on `/nfs`** — by convention
   `/nfs/nhome/live/$USER/Repos/luminose-npx-analysis`. The SBATCH script
   needs to know this to find `01_run_kilosort4.py`. It resolves the repo
   root in three steps (first that succeeds wins):
   1. `REPO_DIR` from the `--export` env-var list — what `slurm/submit.sh`
      sets explicitly. This is the most reliable.
   2. `$SLURM_SUBMIT_DIR` — set automatically by `sbatch` to whatever
      directory you submitted from. **Submit from the repo root** and
      this is correct.
   3. The directory containing the script — wrong under SLURM (the script
      is staged into `/var/lib/slurm/slurmd/...`), so this is only used
      as a last-resort fallback for non-SLURM execution.

   The script verifies `01_run_kilosort4.py` exists in the chosen
   `REPO_DIR` and bails with a clear message otherwise.

The `slurm/submit.sh` wrapper (§5.1) handles both — it sets `REPO_DIR` and
passes `CONFIG_FILE` as an absolute path so neither depends on `cwd` at
job-start time.

### Restricting which sessions get queued

By default the pipeline enumerates every session under `raw_data_path` and
queues one array task per session. To queue only a subset (e.g. just one
day's recordings, or a hand-picked list while you debug a single
session), add a `sessions:` filter to the config:

```yaml
sessions:
  - 2026-04-29                                              # any session recorded that day
  - LUMS0013_luminose_hf_goNogo_2026-04-30_12-23-43         # specific session
```

Each rule is either a `YYYY-MM-DD` date (substring match against the
session folder name) or a full session folder name (exact match). A
session is included if it matches any rule. `--list-tasks` reflects the
filter, so `N=$(... --list-tasks | wc -l)` already gives you the right
array size — see §5.1. This is the preferred way to limit the run; it's
clearer than slicing array indices and survives across resubmissions.

---

## 4. Sanity-check the environment

Grab an interactive GPU shell and run the env check before submitting any
array. This catches missing CUDA, wrong package versions, unmounted `/ceph`,
and bad path templates *before* you queue 50 array tasks.

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G \
     --time=00:30:00 --pty bash

# Inside the interactive shell:
source /nfs/nhome/live/$USER/miniforge3/etc/profile.d/conda.sh
conda activate spikesort

python 00_check_environment.py -f config.cluster.yml
# every check should pass

exit                              # release the interactive GPU
```

Optional but useful — confirm the pipeline sees the sessions you expect:

```bash
python 01_run_kilosort4.py -f config.cluster.yml --list-tasks
# prints one  <animal>/<session>  per line
```

---

## 5. Submit the job array

Two equivalent ways to submit.  The wrapper is friendlier; raw `sbatch` is
the underlying primitive and always works.  Whichever you pick:

```
Submitted batch job 12345
```

Note the job ID — you'll use it for monitoring (§6).

### 5.1 Option A — `slurm/submit.sh` (recommended)

Counts tasks via `--list-tasks`, sizes `--array` to match, and passes
absolute `CONFIG_FILE` + `REPO_DIR` via `--export`:

```bash
cd /nfs/nhome/live/$USER/Repos/luminose-npx-analysis
./slurm/submit.sh                                # uses config.cluster.yml
./slurm/submit.sh config.lums0014.yml            # different config
./slurm/submit.sh config.cluster.yml -- --overwrite   # forward args to python
```

Anything after `--` is forwarded to `01_run_kilosort4.py`.

The wrapper also accepts pass-through SBATCH overrides for the resources
people most often need to bump.  They go *before* the config and forward
verbatim to `sbatch`, where they override the matching `#SBATCH` directive
in `run_kilosort_array.sbatch` for *this submission only* — nothing
edited on disk:

```bash
./slurm/submit.sh --time 48:00:00 config.cluster.yml          # longer wall-time
./slurm/submit.sh --mem 128G config.cluster.yml               # more RAM
./slurm/submit.sh --cpus-per-task 16 config.cluster.yml       # more CPUs
./slurm/submit.sh --gres gpu:a100:1 config.cluster.yml        # bigger GPU
./slurm/submit.sh --partition long config.cluster.yml         # different partition
```

Recognised flags: `--time` (`-t`), `--mem`, `--gres`, `--cpus-per-task`
(`-c`), `--partition` (`-p`).  Both `--flag value` and `--flag=value` work.
Combine overrides with `--`-forwarded Python args freely:

```bash
./slurm/submit.sh --gres gpu:a100:1 --time 48:00:00 \
                  config.cluster.yml -- --max-parallel 4 --overwrite
```

For any sbatch option the wrapper doesn't expose (`--qos`, `--exclude`,
`--nodelist`, …), drop down to raw `sbatch` — see §5.2.

### 5.2 Option B — raw `sbatch`

```bash
cd /nfs/nhome/live/$USER/Repos/luminose-npx-analysis
CONFIG_FILE="$(pwd)/config.cluster.yml"
N=$(python 01_run_kilosort4.py -f "$CONFIG_FILE" --list-tasks | wc -l)

sbatch --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch
```

Two rules to keep raw `sbatch` working:

1. **Submit from the repo root.**  `sbatch` sets `$SLURM_SUBMIT_DIR` to
   where you ran it, and the SBATCH script uses that to locate
   `01_run_kilosort4.py`.
2. **Pass `CONFIG_FILE` as an absolute path.**  `sbatch` stages the
   script into `/var/lib/slurm/slurmd/.../slurm_script` and runs it
   from there, so a bare filename would resolve against the spool dir.

Append flags after the script name to forward them to Python:

```bash
sbatch --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch --overwrite
```

Any `sbatch` flag placed *before* the script name overrides the matching
`#SBATCH` directive — same precedence rule the wrapper relies on, just
without the convenience parsing:

```bash
sbatch --time=48:00:00 --mem=128G --gres=gpu:a100:1 --qos=long \
       --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch --max-parallel 4
```

Use this form when you need an option the wrapper doesn't expose (`--qos`,
`--exclude`, `--nodelist`, …).

### 5.3 Sort one (or a few) sessions only

**Filter in the config (preferred, persistent).** Add a `sessions:` list
to `config.cluster.yml` — see §3 *Restricting which sessions get
queued*. `--list-tasks` then enumerates only the matching sessions, so
both the wrapper and `--array=0-$((N-1))` auto-size to the filtered set.

**Slice the array index (ad-hoc).** Look up the index of the session
you want in the unfiltered `--list-tasks` output (zero-based) and pass
it to `sbatch` directly:

```bash
sbatch --export=ALL,CONFIG_FILE="$(pwd)/config.cluster.yml" \
       --array=1 slurm/run_kilosort_array.sbatch
```

### 5.4 Bigger GPU + parallel shanks

The default SBATCH header asks for `--gres=gpu:1` (any GPU) and runs shanks
serially. To run multiple shanks per task on a 16+ GiB card you need two
things: a bigger GPU allocation, and `--max-parallel N` forwarded to the
pipeline. The cleanest way to do both — without editing the script on
disk — is via the wrapper's pass-through:

```bash
./slurm/submit.sh --gres gpu:a100:1 config.cluster.yml -- --max-parallel 4
```

Same idea with raw `sbatch`:

```bash
sbatch --gres=gpu:a100:1 \
       --export=ALL,CONFIG_FILE="$(pwd)/config.cluster.yml" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch --max-parallel 4
```

If the bigger card is the new baseline for everyone running this repo
(not a one-off), edit `slurm/run_kilosort_array.sbatch` in place instead:

```bash
# in slurm/run_kilosort_array.sbatch:
#SBATCH --gres=gpu:a100:1
```

Then submit normally and only forward `-- --max-parallel 4` per call.

---

## 6. Monitor running jobs

### 6.1 Queue state — `squeue`

```bash
squeue -u $USER                      # everything you have queued
squeue -j 12345                      # one job ID, all array tasks
squeue -j 12345 -t RUNNING           # only the array tasks currently running
```

Useful columns to watch:

| Column | Meaning |
|---|---|
| `ST` | `PD` pending, `R` running, `CG` completing, `CF` configuring |
| `NODELIST(REASON)` | Node if running; reason (e.g. `Resources`, `Priority`) if pending |
| `TIME` | Wall-clock since the task started |

A wider view:

```bash
squeue -u $USER -o "%.10i %.6P %.20j %.2t %.10M %.10l %.6D %R"
```

### 6.2 Per-task accounting — `sacct`

`sacct` is the post-mortem / status view; it works for both running and
finished jobs and shows exit codes.

```bash
sacct -j 12345                                  # one job, all tasks
sacct -j 12345 -X                               # one row per array task (no batch/extern)
sacct -u $USER --starttime=$(date -d 'today' +%F)

# Wider, with everything you usually want:
sacct -j 12345 -X --format=JobID,State,ExitCode,Elapsed,MaxRSS,ReqMem,NodeList,Reason
```

State to look for: `COMPLETED` is the only success. `FAILED`, `OUT_OF_MEMORY`,
`TIMEOUT`, `NODE_FAIL`, `CANCELLED` all indicate something went wrong — and
the SLURM exit code only reflects whether `01_run_kilosort4.py` exited with
status 0. **A `COMPLETED` task can still have individual shanks marked
`FAILED` in the pipeline log** (see §7.2). Always check the pipeline log for
the per-shank verdict.

### 6.3 Live live progress — `tail -f` the pipeline log

Each task writes a rich-formatted log under the resolved `output_path`:

```bash
# resolve {animal} for whichever animal you're sorting
tail -f /ceph/harris/luminose/luminoseData/LUMS0013/luminose_hf_kilosort/logs/run_kilosort4_*.log
```

This is the most useful "is it actually making progress" view — it shows
which shank is currently sorting, drift correction, clustering progress,
and any OOM retries.

### 6.4 Live SLURM stdout/stderr

```bash
tail -f slurm/logs/ks4_12345_0.out          # array task 0 stdout
tail -f slurm/logs/ks4_12345_0.err          # array task 0 stderr
```

`%A` in the SBATCH header is the parent job ID; `%a` is the array index.

### 6.5 GPU utilisation on the node

If you want to confirm a task is actually using the GPU, SSH to its node
(found via `squeue`) and run `nvidia-smi`:

```bash
ssh gpu-sr670v-XX
nvidia-smi
```

Watch for the `01_run_kilosort4.py` PID under "Processes" and ~7–8 GiB of
allocated memory during clustering.

### 6.6 Estimated start time for pending tasks

```bash
squeue -j 12345 --start
scontrol show job 12345 | grep -i 'StartTime\|Reason'
```

---

## 7. Read the log files

Three sources of truth, in order of usefulness:

| File | What's in it | When to read |
|---|---|---|
| Pipeline log (`output_path/logs/run_kilosort4_<ts>.log`) | Per-shank attempts, OOM retries, final summary | **Always read this first.** Has the per-shank verdict. |
| SLURM stdout (`slurm/logs/ks4_<jobid>_<arrayidx>.out`) | Task header (node, GPU, config), then the script's stdout | When you need to confirm which node / GPU was used |
| SLURM stderr (`slurm/logs/ks4_<jobid>_<arrayidx>.err`) | Tracebacks, CUDA errors, segfaults, Qt crashes | When the task itself failed (non-zero exit, no clean summary) |

### 7.1 SLURM stdout — `slurm/logs/ks4_<jobid>_<arrayidx>.out`

Top of the file (written by the SBATCH script):

```
─────────────────────────────────────────────────────────────────────────────
  Job        : ks4_lums (12345) array=0
  Node       : gpu-sr670v-04
  Started    : 2026-05-08T14:21:03+00:00
  Config     : /nfs/nhome/live/spati/Repos/luminose-npx-analysis/config.cluster.yml
  Task       : LUMS0013 / LUMS0013_luminose_hf_goNogo_2026-04-28_11-32-31  (0 / 2)
  GPUs       : 0
  0, NVIDIA A100-SXM4-40GB, 40337 MiB, 40960 MiB
─────────────────────────────────────────────────────────────────────────────
```

This block tells you exactly which session the array index mapped to, which
node you ran on, and how much VRAM the GPU has — handy when diagnosing OOMs.

After that, the file mirrors what the rich-formatted pipeline log shows on
the console. It's a good fallback if the pipeline log is missing.

### 7.2 Pipeline log — `<output_path>/logs/run_kilosort4_<timestamp>.log`

This is the rich-formatted, structured log written by `01_run_kilosort4.py`.
The path resolves `{animal}` for the **first animal in `config.animals`**, so
all tasks for the same animal write into the same `logs/` folder
(timestamped per task).

What to look for:

- **Per-session preprocessing block** — bad-channel counts per shank.
- **Per-shank `START` / `OK` / `FAIL` lines.** A shank can `FAIL` on the
  first attempt and `OK` on a retry; the final line for that shank is
  authoritative.
- **`DEFER` lines and within-/cross-session retries.** `DEFER` means a shank
  hit a CUDA OOM at quality defaults and was queued for retry once VRAM is
  free. The pipeline never reduces clustering quality — if you see deferrals
  firing, the GPU is at its VRAM limit; consider a bigger card.
- **Final summary panel.** Per-shank `OK` / `SKIPPED` / `FAILED` totals. **If
  this panel says any shank `FAILED`, the task's SLURM exit code can still be
  zero** — the script doesn't fail SLURM on a single bad shank.

Find the latest pipeline log for an animal:

```bash
ls -lt /ceph/harris/luminose/luminoseData/LUMS0013/luminose_hf_kilosort/logs/ | head
```

### 7.3 SLURM stderr — `slurm/logs/ks4_<jobid>_<arrayidx>.err`

For most successful runs this file is small or empty. When something goes
catastrophically wrong (CUDA OOM the script can't catch, segfault, Qt
xcb crash, missing `/ceph` mount), the traceback or kernel message lands
here.

```bash
# Find any non-empty .err under a job ID
find slurm/logs/ -name "ks4_12345_*.err" ! -empty -ls
```

Common patterns and where they lead you in the main `README.md`
troubleshooting section:

| Stderr message | Likely cause / next step |
|---|---|
| `CUDA out of memory` (after deferred-retry passes) | Move that shank to a bigger card; see "Clustering OOM" in `README.md` |
| `Could not load the Qt platform plugin "xcb"` | The SBATCH script already sets `QT_QPA_PLATFORM=offscreen` — confirm the env exported correctly |
| `kilosort4_output already exists` | Re-submit with `--overwrite` |
| `No Neuropixels sessions found` | `/ceph` not mounted on that node, or path template wrong |

### 7.4 Per-shank Phy outputs

Once a shank sorts successfully:

```
<output_path>/<session>/<stream>/shank<N>/kilosort4/sorter_output/
  spike_times.npy
  spike_clusters.npy
  params.py            ← open this in Phy
  …
```

Open in Phy:

```bash
conda run -n spikesort phy template-gui \
    /ceph/harris/luminose/luminoseData/LUMS0013/luminose_hf_kilosort/<session>/<stream>/shank0/kilosort4/sorter_output/params.py
```

---

## 8. Cancelling, re-running, and common issues

### 8.1 Cancel a running job or array

```bash
scancel 12345                      # cancel the entire array
scancel 12345_0                    # cancel just array task 0
scancel -u $USER -t PENDING        # cancel everything pending (but not running)
```

After cancelling, **delete any `.sort.lock` files** the cancelled task left
behind on `/ceph` — otherwise the next run on that session will refuse to
start. The script writes one per session at
`<output_path>/<session>/<stream>/shank<N>/.sort.lock`.

```bash
find /ceph/harris/luminose/luminoseData/LUMS0013/luminose_hf_kilosort \
    -name '.sort.lock' -ls
# verify they're stale (no live process), then:
find /ceph/harris/luminose/luminoseData/LUMS0013/luminose_hf_kilosort \
    -name '.sort.lock' -delete
```

### 8.2 Re-run only the failed shanks

Failed/incomplete shanks are auto-retried on the next run **without**
`--overwrite` — the script detects missing `spike_times.npy` and re-attempts.
You only need `--overwrite` if you want to re-sort shanks that *already
completed* (e.g. after editing `KS4_PARAMS`).

```bash
sbatch --export=ALL,CONFIG_FILE=config.cluster.yml \
       --array=0-2 slurm/run_kilosort_array.sbatch
```

### 8.3 A task hit the 24h `--time` limit

Symptom: `sacct` shows `TIMEOUT`, the pipeline log stops mid-shank.

For a one-off bump, pass `--time` through the wrapper (or raw `sbatch`)
— it overrides the `#SBATCH --time=` directive for this submission only:

```bash
./slurm/submit.sh --time 48:00:00 config.cluster.yml

# or, with raw sbatch:
sbatch --time=48:00:00 \
       --export=ALL,CONFIG_FILE="$(pwd)/config.cluster.yml" \
       --array=0-2 slurm/run_kilosort_array.sbatch
```

If 24 h is consistently too short for your workload, edit
`#SBATCH --time=` in `slurm/run_kilosort_array.sbatch` to set a new
baseline.  Same pattern applies to `--mem`, `--cpus-per-task`, and
`--gres` — see §5.1 for the full list of pass-through flags.

Long recordings on a small GPU running shanks serially can take 12–16 h;
24 h is the default ceiling but isn't always enough.

### 8.4 Persistent OOM after the deferred-retry passes

The pipeline never reduces clustering quality — every attempt runs at
Kilosort4's recommended defaults. If a shank still ends `FAILED` after the
within-session and cross-session deferred-retry passes, the allocated GPU
genuinely cannot fit that shank at quality defaults.

The fix is to request a bigger card. Edit `slurm/run_kilosort_array.sbatch`
to ask for a larger-VRAM GPU partition (e.g. `--gres=gpu:a100:1`, or
whatever 40+ GiB card your site exposes), then re-submit only the failed
array indices.

See the **Clustering OOM** section in the main `README.md` for the full
two-layer deferred-retry mechanics.
