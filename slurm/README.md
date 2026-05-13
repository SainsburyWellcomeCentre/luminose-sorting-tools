# SLURM workflow — SWC HPC

Run the Kilosort4 pipeline as a job array on the SWC HPC: one task per
`(animal, session)` pair, one GPU per task.  Code lives in
`/nfs/nhome/live/$USER`, data and outputs on `/ceph/harris/luminose/...` —
wired together by a YAML config that both Python entry points consume.

> Long-form walkthrough — monitoring, log-reading, troubleshooting — lives
> in [`../how_to_run_in_slurm.md`](../how_to_run_in_slurm.md).  This file
> is the terse reference.

---

## 1. One-time setup

On a login node:

```bash
mkdir -p /nfs/nhome/live/$USER/Repos
cd /nfs/nhome/live/$USER/Repos
git clone <repo-url> luminose-npx-analysis
cd luminose-npx-analysis

# Build the spikesort env (same recipe as local — see pyproject.toml)
source /nfs/nhome/live/$USER/miniforge3/etc/profile.d/conda.sh
mamba env create -f environment.yml
conda activate spikesort

# Edit the cluster config — set `animals:`, adjust paths if needed
$EDITOR config.cluster.yml
```

The repo ships with **`config.cluster.yml`** pre-populated for SWC HPC
(`slurm: true`, `/ceph` paths, `max_parallel: 0`).  Edit it in place; copy
to a new name (`config.lums0014.yml`, etc.) only if you need per-animal
configs side-by-side.

## 2. Sanity-check the environment

From a GPU node (grab an interactive shell first):

```bash
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G \
     --time=00:30:00 --pty bash

python 00_check_environment.py -f config.cluster.yml          # all checks pass
python 01_run_kilosort4.py    -f config.cluster.yml --list-tasks  # one (animal, session) per line
exit
```

## 3. Submit the array

Two equivalent options — pick whichever you prefer.

### A. Wrapper (recommended for everyday use)

`slurm/submit.sh` counts tasks via `--list-tasks` and sizes `--array` to
match.  It also passes absolute paths for `CONFIG_FILE` and `REPO_DIR` via
`--export`, so it works regardless of where you invoke it from.

```bash
cd /nfs/nhome/live/$USER/Repos/luminose-npx-analysis
./slurm/submit.sh                                # uses config.cluster.yml
./slurm/submit.sh config.lums0014.yml            # different config
./slurm/submit.sh config.cluster.yml -- --overwrite   # forward args to python
```

Anything after `--` is forwarded to `01_run_kilosort4.py`.

The wrapper also accepts pass-through SBATCH overrides — handy when one
submission needs more wall-time / RAM / a bigger GPU without editing
`run_kilosort_array.sbatch` on disk:

```bash
./slurm/submit.sh --time 48:00:00 config.cluster.yml
./slurm/submit.sh --mem 128G --cpus-per-task 16 config.cluster.yml
./slurm/submit.sh --gres gpu:a100:1 config.cluster.yml -- --max-parallel 4
```

Recognised overrides: `--time`, `--mem`, `--gres`, `--cpus-per-task`,
`--partition` (each accepts both `--flag value` and `--flag=value`).  They
go *before* the config; Python args go *after* `--`.  For anything outside
this short list, edit the `#SBATCH` directives in place or fall back to
raw `sbatch`.

### B. Direct `sbatch` (always works)

```bash
cd /nfs/nhome/live/$USER/Repos/luminose-npx-analysis
CONFIG_FILE="$(pwd)/config.cluster.yml"
N=$(python 01_run_kilosort4.py -f "$CONFIG_FILE" --list-tasks | wc -l)

sbatch --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch
```

Submit *from the repo root* so `$SLURM_SUBMIT_DIR` points the job at the
right place; pass `CONFIG_FILE` as an absolute path so the script can find
it after SLURM stages it.  Append flags after the script name to forward
them to Python (e.g. `… run_kilosort_array.sbatch --overwrite`).

Any `sbatch` flag (e.g. `--time`, `--mem`, `--gres`, `--cpus-per-task`,
`--partition`, `--qos`, `--exclude`, …) placed *before* the script name
overrides the matching `#SBATCH` directive — useful when you need an
option the wrapper doesn't expose:

```bash
sbatch --time=48:00:00 --mem=128G --gres=gpu:a100:1 --qos=long \
       --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch
```

Both routes produce `Submitted batch job 12345` on success.  Note the job
ID — you'll use it for monitoring (see `how_to_run_in_slurm.md` §6).

## 4. Paths — what's where and why

Three independent paths.  Keeping them straight avoids most submit-time
failures:

| Path | Points at | How it's resolved |
|---|---|---|
| **Data paths** — `raw_data_path`, `output_path` inside the YAML | Your data on `/ceph` | `{animal}` substituted per-animal at runtime.  Use **absolute** paths. |
| **Repo path** — where `01_run_kilosort4.py` lives | `/nfs/nhome/live/$USER/Repos/luminose-npx-analysis` | `REPO_DIR` (set by `submit.sh`) → `$SLURM_SUBMIT_DIR` (set by `sbatch` to the submit dir) → script-dir fallback. |
| **`CONFIG_FILE`** — passed in `--export` | Your edited config YAML | Pass an **absolute** path. |

**Why absolute everywhere?**  `sbatch` stages the batch script to
`/var/lib/slurm/slurmd/.../slurm_script` and runs it from there.  Relative
paths and `$0`-based directory tricks resolve against the spool dir, not
your repo.  The wrapper handles this for you; with raw `sbatch`, submit
from the repo root and use `$(pwd)/config.cluster.yml`.

## 5. Common tweaks

The `#SBATCH` defaults in `slurm/run_kilosort_array.sbatch` are the
baseline (`--time=24:00:00`, `--mem=64G`, `--gres=gpu:1`, `--cpus-per-task=8`).
For a one-off bump, pass the override through the wrapper (or raw `sbatch`)
— nothing to edit on disk.  Edit the `#SBATCH` directive in place only
when the new value should be the new baseline for everyone.

| Goal | How |
|---|---|
| Use a different config | `./slurm/submit.sh path/to/config.yml`, or update `CONFIG_FILE=…` for raw `sbatch` |
| Sort one session only | Add a `sessions:` filter to the config (see [`../how_to_run_in_slurm.md`](../how_to_run_in_slurm.md) §3), then submit normally — the array auto-sizes |
| Re-sort completed shanks | Forward `--overwrite` — wrapper: `./slurm/submit.sh -- --overwrite`; raw: append after the `.sbatch` script name |
| Bump wall-time (one-off) | `./slurm/submit.sh --time 48:00:00 config.cluster.yml` |
| Bump RAM (one-off) | `./slurm/submit.sh --mem 128G config.cluster.yml` |
| Bump CPUs per task | `./slurm/submit.sh --cpus-per-task 16 config.cluster.yml` |
| Request a bigger GPU | `./slurm/submit.sh --gres gpu:a100:1 config.cluster.yml` |
| Parallel shanks on a bigger GPU | `./slurm/submit.sh --gres gpu:a100:1 config.cluster.yml -- --max-parallel 4` |
| Make a bump permanent | Edit the matching `#SBATCH` directive in `slurm/run_kilosort_array.sbatch` |
| Other sbatch options (`--qos`, `--exclude`, …) | Use raw `sbatch` (see §3.B) or add to `#SBATCH` in the script |
| Submit one array index | `sbatch --array=1 …` instead of `0-N`, or filter via `sessions:` |

## 6. Logs

| File | Contents |
|---|---|
| `slurm/logs/ks4_<jobid>_<arrayidx>.{out,err}` | SLURM stdout/stderr — task header (node, GPU, config), tracebacks |
| `<output_path>/logs/run_kilosort4_<ts>.log` | Pipeline log (rich-formatted, per-shank verdicts) |
| `<output_path>/<session>/<stream>/shank<N>/kilosort4/sorter_output/` | Phy-compatible KS4 output |

`<output_path>` is resolved for the **first animal** in `config.animals`.

## 7. Why one GPU per task (not one big multi-GPU job)

- Single-GPU tasks backfill quickly on a busy queue.
- Sessions are independent — no benefit to co-locating them on one node.
- Each task already saturates its GPU running 4 shanks serially at full
  per-GPU VRAM — the safest configuration for the clustering OOM mode
  (see the main `README.md` troubleshooting section).
