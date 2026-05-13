# SLURM workflow — SWC HPC

Run the Kilosort4 pipeline as a job array on the SWC HPC: one task per
(animal, session) pair, one GPU per task.  All paths live on
`/nfs/nhome/live/$USER` (code, mamba env) and `/ceph/harris/luminose/...`
(data, outputs), wired up through a YAML/JSON config that the python script
also consumes interactively.

## One-time setup

On a login node:

```bash
# 1. Clone the repo into your home folder
mkdir -p /nfs/nhome/live/$USER/Repos
cd /nfs/nhome/live/$USER/Repos
git clone <repo-url> luminose-npx-analysis
cd luminose-npx-analysis

# 2. Create the spikesort env (uses your existing mamba install)
#    environment.yml + pyproject.toml install the same versions used locally.
source /nfs/nhome/live/$USER/miniforge3/etc/profile.d/conda.sh
mamba env create -f environment.yml
conda activate spikesort

# 3. Make a cluster config — copy the example, point paths at /ceph,
#    and set `slurm: true` so failure messages tailor to the cluster.
cp config.example.yml config.cluster.yml
$EDITOR config.cluster.yml
```

`config.cluster.yml` should look like:

```yaml
animals:
  - LUMS0013

raw_data_path: /ceph/harris/luminose/luminoseData/{animal}/luminose_hf_NPX
output_path:   /ceph/harris/luminose/luminoseData/{animal}/luminose_hf_kilosort

slurm: true
max_parallel: 0
```

```bash
# 4. Sanity check (run from a GPU node — `srun` an interactive shell first)
srun --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
python 00_check_environment.py -f config.cluster.yml
exit
```

All checks should pass before submitting array jobs.

## Submitting the array

From the repo root:

```bash
# 1. Count tasks the pipeline would run (one per animal × session)
CONFIG_FILE=config.cluster.yml
N=$(python 01_run_kilosort4.py -f "$CONFIG_FILE" --list-tasks | wc -l)

# 2. Submit one array task per (animal, session) pair
sbatch --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
       --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch
```

Or, if you trust the default in the script (currently sized for 3 tasks):

```bash
sbatch --export=ALL,CONFIG_FILE=config.cluster.yml slurm/run_kilosort_array.sbatch
```

## Common tweaks

- **Different config**: change `CONFIG_FILE` in `--export`:
  ```bash
  sbatch --export=ALL,CONFIG_FILE=config.lums0014.yml \
         --array=0-2 slurm/run_kilosort_array.sbatch
  ```
- **Sort one (animal, session) only**: either pass its array index
  (e.g. `--array=1`), or add a `sessions:` filter to the config so
  `--list-tasks` only enumerates the sessions you care about
  (entries can be `YYYY-MM-DD` dates or full session folder names —
  see the main `how_to_run_in_slurm.md` §3 for details).
- **Re-sort completed shanks**: append flags after the script name; they're
  forwarded to `01_run_kilosort4.py`:
  ```bash
  sbatch --export=ALL,CONFIG_FILE=config.cluster.yml \
         --array=0-2 slurm/run_kilosort_array.sbatch --overwrite
  ```
- **Parallel shanks within a task** (only on a 16+ GiB GPU): edit the SBATCH
  header to request a bigger card (e.g. `--gres=gpu:a100:1`) and append
  `--max-parallel 4` to the Python invocation via `sbatch ... -- --max-parallel 4`.

## Logs

- SLURM stdout/stderr → `slurm/logs/ks4_<jobid>_<arrayidx>.{out,err}`
- Pipeline log (rich, written by the Python script) →
  `<output_path>/logs/run_kilosort4_<timestamp>.log` where `<output_path>`
  is `config.output_path` resolved for the first animal in `config.animals`.
- Per-shank Phy output → `<output_path>/<session>/<stream>/shank<N>/kilosort4/sorter_output/`

## Why one GPU per task (vs. one big multi-GPU job)

- Easier to schedule on a busy queue — single-GPU tasks backfill quickly.
- Sessions are independent, so no benefit to co-locating them on one node.
- Each task already runs all 4 shanks serially on its single GPU at full
  per-GPU VRAM, which is the safest configuration for the clustering OOM
  mode (see the main README's troubleshooting section).
