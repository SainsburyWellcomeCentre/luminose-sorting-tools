#!/bin/bash
# ============================================================================
# Kilosort4 spike sorting — SLURM job array
#
# Reads the pipeline config (animals, paths, slurm flag) from $CONFIG_FILE.
# Each array task processes one (animal, session) pair: all 4 shanks of
# that one session run on the task's allocated GPU.
#
# Submit:
#   CONFIG_FILE=config.cluster.yml
#   N=$(python 01_run_kilosort4.py -f "$CONFIG_FILE" --list-tasks | wc -l)
#   sbatch --export=ALL,CONFIG_FILE="$CONFIG_FILE" \
#          --array=0-$((N - 1)) slurm/run_kilosort_array.sbatch
#
# Or for a single (animal, session) pair by index:
#   sbatch --export=ALL,CONFIG_FILE=config.cluster.yml --array=0 slurm/run_kilosort_array.sbatch
#
# Resource overrides — the #SBATCH defaults below (--time, --mem, --gres,
# --cpus-per-task, --partition) are the baseline for everyday runs.  To bump
# any of them for a single submission without editing this file, pass the
# flag at submit time:
#   sbatch --time=48:00:00 --mem=128G --gres=gpu:a100:1 \
#          --export=ALL,CONFIG_FILE=... --array=0-N slurm/run_kilosort_array.sbatch
#   slurm/submit.sh --time 48:00:00 --mem 128G --gres gpu:a100:1 config.cluster.yml
# CLI-level sbatch flags take precedence over the #SBATCH directives.  Edit
# the directives in place only when the new value is the new baseline.
# ============================================================================

#SBATCH --job-name=ks4_lums
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm/logs/ks4_%A_%a.out
#SBATCH --error=slurm/logs/ks4_%A_%a.err
# Default array sized for 3 tasks; override with `sbatch --array=0-N` at submit.
#SBATCH --array=0-2

set -euo pipefail

# ── User-tunable inputs ────────────────────────────────────────────────────
# CONFIG_FILE points at the YAML/JSON pipeline config (animals, paths,
# slurm: true).  Pass via:
#   sbatch --export=ALL,CONFIG_FILE=/path/to/config.yml ...
: "${MAMBA_ROOT:=/nfs/nhome/live/spati/miniforge3}"
: "${CONDA_ENV:=spikesort}"
: "${CONFIG_FILE:=config.cluster.yml}"

# Headless plotting (KS4 generates drift plots via matplotlib)
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── Activate conda env ─────────────────────────────────────────────────────
# shellcheck disable=SC1091
source "${MAMBA_ROOT}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

# ── Move to the repo root ──────────────────────────────────────────────────
# SLURM stages the batch script into its spool dir, so `realpath "$0"` does
# NOT point at the script inside the repo when running under sbatch.
# Prefer an explicit override, then $SLURM_SUBMIT_DIR (set by sbatch to the
# directory you submitted from — submit from the repo root, as documented),
# then the staged-script fallback (only correct outside SLURM).
: "${REPO_DIR:=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(realpath "$0")")/.." && pwd)}}"

if [[ ! -f "${REPO_DIR}/01_run_kilosort4.py" ]]; then
    echo "REPO_DIR does not look like the repo root (no 01_run_kilosort4.py): ${REPO_DIR}" >&2
    echo "Submit from the repo root, or pass REPO_DIR=/path/to/repo in --export." >&2
    exit 1
fi
cd "${REPO_DIR}"

# Resolve CONFIG_FILE relative to repo root if not absolute.
if [[ "${CONFIG_FILE}" != /* ]]; then
    CONFIG_FILE="$(pwd)/${CONFIG_FILE}"
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file not found: ${CONFIG_FILE}" >&2
    exit 1
fi

# ── Enumerate (animal, session) tasks via the python script ────────────────
# `--list-tasks` prints one `<animal>/<session>` pair per line.  Reusing the
# same python loader that the sort uses means SLURM always sees the same
# tasks the script would run interactively.
mapfile -t TASKS < <(python 01_run_kilosort4.py -f "${CONFIG_FILE}" --list-tasks)
N_TASKS=${#TASKS[@]}

if (( N_TASKS == 0 )); then
    echo "No tasks discovered from ${CONFIG_FILE}." >&2
    exit 1
fi

if (( SLURM_ARRAY_TASK_ID >= N_TASKS )); then
    echo "Array index ${SLURM_ARRAY_TASK_ID} >= number of tasks (${N_TASKS}); nothing to do." >&2
    exit 0
fi

PAIR="${TASKS[$SLURM_ARRAY_TASK_ID]}"
ANIMAL="${PAIR%%/*}"
SESSION="${PAIR#*/}"

echo "─────────────────────────────────────────────────────────────────────────────"
echo "  Job        : ${SLURM_JOB_NAME:-} (${SLURM_JOB_ID:-}) array=${SLURM_ARRAY_TASK_ID}"
echo "  Node       : $(hostname)"
echo "  Started    : $(date -Iseconds)"
echo "  Config     : ${CONFIG_FILE}"
echo "  Task       : ${ANIMAL} / ${SESSION}  (${SLURM_ARRAY_TASK_ID} / $((N_TASKS - 1)))"
echo "  GPUs       : ${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader 2>/dev/null || true
echo "─────────────────────────────────────────────────────────────────────────────"

# ── Run the pipeline for this one (animal, session) ────────────────────────
# Any extra args passed after the script name on `sbatch ... -- <args>` are
# forwarded to python (e.g. --overwrite, --max-parallel 4).
python 01_run_kilosort4.py -f "${CONFIG_FILE}" \
    --animal "${ANIMAL}" --session "${SESSION}" "$@"

echo "─────────────────────────────────────────────────────────────────────────────"
echo "  Finished   : $(date -Iseconds)"
echo "─────────────────────────────────────────────────────────────────────────────"
