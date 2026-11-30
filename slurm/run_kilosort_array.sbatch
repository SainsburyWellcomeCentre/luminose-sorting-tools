#!/bin/bash
# One array task per line of $TASK_FILE ("<animal>/<session>"); each task
# sorts every shank of that session on its allocated GPU(s).
# Submit with slurm/submit.sh, which writes the task file, sizes --array and
# sets --output/--error. Resource flags given to submit.sh override these.
#SBATCH --job-name=luminose-sorting-tools
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "Not an array job. Submit with slurm/submit.sh <config>." >&2
    exit 2
fi
: "${CONFIG_FILE:?CONFIG_FILE is not set. Submit with slurm/submit.sh <config>.}"
: "${TASK_FILE:?TASK_FILE is not set. Submit with slurm/submit.sh <config>.}"

# shellcheck disable=SC1091
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/slurm/_repo_dir.sh"
# shellcheck disable=SC1091
source slurm/_activate_env.sh

PAIR="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASK_FILE}")"
if [[ -z "${PAIR}" ]]; then
    echo "No line $((SLURM_ARRAY_TASK_ID + 1)) in ${TASK_FILE}." >&2
    exit 2
fi
ANIMAL="${PAIR%%/*}"
SESSION="${PAIR#*/}"

echo "Job ${SLURM_JOB_NAME:-} ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date -Iseconds)"
echo "Config ${CONFIG_FILE} · task ${ANIMAL}/${SESSION} · env ${LST_ENV}"
nvidia-smi --query-gpu=index,name,memory.free,memory.total --format=csv,noheader 2>/dev/null || true

rc=0
python 01_run_kilosort4.py -f "${CONFIG_FILE}" --animal "${ANIMAL}" --session "${SESSION}" "$@" || rc=$?
echo "Finished at $(date -Iseconds) with exit code ${rc}"
exit "${rc}"
