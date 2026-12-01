#!/bin/bash
# Environment check on a GPU node: 00_check_environment.py, then the task
# list; with DRY_RUN_FIRST=1 also a dry run of the first task.
# Submit with: slurm/submit.sh --check <config>
#SBATCH --job-name=luminose-sorting-tools-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -uo pipefail
: "${CONFIG_FILE:?CONFIG_FILE is not set. Submit with slurm/submit.sh --check <config>.}"

# shellcheck disable=SC1091
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/slurm/_repo_dir.sh"
# shellcheck disable=SC1091
source slurm/_activate_env.sh

echo "Node $(hostname) · env ${LST_ENV} · config ${CONFIG_FILE}"
rc=0
python 00_check_environment.py -f "${CONFIG_FILE}" || rc=$?

echo; echo "Tasks:"
python 01_run_kilosort4.py -f "${CONFIG_FILE}" --list-tasks || rc=$?

if [[ "${DRY_RUN_FIRST:-0}" == "1" ]]; then
    FIRST="$(python 01_run_kilosort4.py -f "${CONFIG_FILE}" --list-tasks | head -n 1)"
    if [[ -n "${FIRST}" ]]; then
        echo; echo "Dry run of ${FIRST}:"
        REST="${FIRST#*/}"
        python 01_run_kilosort4.py -f "${CONFIG_FILE}" --dry-run \
            --animal "${FIRST%%/*}" --session "${REST%%/*}" --stream "${REST#*/}" || rc=$?
    fi
fi
exit "${rc}"
